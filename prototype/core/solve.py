"""M2 ``cfldp.solve`` — CFLDP solver, evaluation and exact-search core.

Physically split from M1 (``core.bench``: schemas, instance generator, model
formulas, ``ModelData`` / ``build_model``) per the core module contract
(section 2: M2 ``cfldp.solve``).  This module owns TLA segmentation, PWL
evaluation, the TLA MILP, certified exact enumeration and the internal solver
ports.

Internal ports (two adapters each; module contracts section 2.2):

* ``MilpSolverPort.solve(problem: MilpProblem, options: MilpOptions) -> MilpResult``
  - ``HiGHSMilpAdapter`` (production: ``scipy.optimize.milp`` / HiGHS);
  - ``ScriptedMilpAdapter`` (deterministic test stub for status/gap/time-limit tests).
* ``ExactSearcherPort.search(model: ModelData, limits: ExactLimits) -> ExactSearchResult``
  - ``PruningDfsExactSearcher`` (production: admissible-bound DFS + scenario dedupe);
  - ``BruteForceReferenceSearcher`` (independent plain exhaustive DFS, no bound,
    no dedupe; from the baseline ``prototype/tools/benchmark.py::reference_exhaustive``).

The public functions keep their baseline signatures and return shapes:
``tla_segments``, ``pwl_value``, ``segments_to_json``, ``evaluate_selection``,
``tla_milp_available``, ``solve_tla_milp``, ``count_configurations``,
``equivalent_scenario_representatives``, ``build_exact_bound_data`` and
``solve_exact_exhaustive`` (which now delegates to ``ExactSearcherPort``).
Nothing here fabricates solver output: when no solver is injected and SciPy is
unavailable, ``solve_tla_milp`` raises ``CFLDModelError`` as before.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from typing import (
    Any, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple,
    runtime_checkable,
)

from .bench import (
    BISECTION_TOL,
    CFLDModelError,
    MAX_TLA_SEGMENTS_PER_CUSTOMER,
    ModelData,
    SCHEMA_INSTANCE,
    SCHEMA_METRICS,
    SCHEMA_SOLUTION,
    build_model,
    generate_instance,
    get_g,
    get_g_derivative,
    get_omega,
    get_omega_derivative,
    scenario_tables,
    validate_parameters,
)


# ---------------------------------------------------------------------------
# TLA segmentation (faithful port of main.py lines 145-200)
# ---------------------------------------------------------------------------

def tla_segments(model: ModelData, epsilon: float) -> Dict[str, Any]:
    """Port of the research TLA loop, including its bisection behaviour.

    Generic constraints are kept relative to the code: ``a`` are segment widths,
    ``b`` slopes, ``c`` breakpoints, ``l`` counts, ``phi_bar`` the upper limit.
    """
    eps = float(epsilon)
    l_dict: Dict[int, int] = {}
    c_dict: Dict[Tuple[int, int], float] = {}
    a_dict: Dict[Tuple[int, int], float] = {}
    b_dict: Dict[Tuple[int, int], float] = {}

    def get_l(u: float, i: int, c_t: float) -> float:
        return model.omega(c_t, i) + model.omega_derivative(c_t, i) * (u - c_t)

    def is_same_sign(a: float, b: float) -> bool:
        return a * b > 0

    def diff_25(u: float, i: int, point: float) -> float:
        return get_l(u, i, point) - model.omega(u, i) * (1.0 + eps)

    def diff_24(u: float, i: int, c: float) -> float:
        return model.omega_derivative(u, i) * (u - c) + model.omega(c, i) - model.omega(u, i)

    def bisect(func, low: float, high: float, i: int, c: float) -> float:
        midpoint = (low + high) / 2.0
        while (high - low) / 2.0 >= BISECTION_TOL:
            midpoint = (low + high) / 2.0
            if is_same_sign(func(low, i, c), func(midpoint, i, c)):
                low = midpoint
            else:
                high = midpoint
        return midpoint

    for i in model.customer_ids:
        l = 1
        c = 0.0
        c_dict[(i, l)] = 0.0
        c_t = 0.0
        b_dict[(i, 1)] = model.omega_derivative(0.0, i)
        phi_bar = model.phi[i]
        if not math.isfinite(phi_bar) or phi_bar <= 0.0:
            raise CFLDModelError(
                f"customer {i}: phi_bar={phi_bar} is not positive; parameter scaling "
                "(e.g. beta=100 in TLA.py line 265) makes the TLA loop degenerate"
            )
        iterations = 0
        while get_l(phi_bar, i, c_t) >= model.omega(phi_bar, i) * (1.0 + eps):
            iterations += 1
            if iterations > MAX_TLA_SEGMENTS_PER_CUSTOMER:
                raise CFLDModelError(
                    f"customer {i}: TLA loop exceeded {MAX_TLA_SEGMENTS_PER_CUSTOMER} "
                    "segments; numerical underflow or a non-terminating case"
                )
            root = bisect(diff_25, c, phi_bar, i, c_t)
            c_dict[(i, l + 1)] = root
            if root == phi_bar:
                l_dict[i] = l
                break
            else:
                c = root
                l += 1
                if model.omega(phi_bar, i) >= (
                    model.omega_derivative(phi_bar, i) * (phi_bar - c) + model.omega(c, i)
                ):
                    c_t = bisect(diff_24, c, phi_bar, i, c)
                    b_dict[(i, l)] = model.omega_derivative(c_t, i)
                else:
                    l_dict[i] = l
                    c_dict[(i, l + 1)] = phi_bar
                    if model.omega(c_dict[(i, l)], i) * (1.0 + eps) <= model.omega(phi_bar, i):
                        if phi_bar - c == 0:
                            b_dict[(i, l)] = 0.0
                        else:
                            b_dict[(i, l)] = (
                                model.omega(phi_bar, i) - model.omega(c, i) * (1.0 + eps)
                            ) / (phi_bar - c)
                    else:
                        b_dict[(i, l)] = 0.0
                        break
                if c_t == phi_bar:
                    c_dict[(i, l + 1)] = c_t
                    l_dict[i] = l
                    break
        if get_l(phi_bar, i, c_t) < model.omega(phi_bar, i) * (1.0 + eps):
            c_dict[(i, l + 1)] = phi_bar
            l_dict[i] = l
        # Numerical guard: every segment must be finite and non-negative.
        L = l_dict[i]
        for k in range(1, L + 1):
            width = c_dict[(i, k + 1)] - c_dict[(i, k)]
            slope = b_dict[(i, k)]
            if not (math.isfinite(width) and math.isfinite(slope)) or width < -1e-12 or slope < -1e-12:
                raise CFLDModelError(
                    f"customer {i}: invalid TLA segment {k} (width={width}, slope={slope})"
                )

    for i in model.customer_ids:
        L = l_dict[i]
        for l in range(1, L + 1):
            a_dict[(i, l)] = c_dict[(i, l + 1)] - c_dict[(i, l)]

    return {
        "l_dict": l_dict, "a_dict": a_dict, "b_dict": b_dict, "c_dict": c_dict,
        "total_segments": sum(l_dict.values()),
    }


def pwl_value(segments: Dict[str, Any], i: int, u: float) -> float:
    """Evaluate the MILP's cumulative piecewise-linear function for customer i."""
    l_dict = segments["l_dict"]
    a_dict = segments["a_dict"]
    b_dict = segments["b_dict"]
    acc = 0.0
    val = 0.0
    L = l_dict[i]
    for l in range(1, L + 1):
        a = a_dict[(i, l)]
        b = b_dict[(i, l)]
        take = min(max(u - acc, 0.0), a)
        val += b * take
        acc += a
        if u <= acc + 1e-15:
            break
    return val


def segments_to_json(segments: Dict[str, Any], model: ModelData, only_customers: Optional[Iterable[int]] = None) -> Dict[str, Any]:
    ids = list(only_customers) if only_customers is not None else model.customer_ids
    out: Dict[str, Any] = {}
    for i in ids:
        L = segments["l_dict"][i]
        out[str(i)] = {
            "phi_bar": model.phi[i],
            "u_c": model.u_c[i],
            "segments": L,
            "c": [segments["c_dict"][(i, l)] for l in range(1, L + 2)],
            "a": [segments["a_dict"][(i, l)] for l in range(1, L + 1)],
            "b": [segments["b_dict"][(i, l)] for l in range(1, L + 1)],
        }
    return out


# ---------------------------------------------------------------------------
# Objective evaluation
# ---------------------------------------------------------------------------

def evaluate_selection(model: ModelData, selected: Sequence[Tuple[int, int]]) -> Dict[str, Any]:
    """Evaluate a selection {(site, scenario)} with the *true* model objective.

    True objective:  sum_i w_i * omega(sum_{(j,r) in sel} u_{ijr}, i)
    Legacy metric:   sum_{(j,r) in sel} sum_i w_i * omega(u_{ijr}, i)
    The legacy additive sum mirrors main.py::result lines 471-480 and is
    reported only to expose the research-code discrepancy.
    """
    per_customer = []
    true_obj = 0.0
    for i in model.customer_ids:
        u_s = sum(model.utility[(i, j, r)] for (j, r) in selected)
        om = model.omega(u_s, i)
        true_obj += model.weight[i] * om
        per_customer.append({
            "customer": i, "utility": u_s, "competitor_utility": model.u_c[i],
            "omega": om, "weight": model.weight[i],
            "weighted_omega": model.weight[i] * om,
        })
    legacy_obj = 0.0
    for (j, r) in selected:
        for i in model.customer_ids:
            legacy_obj += model.weight[i] * model.omega(model.utility[(i, j, r)], i)
    budget_used = sum(model.scenario_by_id[r]["cost"] for (_, r) in selected)
    return {
        "per_customer": per_customer,
        "true_objective": true_obj,
        "legacy_additive_metric": legacy_obj,
        "budget_used": budget_used,
        "facility_count": len(selected),
    }




# ---------------------------------------------------------------------------
# Internal port: MilpSolverPort (HiGHS production adapter + scripted test adapter)
# ---------------------------------------------------------------------------

def tla_milp_available() -> bool:
    try:
        import scipy  # noqa: F401
        from scipy.optimize import milp  # noqa: F401
        return True
    except Exception:
        return False


def _scipy_version() -> Optional[str]:
    try:
        import scipy
        return scipy.__version__
    except Exception:
        return None


@dataclass(frozen=True)
class MilpOptions:
    """Solver options for the TLA MILP (production values unchanged)."""

    time_limit: float = 15.0
    mip_rel_gap: float = 1.0e-9


@dataclass(frozen=True)
class MilpProblem:
    """The built TLA MILP in plain-Python (adapter-neutral) form.

    ``c_obj`` is the vector minimized (negative TLA objective).  Variables
    ``0 .. n_x-1`` are the binary design variables ``x[j, r]`` (integrality 1),
    variables ``n_x .. n_x+n_y-1`` the continuous segment variables ``y[i, l]``.
    ``rows/cols/vals`` are the sparse constraint triplets of ``A`` with shape
    ``(n_constraints, n_vars)``; ``con_lb`` / ``con_ub`` are the row bounds.
    """

    n_x: int
    n_y: int
    n_vars: int
    n_constraints: int
    x_index: List[Tuple[int, int]]
    y_index: List[Tuple[int, int]]
    c_obj: List[float]
    integrality: List[float]
    lb: List[float]
    ub: List[float]
    rows: List[int]
    cols: List[int]
    vals: List[float]
    con_lb: List[float]
    con_ub: List[float]


@dataclass(frozen=True)
class MilpResult:
    """Adapter-neutral MILP outcome (status string uses the legacy taxonomy)."""

    status: str
    message: str
    fun: Optional[float] = None
    x: Optional[List[float]] = None
    mip_gap: Any = None
    mip_node_count: Any = None
    solver_version: Optional[str] = None


@runtime_checkable
class MilpSolverPort(Protocol):
    """Internal port: build-once MILP value in, adapter-neutral result out."""

    def solve(self, problem: MilpProblem, options: MilpOptions) -> MilpResult:
        ...


HIGHS_STATUS_MAP = {0: "optimal", 1: "time_or_iteration_limit",
                    2: "infeasible", 3: "unbounded", 4: "error"}


class HiGHSMilpAdapter:
    """Production adapter: SciPy ``scipy.optimize.milp`` (HiGHS, open source).

    The numerical problem passed to HiGHS is identical to the baseline
    ``solve_tla_milp`` call (same arrays, same options ``time_limit``,
    ``mip_rel_gap=1e-9``, ``disp=False``).
    """

    name = "HiGHSMilpAdapter"

    def solve(self, problem: MilpProblem, options: MilpOptions) -> MilpResult:
        import numpy as np
        from scipy.optimize import LinearConstraint, Bounds, milp
        from scipy.sparse import csc_matrix

        c_obj = np.array(problem.c_obj, dtype=float)
        integrality = np.array(problem.integrality, dtype=float)
        lb = np.array(problem.lb, dtype=float)
        ub = np.array(problem.ub, dtype=float)
        A = csc_matrix((problem.vals, (problem.rows, problem.cols)),
                       shape=(problem.n_constraints, problem.n_vars))
        constraints = LinearConstraint(A, np.array(problem.con_lb, dtype=float),
                                       np.array(problem.con_ub, dtype=float))
        bounds = Bounds(lb, ub)
        res = milp(
            c=c_obj, integrality=integrality, bounds=bounds, constraints=constraints,
            options={"time_limit": float(options.time_limit),
                     "mip_rel_gap": float(options.mip_rel_gap), "disp": False},
        )
        status = HIGHS_STATUS_MAP.get(int(res.status), f"unknown_status_{res.status}")
        return MilpResult(
            status=status,
            message=str(res.message),
            fun=(float(res.fun) if res.fun is not None else None),
            x=(None if res.x is None else [float(v) for v in res.x]),
            mip_gap=getattr(res, "mip_gap", None),
            mip_node_count=getattr(res, "mip_node_count", None),
            solver_version=_scipy_version(),
        )


class ScriptedMilpAdapter:
    """Deterministic test adapter: replays scripted :class:`MilpResult` values.

    Each scripted item may be a :class:`MilpResult`, a mapping of its fields, or
    a callable ``(problem, options) -> MilpResult``.  Every call is recorded in
    ``calls`` so tests can assert the problem build and options propagation
    (e.g. time-limit clamping) without a native solver.  Exhausting the script
    raises ``RuntimeError`` (a test bug, never silent fabrication).
    """

    name = "ScriptedMilpAdapter"

    def __init__(self, script: Iterable[Any]):
        self._script: List[Any] = list(script)
        self.calls: List[Tuple[MilpProblem, MilpOptions]] = []

    def solve(self, problem: MilpProblem, options: MilpOptions) -> MilpResult:
        self.calls.append((problem, options))
        if not self._script:
            raise RuntimeError("ScriptedMilpAdapter script exhausted")
        item = self._script.pop(0)
        if isinstance(item, MilpResult):
            return item
        if isinstance(item, Mapping):
            return MilpResult(**dict(item))
        if callable(item):
            return item(problem, options)
        raise TypeError(f"unsupported scripted MILP item: {type(item).__name__}")


def build_tla_milp_problem(
    model: ModelData,
    segments: Dict[str, Any],
    *,
    objective_scale: float = 1.0,
) -> MilpProblem:
    """Build the TLA MILP (main.py lines 202-240) as a plain-Python ``MilpProblem``.

    Variable layout, objective coefficients, integrality, bounds and every
    constraint row are produced in exactly the baseline order (customer utility
    equalities, one-design-per-site inequalities, budget inequality), so the
    HiGHS adapter feeds HiGHS the same numeric problem as before the split.

    ``objective_scale`` (WGS84 custom path only; default ``1.0``) multiplies
    every objective coefficient by the positive global scale ``alpha``
    (``= 1 / B_upper``); the feasible region is unchanged and the optimum
    selection is identical.  With the default ``1.0`` the coefficients are
    bit-identical to the canonical build.
    """
    scale = float(objective_scale)
    if not (math.isfinite(scale) and scale > 0.0):
        raise CFLDModelError(f"objective_scale must be positive and finite (got {objective_scale!r})")
    customer_ids = model.customer_ids
    site_ids = model.site_ids
    scenario_ids = [s["id"] for s in model.scenario_table]
    x_index = [(j, r) for j in site_ids for r in scenario_ids]
    y_index = [(i, l) for i in customer_ids for l in range(1, segments["l_dict"][i] + 1)]
    nx = len(x_index)
    ny = len(y_index)
    nvars = nx + ny

    # Minimize negative of the TLA objective.
    c_obj: List[float] = [0.0] * nvars
    for idx, (i, l) in enumerate(y_index):
        coef = -model.weight[i] * segments["a_dict"][(i, l)] * segments["b_dict"][(i, l)]
        if scale != 1.0:
            coef *= scale
        c_obj[nx + idx] = coef

    integrality: List[float] = [1.0] * nx + [0.0] * ny
    lb: List[float] = [0.0] * nvars
    ub: List[float] = [1.0] * nvars

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    con_lb: List[float] = []
    con_ub: List[float] = []
    row = 0

    # Customer utility equalities: sum_{j,r} u_ijr x_jr - sum_l a_il y_il = 0.
    y_offsets: Dict[int, int] = {}
    cursor = nx
    for i in customer_ids:
        y_offsets[i] = cursor
        cursor += segments["l_dict"][i]
    for i in customer_ids:
        for idx, (j, r) in enumerate(x_index):
            rows.append(row); cols.append(idx); vals.append(model.utility[(i, j, r)])
        off = y_offsets[i]
        for l in range(1, segments["l_dict"][i] + 1):
            rows.append(row); cols.append(off + l - 1); vals.append(-segments["a_dict"][(i, l)])
        con_lb.append(0.0); con_ub.append(0.0)
        row += 1

    # One design per site: sum_r x_jr <= 1.
    for j in site_ids:
        for idx, (jj, r) in enumerate(x_index):
            if jj == j:
                rows.append(row); cols.append(idx); vals.append(1.0)
        con_lb.append(float("-inf")); con_ub.append(1.0)
        row += 1

    # Budget: sum_{j,r} cost(r) x_jr <= budget.
    for idx, (j, r) in enumerate(x_index):
        rows.append(row); cols.append(idx); vals.append(float(model.scenario_by_id[r]["cost"]))
    con_lb.append(float("-inf")); con_ub.append(float(model.budget))
    row += 1

    return MilpProblem(
        n_x=nx, n_y=ny, n_vars=nvars, n_constraints=row,
        x_index=x_index, y_index=y_index, c_obj=c_obj,
        integrality=integrality, lb=lb, ub=ub,
        rows=rows, cols=cols, vals=vals, con_lb=con_lb, con_ub=con_ub,
    )


def solve_tla_milp(
    model: ModelData,
    segments: Dict[str, Any],
    epsilon: float,
    time_limit: float = 15.0,
    *,
    milp_solver: Optional[MilpSolverPort] = None,
    objective_scale: float = 1.0,
    evaluation_model: Optional[ModelData] = None,
) -> Dict[str, Any]:
    """Solve the TLA MILP (main.py lines 202-240) with HiGHS via scipy.optimize.milp.

    ``milp_solver`` defaults to the production :class:`HiGHSMilpAdapter` (the
    baseline availability gate raises ``CFLDModelError`` if SciPy is missing).
    Inject a :class:`ScriptedMilpAdapter` (or any :class:`MilpSolverPort`) to
    drive status/gap/time-limit behaviour deterministically in tests.  The
    returned dict keeps the baseline keys and semantics unchanged.

    WGS84 custom path (both default to the canonical behaviour):
    ``objective_scale`` multiplies the MILP objective coefficients by
    ``alpha = 1/B_upper`` and divides the reported ``milp_objective`` back by
    ``alpha`` so the reported upper bound stays in true objective units;
    ``evaluation_model`` is the unscaled model used to recompute the
    realized evaluation/PWL block (no scaled utility is reported as realized
    utility; ``pwl_value`` is evaluated at the segment model's utility).
    """
    if milp_solver is None:
        if not tla_milp_available():
            raise CFLDModelError(
                "Live TLA MILP requires SciPy >= 1.9 (scipy.optimize.milp / HiGHS); "
                "SciPy is not installed in this Python environment."
            )
        solver: MilpSolverPort = HiGHSMilpAdapter()
    else:
        solver = milp_solver

    scale = float(objective_scale)
    eval_model = evaluation_model if evaluation_model is not None else model
    t0 = time.perf_counter()
    problem = build_tla_milp_problem(model, segments, objective_scale=scale)
    build_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    result = solver.solve(problem, MilpOptions(time_limit=float(time_limit)))
    solve_ms = (time.perf_counter() - t1) * 1000.0

    status = result.status
    if result.x is None:
        return {
            "status": status, "message": result.message,
            "selected": [], "milp_objective": None,
            "tla_build_time_ms": build_ms, "milp_solve_time_ms": solve_ms,
            "solver_version": result.solver_version,
        }
    # A time-limited run with a feasible incumbent has status 1 in HiGHS; we
    # report it as suboptimal but still evaluate the returned incumbent.
    x_vals = result.x[:problem.n_x]
    selected = [
        {"site": j, "scenario": r,
         "cost": model.scenario_by_id[r]["cost"],
         "attractiveness": model.scenario_by_id[r]["attractiveness"]}
        for idx, (j, r) in enumerate(problem.x_index) if x_vals[idx] > 0.5
    ]
    # Validate integrality / one-design-per-site / budget on the returned point.
    if len({s["site"] for s in selected}) != len(selected):
        status = "invalid_solution"
    budget_used = sum(s["cost"] for s in selected)
    if budget_used > model.budget:
        status = "invalid_solution"
    milp_objective = float(-result.fun) if result.fun is not None else None
    if milp_objective is not None and scale != 1.0:
        # Undo the positive objective scaling: report the MILP bound in the
        # same (true, unscaled) objective units as the evaluation.
        milp_objective = milp_objective / scale
    pairs = [(s["site"], s["scenario"]) for s in selected]
    evaluation = evaluate_selection(eval_model, pairs)
    # PWL values live in omega units (invariant under the exact rescaling) and
    # are evaluated at the segment model's utility, never at the unscaled
    # utility when the two models differ.
    if eval_model is model:
        seg_u_by_i = {p["customer"]: p["utility"] for p in evaluation["per_customer"]}
    else:
        seg_u_by_i = {
            i: sum(model.utility[(i, j, r)] for (j, r) in pairs)
            for i in model.customer_ids
        }
    for p in evaluation["per_customer"]:
        p["pwl_value"] = pwl_value(segments, p["customer"], seg_u_by_i[p["customer"]])
        p["omega_ratio_pwl"] = (p["pwl_value"] / p["omega"]) if p["omega"] > 0 else None
    return {
        "status": status,
        "message": result.message,
        "mip_gap": result.mip_gap,
        "mip_node_count": result.mip_node_count,
        "selected": selected,
        "milp_objective": milp_objective,
        "evaluation": evaluation,
        "tla_build_time_ms": build_ms,
        "milp_solve_time_ms": solve_ms,
        "solver_version": result.solver_version,
        "selected_pwl_total": sum(eval_model.weight[p["customer"]] * p["pwl_value"]
                                  for p in evaluation["per_customer"]),
    }


# ---------------------------------------------------------------------------
# Certified exact enumeration for small instances
# ---------------------------------------------------------------------------

# Relative safety margin used when pruning with the admissible bound.  A node
# is pruned only when UB <= best - EXACT_PRUNE_REL_MARGIN * max(1, |best|).
# The margin absorbs floating-point rounding in the bound evaluation (the
# mathematical inequality UB >= true objective is stated in
# build_exact_bound_data), so a mathematically non-improving subtree cannot
# hide a better leaf, and exact ties are still explored.
EXACT_PRUNE_REL_MARGIN = 1.0e-9


def count_configurations(n_sites: int, budget: int, costs: Sequence[int]) -> int:
    """Number of budget-feasible assignments (none or one scenario per site)."""
    counts = [0] * (budget + 1)
    counts[0] = 1
    for _ in range(n_sites):
        new = counts[:]  # option: site not selected
        for b in range(budget + 1):
            if counts[b]:
                for cost in costs:
                    if b + cost <= budget:
                        new[b + cost] += counts[b]
        counts = new
    return sum(counts)


def equivalent_scenario_representatives(model: ModelData) -> List[int]:
    """Scenario ids the exact DFS enumerates after collapsing duplicates.

    Scenarios that share the same cost *and* the same attractiveness give
    every customer exactly the same utility value at every site
    (``utility = attractiveness * (dist + 1) ** (-beta)`` is the scenario's
    attractiveness times a site/customer-only factor).  Replacing any such
    scenario by the first scenario id of its class leaves the budget and the
    true objective unchanged, so an optimum is always attained using only the
    representative (lowest id) of each class.  The configuration-count gate
    ``count_configurations`` is deliberately *not* changed: it still counts
    every scenario label, so the ``max_configurations`` cap behaves as before.
    """
    seen = set()
    reps: List[int] = []
    for s in model.scenario_table:
        key = (int(s["cost"]), float(s["attractiveness"]))
        if key not in seen:
            seen.add(key)
            reps.append(s["id"])
    return reps


@runtime_checkable
class SolverModel(Protocol):
    """Shared structural interface satisfied by ``ModelData`` and ``WGS84Model``."""

    customer_ids: List[Any]
    site_ids: List[Any]
    scenario_table: List[Dict[str, Any]]
    scenario_by_id: Dict[int, Dict[str, Any]]
    u_c: Dict[Any, float]
    utility: Dict[Tuple[Any, Any, int], float]
    phi: Dict[Any, float]
    weight: Dict[Any, int]
    budget: int
    lam: float

    def omega(self, u: float, i: Any) -> float:
        ...

    def omega_derivative(self, u: float, i: Any) -> float:
        ...


@dataclass
class ExactBoundData:
    """Admissible per-customer utility-add bounds for the exact DFS.

    ``add[k][idx][R]`` is the LP-relaxation bound ``b_k(idx, R)`` described in
    :func:`build_exact_bound_data`: an upper bound on the controlled utility
    customer ``customer_ids[k]`` can still gain from the suffix sites
    ``idx .. n_sites-1`` with remaining budget ``R``.

    The node bound is

        UB(current, idx, R) = sum_k w_k * omega_k(current[k] + add[k][idx][R])

    evaluated in the cancellation-free stable form
    ``(-expm1(-lam * u_total)) * (u_ctrl / u_total)`` where
    ``u_ctrl = current[k] + add[k][idx][R]`` and ``u_total = u_ctrl + u_c[k]``.

    ``add_by_idx[idx][R][k] = add[k][idx][R]`` and
    ``base[idx][R][k] = add[k][idx][R] + u_c[k]`` cache rows so one DFS node
    needs a single pass over the customers.
    """

    customer_ids: List[int]
    weights: List[int]
    u_c: List[float]
    lam: float
    budget: int
    n_sites: int
    add: List[List[List[float]]]
    base: List[List[List[float]]]
    add_by_idx: List[List[List[float]]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.add_by_idx is None:
            n_c = len(self.weights)
            self.add_by_idx = [
                [[self.add[k][idx][R] for k in range(n_c)] for R in range(self.budget + 1)]
                for idx in range(self.n_sites + 1)
            ]

    def upper_bound(self, current: Sequence[float], idx: int, remaining: int) -> float:
        """Upper bound on the true objective of any completion of this node.

        Uses the exact cancellation-free form matching ``stable_omega`` so
        tiny-utility WGS84 models cannot underflow ``1 - exp(-lam * u_total)``
        to ``0.0`` and violate admissibility ``UB >= true_obj``.
        """
        add_row = self.add_by_idx[idx][remaining]
        u_c = self.u_c
        weights = self.weights
        lam = self.lam
        total = 0.0
        for k in range(len(weights)):
            u_ctrl = current[k] + add_row[k]
            u_total = u_ctrl + u_c[k]
            if u_total > 0.0:
                total += weights[k] * (-math.expm1(-lam * u_total)) * (u_ctrl / u_total)
        return total


def build_exact_bound_data(
    model: ModelData, scenario_ids: Optional[Sequence[int]] = None
) -> ExactBoundData:
    """Precompute the admissible upper-bound additions used by the exact DFS.

    Bound formula and admissibility
    -------------------------------
    At a DFS node at site index ``idx`` the sites ``0..idx-1`` of
    ``model.site_ids`` are decided, ``current[k] >= 0`` is the controlled
    utility already accumulated for customer k and ``R = budget - spent`` is
    the remaining budget.  A completion picks for every remaining site
    ``j >= idx`` either no scenario or one scenario ``r_j`` with
    ``sum_j c_{r_j} <= R`` and adds ``Delta_k = sum_{j >= idx} u_{k,j,r_j}``
    to the controlled utility of customer k.

    For each single customer k, ``b_k(idx, R)`` is the optimal value of the
    LP relaxation of the multiple-choice knapsack
    ``max { sum_{j >= idx} u_{k,j,r_j} : sum_j c_{r_j} <= R, one r_j per site }``.
    It is computed as follows: for every remaining site take the upper
    concave hull of the points ``{(0, 0)} U {(c_r, u_{k,j,r})}``, read its
    segments off as (slope, width) pairs with strictly decreasing slopes,
    pool the segments of all remaining sites and fill the R budget units with
    the steepest slopes first (fractional knapsack over the hull segments).
    Every integer option of a site lies on or below its hull, so
    ``b_k(idx, R) >= Delta_k`` for every completion: ``b_k`` is the value of
    an outer relaxation, never an inner one.

    ``omega_k(u) = (1 - exp(-lam*(u+u_c))) * (1 - u_c/(u+u_c))`` is
    non-decreasing in ``u >= 0`` because

        omega'_k(u) = lam * exp(-lam*(u+u_c)) * (1 - u_c/(u+u_c))
                      + (1 - exp(-lam*(u+u_c))) * u_c/(u+u_c)^2 >= 0.

    Hence every completion satisfies

        w_k omega_k(current[k] + Delta_k) <= w_k omega_k(current[k] + b_k(idx, R)),

    and summing over customers gives the admissible node bound

        UB(current, idx, R) = sum_k w_k omega_k(current[k] + b_k(idx, R)).

    ``b_k(idx, R)`` is also at most the sum of the per-site maxima over the
    remaining sites, so ``current[k] + b_k(idx, R) <= phi[k]``: the bound
    automatically respects the model's utility upper limit phi-bar.

    ``scenario_ids`` defaults to every scenario of the model; the hull keeps
    only the best utility per cost, so passing the equivalent-scenario
    representatives yields exactly the same tables.
    """
    if scenario_ids is None:
        scenario_ids = [s["id"] for s in model.scenario_table]
    costs = {s["id"]: int(s["cost"]) for s in model.scenario_table}
    customers = model.customer_ids
    sites = model.site_ids
    n_c = len(customers)
    n_s = len(sites)
    budget = int(model.budget)

    add: List[List[List[float]]] = [
        [[0.0] * (budget + 1) for _ in range(n_s + 1)] for _ in range(n_c)
    ]
    for k, i in enumerate(customers):
        segs: List[Tuple[float, float]] = []
        for idx in range(n_s, -1, -1):
            if idx < n_s:
                j = sites[idx]
                # Option set of this site for customer i: (cost, utility),
                # keeping the best utility for each cost (0 = not selected).
                by_cost: Dict[int, float] = {0: 0.0}
                for r in scenario_ids:
                    c = costs[r]
                    u = model.utility[(i, j, r)]
                    if c not in by_cost or u > by_cost[c]:
                        by_cost[c] = u
                # Upper concave hull (slopes strictly decreasing).
                hull: List[Tuple[int, float]] = []
                for c, u in sorted(by_cost.items()):
                    while len(hull) >= 2:
                        c1, u1 = hull[-2]
                        c2, u2 = hull[-1]
                        if (u2 - u1) * (c - c2) <= (u - u2) * (c2 - c1):
                            hull.pop()
                        else:
                            break
                    hull.append((c, u))
                for (c1, u1), (c2, u2) in zip(hull, hull[1:]):
                    if c2 > c1:
                        segs.append(((u2 - u1) / (c2 - c1), float(c2 - c1)))
            ordered = sorted(segs, reverse=True)
            for R in range(budget + 1):
                cap = float(R)
                val = 0.0
                for slope, width in ordered:
                    if cap <= 0.0:
                        break
                    take = width if width < cap else cap
                    val += slope * take
                    cap -= take
                add[k][idx][R] = val

    u_c = [float(model.u_c[i]) for i in customers]
    weights = [int(model.weight[i]) for i in customers]
    add_by_idx = [
        [[add[k][idx][R] for k in range(n_c)] for R in range(budget + 1)]
        for idx in range(n_s + 1)
    ]
    base = [
        [[add_by_idx[idx][R][k] + u_c[k] for k in range(n_c)] for R in range(budget + 1)]
        for idx in range(n_s + 1)
    ]
    return ExactBoundData(
        customer_ids=list(customers), weights=weights, u_c=u_c, lam=float(model.lam),
        budget=budget, n_sites=n_s, add=add, base=base, add_by_idx=add_by_idx,
    )




# ---------------------------------------------------------------------------
# Internal port: ExactSearcherPort (pruning DFS + brute-force reference)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExactLimits:
    """Limits object for an ``ExactSearcherPort`` search."""

    max_configurations: int = 250_000
    time_limit: float = 10.0


@dataclass(frozen=True)
class ExactSearchResult:
    """Adapter-neutral exact-search outcome.

    ``status`` is ``"optimal"`` (the complete search space was covered and the
    objective is certified), ``"limit"`` (time limit interrupted the search;
    incumbent not certified) or ``"skipped"`` (configuration-count gate).
    """

    status: str
    certified: bool
    message: str
    estimated_configurations: int
    selected: List[Dict[str, Any]]
    exact_objective: Optional[float] = None
    nodes_visited: int = 0
    pruned_nodes: int = 0
    bound_checks: int = 0
    leaves_evaluated: int = 0
    scenario_representatives: Optional[List[int]] = None
    time_ms: float = 0.0
    solver_version: Optional[str] = None
    evaluation: Optional[Dict[str, Any]] = None


@runtime_checkable
class ExactSearcherPort(Protocol):
    """Internal port: built model + limits in, adapter-neutral search result out."""

    def search(self, model: ModelData, limits: ExactLimits) -> ExactSearchResult:
        ...


def _skipped_result(estimated: int, max_configurations: int) -> ExactSearchResult:
    return ExactSearchResult(
        status="skipped",
        certified=False,
        message=(
            f"{estimated} budget-feasible configurations exceed the live exact "
            f"enumeration cap of {max_configurations}; use smaller N/budget or "
            "precomputed Gurobi research runs"
        ),
        estimated_configurations=estimated,
        selected=[],
        exact_objective=None,
    )


class PruningDfsExactSearcher:
    """Production adapter: admissible-bound DFS + scenario-symmetry dedupe.

    This is the baseline ``solve_exact_exhaustive`` search moved behind the
    ``ExactSearcherPort`` unchanged: every budget-feasible assignment is covered
    (after collapsing utility-identical scenarios, which leaves the optimum
    unchanged -- see :func:`equivalent_scenario_representatives`), a subtree is
    pruned only with the admissible bound of :func:`build_exact_bound_data`, and
    ``certified=True`` only when the complete search tree was processed.
    """

    name = "PruningDfsExactSearcher"
    solver_version = "prototype-exhaustive-enumeration"

    def search(self, model: ModelData, limits: ExactLimits) -> ExactSearchResult:
        max_configurations = int(limits.max_configurations)
        time_limit = float(limits.time_limit)
        costs = [s["cost"] for s in model.scenario_table]
        n_sites = len(model.site_ids)
        estimated = count_configurations(n_sites, model.budget, costs)
        if estimated > max_configurations:
            return _skipped_result(estimated, max_configurations)
        t0 = time.perf_counter()
        scenario_ids = equivalent_scenario_representatives(model)
        customer_ids = model.customer_ids
        weights = model.weight
        u_c = model.u_c
        lam = model.lam
        # Precompute utility vectors per site and scenario: U[(j,r)][k].
        util_vec = {
            (j, r): [model.utility[(i, j, r)] for i in customer_ids]
            for j in model.site_ids for r in scenario_ids
        }
        n_cust = len(customer_ids)
        current = [0.0] * n_cust
        best_obj = -1.0
        best_choice: List[Tuple[int, int]] = []
        nodes = 0
        pruned = 0
        bound_checks = 0
        leaves = 0
        complete = True
        aborted = False
        bound_data = build_exact_bound_data(model, scenario_ids)

        choice: List[Tuple[int, int]] = []

        def dfs(idx: int, remaining: int) -> None:
            nonlocal best_obj, best_choice, nodes, pruned, bound_checks, leaves, complete, aborted
            if aborted:
                return
            nodes += 1
            if nodes % 2048 == 0 and (time.perf_counter() - t0) > time_limit:
                aborted = True
                complete = False
                return
            bound_checks += 1
            ub = bound_data.upper_bound(current, idx, remaining)
            if ub <= best_obj - EXACT_PRUNE_REL_MARGIN * max(1.0, abs(best_obj)):
                pruned += 1
                return
            if idx == n_sites:
                leaves += 1
                # Clean leaf objective: recompute the customer utilities from the
                # chosen (site, scenario) pairs (same summation order as
                # evaluate_selection) so the value does not depend on the
                # add/subtract rounding residues accumulated along the traversal.
                val = 0.0
                for k in range(n_cust):
                    i = customer_ids[k]
                    uc = u_c[i]
                    u_s = 0.0
                    for (jj, rr) in choice:
                        u_s += model.utility[(i, jj, rr)]
                    # ``model.omega`` is the canonical expression on ModelData
                    # (bit-identical) and the stable -expm1/U/(U+u_C) form on
                    # WGS84 models (so tiny-utility leaves do not underflow).
                    if u_s != 0.0 or uc != 0.0:
                        val += weights[i] * model.omega(u_s, i)
                if val > best_obj:
                    best_obj = val
                    best_choice = list(choice)
                return
            j = model.site_ids[idx]
            # Option 1: do not open site j.
            dfs(idx + 1, remaining)
            if aborted:
                return
            # Options 2..: open site j with one (representative) scenario.
            for r in scenario_ids:
                cost = model.scenario_by_id[r]["cost"]
                if cost > remaining:
                    continue
                vec = util_vec[(j, r)]
                for k in range(n_cust):
                    current[k] += vec[k]
                choice.append((j, r))
                dfs(idx + 1, remaining - cost)
                choice.pop()
                for k in range(n_cust):
                    current[k] -= vec[k]
                if aborted:
                    return

        dfs(0, model.budget)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        selected_payload = [
            {"site": j, "scenario": r,
             "cost": model.scenario_by_id[r]["cost"],
             "attractiveness": model.scenario_by_id[r]["attractiveness"]}
            for (j, r) in best_choice
        ]
        if not complete:
            return ExactSearchResult(
                status="limit",
                certified=False,
                message=(f"Exact enumeration interrupted after {nodes} nodes "
                         f"({time_limit}s); incumbent not certified"),
                estimated_configurations=estimated,
                selected=selected_payload,
                exact_objective=(best_obj if best_choice else None),
                nodes_visited=nodes, pruned_nodes=pruned,
                bound_checks=bound_checks, leaves_evaluated=leaves,
                scenario_representatives=scenario_ids,
                time_ms=elapsed_ms,
            )
        evaluation = evaluate_selection(model, best_choice)
        return ExactSearchResult(
            status="optimal",
            certified=True,
            message=("exhaustive enumeration over all budget-feasible assignments "
                     "with admissible upper-bound pruning"),
            estimated_configurations=estimated,
            selected=selected_payload,
            exact_objective=best_obj,
            nodes_visited=nodes, pruned_nodes=pruned,
            bound_checks=bound_checks, leaves_evaluated=leaves,
            scenario_representatives=scenario_ids,
            time_ms=elapsed_ms,
            solver_version=self.solver_version,
            evaluation=evaluation,
        )


class BruteForceReferenceSearcher:
    """Independent reference adapter: plain exhaustive DFS, no bound, no dedupe.

    Ported from the baseline ``prototype/tools/benchmark.py::reference_exhaustive``
    (a pre-task-9 exhaustive DFS: every scenario label, no admissible-bound
    pruning, no scenario-symmetry collapse) and used only for cross-checks of
    the pruning DFS adapter.  The independent optimum is returned only when the
    full enumeration completed; the same configuration-count gate and time
    limit apply so it satisfies ``ExactSearcherPort`` honestly.
    """

    name = "BruteForceReferenceSearcher"
    solver_version = "prototype-brute-force-reference"

    def search(self, model: ModelData, limits: ExactLimits) -> ExactSearchResult:
        max_configurations = int(limits.max_configurations)
        time_limit = float(limits.time_limit)
        costs = [s["cost"] for s in model.scenario_table]
        n_sites = len(model.site_ids)
        estimated = count_configurations(n_sites, model.budget, costs)
        if estimated > max_configurations:
            return _skipped_result(estimated, max_configurations)
        t0 = time.perf_counter()
        scenario_ids = [s["id"] for s in model.scenario_table]
        customer_ids = model.customer_ids
        weights = model.weight
        u_c = model.u_c
        lam = model.lam
        util_vec = {
            (j, r): [model.utility[(i, j, r)] for i in customer_ids]
            for j in model.site_ids for r in scenario_ids
        }
        n_cust = len(customer_ids)
        current = [0.0] * n_cust
        best_obj = -1.0
        best_choice: List[Tuple[int, int]] = []
        nodes = 0
        complete = True
        choice: List[Tuple[int, int]] = []

        def objective(cur: Sequence[float]) -> float:
            total = 0.0
            for k in range(n_cust):
                i = customer_ids[k]
                uc = u_c[i]
                if cur[k] != 0.0 or uc != 0.0:
                    total += weights[i] * model.omega(cur[k], i)
            return total

        def dfs(idx: int, remaining: int) -> None:
            nonlocal best_obj, best_choice, nodes, complete
            if not complete:
                return
            nodes += 1
            if nodes % 2048 == 0 and (time.perf_counter() - t0) > time_limit:
                complete = False
                return
            if idx == n_sites:
                val = objective(current)
                if val > best_obj:
                    best_obj = val
                    best_choice = list(choice)
                return
            j = model.site_ids[idx]
            dfs(idx + 1, remaining)          # site j not opened
            if not complete:
                return
            for r in scenario_ids:
                cost = model.scenario_by_id[r]["cost"]
                if cost > remaining:
                    continue
                vec = util_vec[(j, r)]
                for k in range(n_cust):
                    current[k] += vec[k]
                choice.append((j, r))
                dfs(idx + 1, remaining - cost)
                choice.pop()
                for k in range(n_cust):
                    current[k] -= vec[k]
                if not complete:
                    return

        dfs(0, model.budget)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        selected_payload = [
            {"site": j, "scenario": r,
             "cost": model.scenario_by_id[r]["cost"],
             "attractiveness": model.scenario_by_id[r]["attractiveness"]}
            for (j, r) in best_choice
        ]
        if not complete:
            return ExactSearchResult(
                status="limit",
                certified=False,
                message=(f"Brute-force reference enumeration interrupted after {nodes} "
                         f"nodes ({time_limit}s); incumbent not certified"),
                estimated_configurations=estimated,
                selected=selected_payload,
                exact_objective=(best_obj if best_choice else None),
                nodes_visited=nodes,
                scenario_representatives=scenario_ids,
                time_ms=elapsed_ms,
            )
        evaluation = evaluate_selection(model, best_choice)
        return ExactSearchResult(
            status="optimal",
            certified=True,
            message=("brute-force reference enumeration over all budget-feasible "
                     "assignments (no bound, no scenario dedupe)"),
            estimated_configurations=estimated,
            selected=selected_payload,
            exact_objective=best_obj,
            nodes_visited=nodes,
            scenario_representatives=scenario_ids,
            time_ms=elapsed_ms,
            solver_version=self.solver_version,
            evaluation=evaluation,
        )


def _exact_result_to_legacy(result: ExactSearchResult) -> Dict[str, Any]:
    """Map an ``ExactSearchResult`` to the baseline ``solve_exact_exhaustive`` dict.

    Key sets are exactly the baseline ones: the ``skipped`` branch never carried
    a ``certified`` key, the ``limit`` branch carries ``certified: False`` and the
    ``optimal`` branch carries ``certified: True`` plus ``evaluation`` and
    ``solver_version``.
    """
    if result.status == "skipped":
        return {
            "status": "skipped",
            "message": result.message,
            "estimated_configurations": result.estimated_configurations,
            "selected": [],
            "exact_objective": None,
        }
    if result.status == "limit":
        return {
            "status": "limit",
            "message": result.message,
            "estimated_configurations": result.estimated_configurations,
            "nodes_visited": result.nodes_visited,
            "pruned_nodes": result.pruned_nodes,
            "bound_checks": result.bound_checks,
            "leaves_evaluated": result.leaves_evaluated,
            "scenario_representatives": result.scenario_representatives,
            "time_ms": result.time_ms,
            "selected": result.selected,
            "exact_objective": result.exact_objective,
            "certified": False,
        }
    return {
        "status": "optimal",
        "message": result.message,
        "estimated_configurations": result.estimated_configurations,
        "nodes_visited": result.nodes_visited,
        "pruned_nodes": result.pruned_nodes,
        "bound_checks": result.bound_checks,
        "leaves_evaluated": result.leaves_evaluated,
        "scenario_representatives": result.scenario_representatives,
        "time_ms": result.time_ms,
        "selected": result.selected,
        "exact_objective": result.exact_objective,
        "evaluation": result.evaluation,
        "certified": bool(result.certified),
        "solver_version": result.solver_version,
    }


def solve_exact_exhaustive(
    model: ModelData,
    max_configurations: int = 250_000,
    time_limit: float = 10.0,
    *,
    exact_searcher: Optional[ExactSearcherPort] = None,
) -> Dict[str, Any]:
    """Certified global optimum by exhaustive DFS with admissible pruning.

    Public interface preserved from the baseline: same signature and same result
    dict.  The search itself is delegated to the ``ExactSearcherPort`` (default
    :class:`PruningDfsExactSearcher`; inject :class:`BruteForceReferenceSearcher`
    or a fake for independence/cross-check tests).

    The search covers every budget-feasible assignment (no site opened twice,
    one scenario per opened site, total cost <= budget) but prunes a subtree
    when an admissible upper bound on the true objective of every completion in
    that subtree cannot improve on the incumbent:

        UB(current, idx, R) = sum_k w_k * omega_k(current[k] + b_k(idx, R)),

    where ``b_k(idx, R)`` is the optimal value of the LP relaxation of customer
    k's multiple-choice knapsack over the remaining sites ``idx..n_sites-1``
    with remaining budget ``R`` (construction and admissibility proof:
    :func:`build_exact_bound_data`).  A node is pruned only when
    ``UB <= best - EXACT_PRUNE_REL_MARGIN * max(1, |best|)``.  Scenarios with
    identical cost and attractiveness are utility-identical for every customer,
    so the pruning DFS branches on one representative scenario per class
    (:func:`equivalent_scenario_representatives`).

    The returned status is ``optimal`` only when the complete pruned search tree
    was processed (``certified: True``); a cap skip returns ``skipped`` and a
    time interruption returns ``limit`` with ``certified: False``.
    """
    searcher: ExactSearcherPort = (
        PruningDfsExactSearcher() if exact_searcher is None else exact_searcher
    )
    result = searcher.search(
        model,
        ExactLimits(max_configurations=int(max_configurations), time_limit=float(time_limit)),
    )
    return _exact_result_to_legacy(result)


# Public-interface aliases for the two internal ports' production adapters.
DEFAULT_MILP_SOLVER = HiGHSMilpAdapter
DEFAULT_EXACT_SEARCHER = PruningDfsExactSearcher


# ---------------------------------------------------------------------------
# Unified solve orchestration seam (canonical planar + WGS84 custom maps)
# ---------------------------------------------------------------------------

LIMIT_REASON_ORDER = ("wall_clock", "phase_time", "cap", "solver_status")
METRIC_DEFINITIONS: Dict[str, str] = {
    "true_objective": "sum_i w_i * omega(sum_selected u_ijr, i)  (correct realized objective)",
    "legacy_additive_metric": (
        "sum_selected sum_i w_i * omega(u_ijr, i)  "
        "(main.py::result lines 471-480; not the true objective when >1 facility serves a customer)"
    ),
    "relative_error_true": "(exact - tla_true) / exact",
    "relative_error_legacy_additive": "(exact - tla_legacy_additive) / exact",
}


@dataclass(frozen=True)
class SolveBudgets:
    """Time, cap, and deadline budgets for one unified solve pipeline call."""

    tla_time_limit_s: float = 15.0
    exact_time_limit_s: float = 10.0
    exact_cap: int = 250_000
    run_exact: bool = True
    aggregate_deadline_s: Optional[float] = None


@dataclass(frozen=True)
class SolveOutcome:
    """Adapter-neutral result of running TLA segmentation, MILP, and optional exact search."""

    tla_available: bool
    eval_model: SolverModel
    segment_model: SolverModel
    segs: Optional[Dict[str, Any]]
    tla_segment_ms: float
    tla_limit_s: float
    tla_reason: str
    milp: Optional[Dict[str, Any]]
    exact: Optional[Dict[str, Any]]
    exact_reason: Optional[str]
    exact_limit_s: Optional[float]
    overall_limit_reason: str
    metrics: Dict[str, Any]
    elapsed_ms: float
    deadline_met: bool


def _compute_solve_metrics(
    milp: Optional[Dict[str, Any]],
    exact: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    ev = milp.get("evaluation") if isinstance(milp, Mapping) else None
    if ev is None:
        return {
            "tla_true_objective": None,
            "tla_legacy_additive_metric": None,
            "milp_upper_bound": milp.get("milp_objective") if isinstance(milp, Mapping) else None,
            "relative_error_true": None,
            "relative_error_legacy_additive": None,
        }
    metrics: Dict[str, Any] = {
        "tla_true_objective": ev["true_objective"],
        "tla_legacy_additive_metric": ev["legacy_additive_metric"],
        "milp_upper_bound": milp.get("milp_objective") if isinstance(milp, Mapping) else None,
        "definitions": dict(METRIC_DEFINITIONS),
    }
    if exact is not None and exact.get("status") == "optimal" and exact.get("exact_objective"):
        ex_obj = exact["exact_objective"]
        metrics.update({
            "exact_objective": ex_obj,
            "relative_error_true": (ex_obj - ev["true_objective"]) / ex_obj,
            "relative_error_legacy_additive": (ex_obj - ev["legacy_additive_metric"]) / ex_obj,
            "milp_bound_overestimate": (
                (milp["milp_objective"] - ev["true_objective"]) / ev["true_objective"]
                if ev["true_objective"] > 0 and milp is not None and milp.get("milp_objective") is not None
                else None
            ),
            "same_selection_as_exact": (
                sorted((s["site"], s["scenario"]) for s in milp["selected"])
                == sorted((s["site"], s["scenario"]) for s in exact["selected"])
            ),
        })
    else:
        metrics["relative_error_true"] = None
        metrics["relative_error_legacy_additive"] = None
    return metrics


def _classify_tla_reason(
    raw_status: Any,
    has_evaluation: bool,
    tla_truncated: bool,
    wall_after_tla: bool,
) -> str:
    if not has_evaluation:
        if raw_status == "not_run":
            return "wall_clock"
        if raw_status == "time_or_iteration_limit":
            return "wall_clock" if (tla_truncated or wall_after_tla) else "phase_time"
        return "solver_status"
    if raw_status == "optimal":
        return "wall_clock" if wall_after_tla else "none"
    if raw_status == "time_or_iteration_limit":
        return "wall_clock" if (tla_truncated or wall_after_tla) else "phase_time"
    return "solver_status"


def _combine_limit_reasons(tla_reason: str, exact_reason: Optional[str]) -> str:
    present = {r for r in (tla_reason, exact_reason) if r}
    for candidate in LIMIT_REASON_ORDER:
        if candidate in present:
            return candidate
    return "none"


def solve_model_pipeline(
    eval_model: SolverModel,
    epsilon: float,
    budgets: SolveBudgets,
    *,
    segment_model: Optional[SolverModel] = None,
    milp_solver: Optional[MilpSolverPort] = None,
    exact_searcher: Optional[ExactSearcherPort] = None,
) -> SolveOutcome:
    """Run TLA segmentation, MILP solve, optional exact check, and metrics behind one seam."""
    t0 = time.perf_counter()
    seg_model = eval_model if segment_model is None else segment_model
    has_deadline = budgets.aggregate_deadline_s is not None
    deadline = (t0 + float(budgets.aggregate_deadline_s)) if has_deadline else None

    if milp_solver is None and not tla_milp_available():
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        deadline_met = (
            bool(elapsed_ms <= float(budgets.aggregate_deadline_s) * 1000.0)
            if has_deadline else True
        )
        return SolveOutcome(
            tla_available=False,
            eval_model=eval_model,
            segment_model=seg_model,
            segs=None,
            tla_segment_ms=0.0,
            tla_limit_s=0.0,
            tla_reason="solver_status",
            milp=None,
            exact=None,
            exact_reason=None,
            exact_limit_s=None,
            overall_limit_reason="solver_status",
            metrics={},
            elapsed_ms=elapsed_ms,
            deadline_met=deadline_met,
        )

    # TLA phase
    t_seg = time.perf_counter()
    segs = tla_segments(seg_model, epsilon)
    seg_ms = (time.perf_counter() - t_seg) * 1000.0

    if deadline is not None:
        remaining = deadline - time.perf_counter()
        tla_limit = min(float(budgets.tla_time_limit_s), max(0.0, remaining))
        tla_truncated = tla_limit < float(budgets.tla_time_limit_s) - 1e-9
    else:
        remaining = float("inf")
        tla_limit = float(budgets.tla_time_limit_s)
        tla_truncated = False

    if deadline is not None and remaining <= 0.02:
        tla_limit = 0.0
        tla_truncated = True
        milp: Dict[str, Any] = {
            "status": "not_run",
            "message": "aggregate request deadline exhausted before the TLA MILP",
            "selected": [],
            "milp_objective": None,
            "evaluation": None,
            "tla_build_time_ms": 0.0,
            "milp_solve_time_ms": 0.0,
            "solver_version": _scipy_version(),
        }
    else:
        milp = solve_tla_milp(
            seg_model,
            segs,
            epsilon,
            time_limit=tla_limit,
            milp_solver=milp_solver,
            objective_scale=float(getattr(seg_model, "objective_scale", 1.0)),
            evaluation_model=eval_model,
        )

    wall_after_tla = (deadline is not None) and (time.perf_counter() >= deadline)
    ev = milp.get("evaluation")
    raw_status = milp.get("status")
    tla_reason = _classify_tla_reason(raw_status, ev is not None, tla_truncated, wall_after_tla)

    if ev is None:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        deadline_met = (
            bool(elapsed_ms <= float(budgets.aggregate_deadline_s) * 1000.0)
            if has_deadline else True
        )
        return SolveOutcome(
            tla_available=True,
            eval_model=eval_model,
            segment_model=seg_model,
            segs=segs,
            tla_segment_ms=seg_ms,
            tla_limit_s=tla_limit,
            tla_reason=tla_reason,
            milp=milp,
            exact=None,
            exact_reason=None,
            exact_limit_s=None,
            overall_limit_reason=tla_reason,
            metrics=_compute_solve_metrics(milp, None),
            elapsed_ms=elapsed_ms,
            deadline_met=deadline_met,
        )

    # Exact phase (optional)
    exact: Optional[Dict[str, Any]] = None
    exact_reason: Optional[str] = None
    exact_limit_used: Optional[float] = None
    if budgets.run_exact:
        if deadline is not None:
            remaining_exact = deadline - time.perf_counter()
        else:
            remaining_exact = float("inf")
        if deadline is not None and remaining_exact <= 0.02:
            est = count_configurations(
                len(eval_model.site_ids),
                eval_model.budget,
                [s["cost"] for s in eval_model.scenario_table],
            )
            exact = {
                "status": "skipped",
                "certified": False,
                "message": "exact check skipped: aggregate request deadline exhausted",
                "estimated_configurations": est,
                "selected": [],
                "exact_objective": None,
                "limit_reason": "wall_clock",
            }
            exact_reason = "wall_clock"
        else:
            exact_limit = (
                min(float(budgets.exact_time_limit_s), remaining_exact)
                if deadline is not None
                else float(budgets.exact_time_limit_s)
            )
            exact_truncated = (
                deadline is not None and exact_limit < float(budgets.exact_time_limit_s) - 1e-9
            )
            exact_limit_used = exact_limit
            ex = solve_exact_exhaustive(
                eval_model,
                max_configurations=budgets.exact_cap,
                time_limit=exact_limit,
                exact_searcher=exact_searcher,
            )
            exact = dict(ex)
            exact_after = time.perf_counter()
            ex_status = exact.get("status")
            if ex_status == "skipped":
                exact_reason = "cap"
            elif ex_status == "limit":
                exact_reason = (
                    "wall_clock"
                    if (exact_truncated or (deadline is not None and exact_after >= deadline))
                    else "phase_time"
                )
            elif ex_status == "optimal":
                exact_reason = (
                    "wall_clock" if (deadline is not None and exact_after >= deadline) else "none"
                )
            else:
                exact_reason = "solver_status"
            if deadline is not None:
                exact.setdefault("certified", False)
                exact.setdefault("selected", [])
                exact.setdefault("exact_objective", None)
                exact["limit_reason"] = exact_reason
                exact["time_limit_s"] = round(exact_limit, 4)

    overall = _combine_limit_reasons(tla_reason, exact_reason)
    metrics = _compute_solve_metrics(milp, exact)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    deadline_met = (
        bool(elapsed_ms <= float(budgets.aggregate_deadline_s) * 1000.0)
        if has_deadline else True
    )
    return SolveOutcome(
        tla_available=True,
        eval_model=eval_model,
        segment_model=seg_model,
        segs=segs,
        tla_segment_ms=seg_ms,
        tla_limit_s=tla_limit,
        tla_reason=tla_reason,
        milp=milp,
        exact=exact,
        exact_reason=exact_reason,
        exact_limit_s=exact_limit_used,
        overall_limit_reason=overall,
        metrics=metrics,
        elapsed_ms=elapsed_ms,
        deadline_met=deadline_met,
    )


def solve_wgs84_pipeline(
    model_instance: Mapping[str, Any],
    *,
    beta: float,
    lam: float,
    theta: float,
    budget: int,
    distance_unit_km: float,
    epsilon: float,
    budgets: SolveBudgets,
    milp_solver: Optional[MilpSolverPort] = None,
    exact_searcher: Optional[ExactSearcherPort] = None,
) -> SolveOutcome:
    """Build unscaled/scaled WGS84 models and run :func:`solve_model_pipeline`.

    Keeps exact per-customer normalisation (``phi' = 1``, ``lambda_i = lam * phi_i``,
    ``alpha = 1 / B_upper``) entirely inside the solver module so transport
    callers never touch rescaling math.
    """
    from .wgs84_model import build_scaled, build_unscaled

    eval_model = build_unscaled(
        model_instance, beta, lam, theta, budget, distance_unit_km
    )
    scaled_model = build_scaled(eval_model)
    return solve_model_pipeline(
        eval_model,
        epsilon,
        budgets,
        segment_model=scaled_model,
        milp_solver=milp_solver,
        exact_searcher=exact_searcher,
    )
