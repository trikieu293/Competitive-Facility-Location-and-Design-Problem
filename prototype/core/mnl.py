"""``mnl_small`` — small multinomial-logit comparison arm (Research Extension).

Approved design formula (design_v2.md §3.1(6) / §3.5; project plan v2 §4.1, §5.3):

    v_ijr     = attractiveness(r) * (dist(i, j) + 1) ** (-beta)
    v_c(i)    = u_c(i)
    P_j(i; S) = v_ijr / (v_c(i) + sum_{(j', r') in S} v_ij'r')
    MNL(S)    = sum_i w_i * sum_{(j, r) in S} P_j(i; S)

``v_ijr`` is numerically the shared model's ``ModelData.utility[(i, j, r)]`` and
``v_c(i)`` is the shared ``ModelData.u_c[i]`` (both built by
``core.bench.build_model``), so this module does not recompute distances or
attractiveness.  Interpreting those numbers as ``exp(utility)`` is one of the
stated assumptions (see ``MNL_ASSUMPTIONS``).

Scope of this arm:

* direct (closed-form) MNL probabilities for one customer / one selection;
* MNL objective ``MNL(S)`` for a feasible selection;
* exact enumeration over *small* instances (budget-feasible selections only:
  none or one scenario per site, total cost <= budget), returning ``status``
  and ``certified`` honestly: ``certified`` is ``True`` only when every
  budget-feasible selection was enumerated without a cap, time limit or
  undefined (zero-denominator) configuration;
* this file never modifies the TLA / exact (``omega``) objective or metrics in
  ``core.solve`` and never touches canonical data or golden fixtures.

The MNL objective is a *different choice model and objective* from the TLA /
exact objective.
No "better model" or universal-optimality claim is made anywhere in this module.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping as _MappingABC
from typing import Any, Dict, List, Sequence, Tuple

from .bench import CFLDModelError, ModelData
from .solve import count_configurations

MNL_MODEL_ID = "mnl_small"
MNL_OBJECTIVE_KIND = "mnl_expected_weighted_share"

#: Relative tolerance used only to group *equal-valued* optimal selections
#: (ties) after enumeration.  Float probabilities are sums of the same terms in
#: at most one different order, so mathematically equal objectives agree to
#: ~1e-15 relative; 1e-12 leaves a safe margin without merging genuinely
#: different selections.
MNL_TIE_TOL = 1.0e-12

DEFAULT_MNL_MAX_CONFIGURATIONS = 250_000
DEFAULT_MNL_TIME_LIMIT = 10.0

#: Maximum number of tied optimal selections echoed in a solver result
#: (``optimal_selection_count`` always reports the full number of ties).
MAX_REPORTED_OPTIMAL_SELECTIONS = 20

#: Explicit assumptions of the ``mnl_small`` arm.  They are echoed verbatim in
#: every exact-solver result and quoted in the comparison document.
MNL_ASSUMPTIONS: Tuple[str, ...] = (
    "v is interpreted as exp(utility): v_ijr = attractiveness(r) * (dist(i,j)+1)^(-beta)"
    " is the shared model utility u_ijr read on the exponential scale, and v_c(i) = u_c(i)"
    " = sum over competitor facilities c of attractiveness(c) * (dist(i,c)+1)^(-beta).",
    "Direct MNL choice with scale 1 over the selected controlled facilities (j,r) in S plus"
    " a single aggregate 'existing competitors' alternative with value v_c(i); customers"
    " choose independently.",
    "One single firm decides S; competitors are passive (no relocation, closing or reaction);"
    " no capacity, price, queueing, uncertainty or dynamics; weights w_i are customer"
    " multiplicities in a weighted expected share.",
    "MNL(S) = sum_i w_i * sum_{(j,r) in S} P_j(i;S) is the weighted expected probability"
    " of choosing a controlled facility (expected weighted market share), so"
    " 0 <= MNL(S) <= sum_i w_i.",
    "MNL is a DIFFERENT choice model/objective from the canonical TLA/exact omega objective"
    " omega(u,u_c) = (1 - exp(-lam*(u+u_c))) * (1 - u_c/(u+u_c)); the exponential saturation"
    " factor is absent in MNL.  Objective values are not comparable across models and no"
    " 'better model', 'equivalent', or general-optimality claim is made.",
    "Exact enumeration certifies the MNL objective only for the given instance and"
    " parameters, and only when all budget-feasible selections were covered without hitting"
    " the configuration cap, the time limit or an undefined (zero-denominator) configuration.",
)


class MNLError(CFLDModelError):
    """Base error of the ``mnl_small`` comparison arm."""


class MNLSelectionError(MNLError):
    """A selection violates MNL-arm feasibility (unknown id, site repeated, budget)."""


class MNLUndefinedError(MNLError):
    """An MNL probability or objective is undefined (zero denominator, 0/0)."""


# ---------------------------------------------------------------------------
# Selection validation
# ---------------------------------------------------------------------------

def _pair_from_item(item: Any) -> Tuple[Any, Any]:
    """Accept ``(site, scenario)`` pairs or TLA/exact-style dict payloads."""
    if isinstance(item, _MappingABC):
        if "site" not in item or "scenario" not in item:
            raise MNLSelectionError(
                "selection mapping items must carry 'site' and 'scenario' keys"
            )
        return item["site"], item["scenario"]
    if isinstance(item, (str, bytes)):
        raise MNLSelectionError("a selection item must be a (site, scenario) pair, not a string")
    try:
        j, r = item
    except Exception as exc:  # noqa: BLE001 - re-raised as a typed error
        raise MNLSelectionError(
            "each selection item must be a (site, scenario) pair or a mapping with"
            f" 'site'/'scenario' keys (got {item!r})"
        ) from exc
    return j, r


def validate_selection(model: ModelData, selected: Any) -> List[Tuple[int, int]]:
    """Validate an MNL-arm selection and return canonical ``(site, scenario)`` pairs.

    Rules (identical to the shared TLA/exact feasibility contract):

    * every site id must be one of ``model.site_ids``;
    * every scenario id must exist in ``model.scenario_table``;
    * **at most one scenario per site** (a site cannot be opened twice);
    * sum of scenario costs must be ``<= model.budget``.

    ``selected`` may be a sequence of ``(site, scenario)`` pairs or of TLA/exact
    result dicts ``{"site": ..., "scenario": ...}``.  The returned pairs are
    ordered by ``model.site_ids``.  Raises :class:`MNLSelectionError` on any
    violation; an empty selection is valid and always budget-feasible.
    """
    if selected is None:
        return []
    if isinstance(selected, _MappingABC) or isinstance(selected, (str, bytes)):
        raise MNLSelectionError(
            "selected must be a sequence of (site, scenario) pairs or selection dicts,"
            " not a single mapping/string"
        )
    try:
        items = list(selected)
    except TypeError as exc:
        raise MNLSelectionError("selected must be an iterable of selection items") from exc

    site_order = {j: k for k, j in enumerate(model.site_ids)}
    pairs: List[Tuple[int, int]] = []
    seen_sites = set()
    for item in items:
        j, r = _pair_from_item(item)
        try:
            known_site = j in site_order
            known_scenario = r in model.scenario_by_id
        except TypeError as exc:  # unhashable id
            raise MNLSelectionError(f"unhashable site/scenario id in selection item {item!r}") from exc
        if not known_site:
            raise MNLSelectionError(
                f"unknown site id {j!r}; known site ids are {list(model.site_ids)}"
            )
        if not known_scenario:
            raise MNLSelectionError(
                f"unknown scenario id {r!r}; known scenario ids are"
                f" {sorted(model.scenario_by_id)}"
            )
        if j in seen_sites:
            raise MNLSelectionError(
                f"site {j!r} appears more than once; at most one scenario per site is allowed"
            )
        seen_sites.add(j)
        pairs.append((j, r))

    budget_used = sum(model.scenario_by_id[r]["cost"] for (_, r) in pairs)
    if budget_used > model.budget:
        raise MNLSelectionError(
            f"selection cost {budget_used} exceeds the budget {model.budget}"
        )
    pairs.sort(key=lambda p: site_order[p[0]])
    return pairs


def selection_cost(model: ModelData, selected: Any) -> int:
    """Total scenario cost of a validated selection."""
    pairs = validate_selection(model, selected)
    return int(sum(model.scenario_by_id[r]["cost"] for (_, r) in pairs))


def selection_payload(model: ModelData, selected: Any) -> List[Dict[str, Any]]:
    """Return the TLA/exact-style list of dicts for a validated selection."""
    pairs = validate_selection(model, selected)
    return [
        {
            "site": j,
            "scenario": r,
            "cost": model.scenario_by_id[r]["cost"],
            "attractiveness": model.scenario_by_id[r]["attractiveness"],
        }
        for (j, r) in pairs
    ]


# ---------------------------------------------------------------------------
# MNL probabilities and objective (closed form)
# ---------------------------------------------------------------------------

def _customer_row(model: ModelData, customer: Any, pairs: Sequence[Tuple[int, int]]) -> Dict[str, Any]:
    """Per-customer MNL row for an already validated selection.

    Raises :class:`MNLUndefinedError` when the denominator
    ``v_c(i) + sum_{(j,r) in S} v_ijr`` is zero (probabilities are 0/0).
    Raises :class:`MNLError` on negative or non-finite values.
    """
    w = model.weight[customer]
    vc = float(model.u_c[customer])
    if not math.isfinite(vc) or vc < 0.0:
        raise MNLError(
            f"customer {customer}: competitor value v_c must be finite and >= 0 (got {vc!r})"
        )

    facilities = []
    for (j, r) in pairs:
        v = float(model.utility[(customer, j, r)])
        if not math.isfinite(v) or v < 0.0:
            raise MNLError(
                f"customer {customer}, site {j}, scenario {r}: MNL value must be"
                f" finite and >= 0 (got {v!r})"
            )
        facilities.append((j, r, v))

    controlled = float(sum(v for (_, _, v) in facilities))
    denominator = vc + controlled
    if not (denominator > 0.0) or not math.isfinite(denominator):
        raise MNLUndefinedError(
            f"customer {customer}: MNL denominator is zero (v_c={vc!r},"
            f" selected value sum={controlled!r}); choice probabilities are undefined (0/0)"
        )

    probs = [
        {
            "site": j,
            "scenario": r,
            "value": v,
            "probability": v / denominator,
        }
        for (j, r, v) in facilities
    ]
    p_control = controlled / denominator
    return {
        "customer": customer,
        "weight": w,
        "competitor_value": vc,
        "controlled_value": controlled,
        "denominator": denominator,
        "probabilities": probs,
        "competitor_probability": vc / denominator,
        "controlled_probability": p_control,
        "weighted_share": w * p_control,
        "probability_sum": (vc + controlled) / denominator,
        "degenerate": False,
    }


def mnl_probability(model: ModelData, customer: Any, selected: Any = ()) -> Dict[str, Any]:
    """MNL choice probabilities for one customer and a feasible selection.

    Formula: ``P_j(i; S) = v_ijr / (v_c(i) + sum_{(j',r') in S} v_ij'r')``.
    The returned dict reports, per selected facility, its value and probability,
    plus the aggregate competitor probability, the controlled probability and a
    probability sum that equals 1 whenever the denominator is positive.

    Raises :class:`MNLSelectionError` for an infeasible selection,
    :class:`MNLUndefinedError` when the denominator is zero, and
    :class:`MNLError` for unknown customers or negative/non-finite values.
    """
    if customer not in model.weight:
        raise MNLError(f"unknown customer id {customer!r}")
    pairs = validate_selection(model, selected)
    return _customer_row(model, customer, pairs)


def mnl_objective(model: ModelData, selected: Any = ()) -> Dict[str, Any]:
    """Evaluate ``MNL(S) = sum_i w_i * sum_{(j,r) in S} P_j(i; S)`` (closed form).

    The selection is validated first (see :func:`validate_selection`).  For a
    customer whose denominator is zero:

    * if ``S`` is empty, the inner sum over ``(j,r) in S`` is empty, so the
      customer's controlled-share contribution is 0.0 by definition; the row is
      flagged ``degenerate=True`` with ``None`` probabilities and the customer id
      is listed in ``degenerate_customers``;
    * if ``S`` is non-empty, ``MNL(S)`` is undefined (0/0) and
      :class:`MNLUndefinedError` is raised.

    Returns a dict with the validated payload, the objective, budget use and the
    per-customer rows (each row is the same shape as :func:`mnl_probability`).
    """
    pairs = validate_selection(model, selected)
    is_empty = len(pairs) == 0
    per_customer: List[Dict[str, Any]] = []
    degenerate: List[Any] = []
    objective = 0.0
    for i in model.customer_ids:
        try:
            row = _customer_row(model, i, pairs)
        except MNLUndefinedError:
            if not is_empty:
                raise
            degenerate.append(i)
            row = {
                "customer": i,
                "weight": model.weight[i],
                "competitor_value": float(model.u_c[i]),
                "controlled_value": 0.0,
                "denominator": 0.0,
                "probabilities": [],
                "competitor_probability": None,
                "controlled_probability": None,
                "weighted_share": 0.0,
                "probability_sum": None,
                "degenerate": True,
            }
        objective += row["weighted_share"]
        per_customer.append(row)

    return {
        "model": MNL_MODEL_ID,
        "objective_kind": MNL_OBJECTIVE_KIND,
        "selected": [
            {
                "site": j,
                "scenario": r,
                "cost": model.scenario_by_id[r]["cost"],
                "attractiveness": model.scenario_by_id[r]["attractiveness"],
            }
            for (j, r) in pairs
        ],
        "objective": objective,
        "budget": model.budget,
        "budget_used": int(sum(model.scenario_by_id[r]["cost"] for (_, r) in pairs)),
        "total_weight": sum(model.weight[i] for i in model.customer_ids),
        "per_customer": per_customer,
        "degenerate_customers": degenerate,
    }


# ---------------------------------------------------------------------------
# Exact enumeration on small instances
# ---------------------------------------------------------------------------

def count_mnl_configurations(model: ModelData) -> int:
    """Number of budget-feasible selections (none or one scenario per site).

    Counted with the shared :func:`core.solve.count_configurations` DP over every
    scenario label (no symmetry collapsing), so the cap compares the same
    quantity the solver enumerates.
    """
    costs = [int(s["cost"]) for s in model.scenario_table]
    return int(count_configurations(len(model.site_ids), model.budget, costs))


def _base_result(model: ModelData, **overrides: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "model": MNL_MODEL_ID,
        "objective_kind": MNL_OBJECTIVE_KIND,
        "status": "error",
        "certified": False,
        "message": "",
        "estimated_configurations": 0,
        "configurations_enumerated": 0,
        "undefined_configurations": 0,
        "max_configurations": None,
        "time_limit": None,
        "budget": int(model.budget),
        "selected": [],
        "mnl_objective": None,
        "evaluation": None,
        "optimal_selection_count": 0,
        "optimal_selections": [],
        "time_ms": 0.0,
        "assumptions": MNL_ASSUMPTIONS,
    }
    out.update(overrides)
    return out


def solve_mnl_exact_small(
    model: ModelData,
    *,
    max_configurations: int = DEFAULT_MNL_MAX_CONFIGURATIONS,
    time_limit: Any = DEFAULT_MNL_TIME_LIMIT,
) -> Dict[str, Any]:
    """Exact MNL enumeration over small instances (one scenario per site, budget).

    Enumerates every budget-feasible selection (site not opened, or opened with
    exactly one scenario; total cost <= budget), including the empty selection,
    and returns the selection maximising ``MNL(S)``.

    Status / certification contract (never overstated):

    * ``"optimal"`` / ``certified=True``: the full search space was enumerated,
      no configuration was undefined, and the enumerated leaf count equals the
      DP estimate.  The reported objective is the *MNL* optimum only.
    * ``"skipped"`` / ``certified=False``: ``estimated_configurations >
      max_configurations``; no enumeration was run and no objective is reported.
    * ``"limit"`` / ``certified=False``: a time limit interrupted the DFS; the
      best incumbent found so far is reported (possibly none) but not certified.
    * ``"undefined_configurations"`` / ``certified=False``: every selection was
      visited but at least one feasible selection had an undefined MNL
      objective (zero denominator for some customer); the best well-defined
      incumbent is reported but global MNL optimality is not certified.
    * ``"incomplete_enumeration"`` / ``certified=False``: defensive guard; the
      enumerated leaf count disagrees with the DP estimate.

    Ties are grouped with relative tolerance ``MNL_TIE_TOL``; the full tie count
    is ``optimal_selection_count`` and up to ``MAX_REPORTED_OPTIMAL_SELECTIONS``
    tied selections are echoed in ``optimal_selections`` when certified.
    """
    if (
        not isinstance(max_configurations, int)
        or isinstance(max_configurations, bool)
        or max_configurations < 0
    ):
        raise MNLError("max_configurations must be a non-negative integer")
    if time_limit is not None:
        if (
            isinstance(time_limit, bool)
            or not isinstance(time_limit, (int, float))
            or not math.isfinite(float(time_limit))
        ):
            raise MNLError("time_limit must be None or a finite number of seconds")
        time_limit = float(time_limit)
        if time_limit < 0.0:
            raise MNLError("time_limit must be >= 0")

    estimated = count_mnl_configurations(model)
    if estimated > max_configurations:
        return _base_result(
            model,
            status="skipped",
            message=(
                f"{estimated} budget-feasible MNL selections exceed the cap of"
                f" {max_configurations}; no enumeration was run and the MNL optimum"
                " is not certified"
            ),
            estimated_configurations=estimated,
            max_configurations=max_configurations,
            time_limit=time_limit,
        )

    sites = list(model.site_ids)
    scenario_ids = [s["id"] for s in model.scenario_table]
    t0 = time.perf_counter()
    state: Dict[str, Any] = {
        "timed_out": False,
        "leaves": 0,
        "undefined": 0,
        "best_obj": None,
        "best_pairs": None,
        "best_eval": None,
        "ties": [],
    }
    current: List[Tuple[int, int]] = []

    def consider() -> None:
        state["leaves"] += 1
        try:
            ev = mnl_objective(model, current)
        except MNLUndefinedError:
            state["undefined"] += 1
            return
        val = ev["objective"]
        best = state["best_obj"]
        if best is None or val > best + MNL_TIE_TOL * max(1.0, abs(best)):
            state["best_obj"] = val
            state["best_pairs"] = list(current)
            state["best_eval"] = ev
            state["ties"] = [list(current)]
        elif abs(val - best) <= MNL_TIE_TOL * max(1.0, abs(best)):
            state["ties"].append(list(current))

    def dfs(idx: int, remaining: int) -> None:
        if state["timed_out"]:
            return
        if time_limit is not None and (time.perf_counter() - t0) > time_limit:
            state["timed_out"] = True
            return
        if idx == len(sites):
            consider()
            return
        j = sites[idx]
        dfs(idx + 1, remaining)  # option: site j not opened
        if state["timed_out"]:
            return
        for r in scenario_ids:
            cost = int(model.scenario_by_id[r]["cost"])
            if cost > remaining:
                continue
            current.append((j, r))
            dfs(idx + 1, remaining - cost)
            current.pop()
            if state["timed_out"]:
                return

    if time_limit is not None and time_limit <= 0.0:
        state["timed_out"] = True
    else:
        dfs(0, int(model.budget))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    best_pairs = state["best_pairs"]
    best_selected = selection_payload(model, best_pairs) if best_pairs is not None else []
    common = dict(
        estimated_configurations=estimated,
        configurations_enumerated=state["leaves"],
        undefined_configurations=state["undefined"],
        max_configurations=max_configurations,
        time_limit=time_limit,
        selected=best_selected,
        mnl_objective=state["best_obj"],
        evaluation=state["best_eval"],
        time_ms=elapsed_ms,
    )

    if state["timed_out"]:
        return _base_result(
            model,
            status="limit",
            certified=False,
            message=(
                f"time limit of {time_limit}s interrupted the MNL enumeration after"
                f" {state['leaves']} of {estimated} budget-feasible selections; the"
                " incumbent is not certified"
            ),
            **common,
        )

    if state["undefined"] > 0:
        return _base_result(
            model,
            status="undefined_configurations",
            certified=False,
            message=(
                f"all {state['leaves']} budget-feasible selections were visited, but"
                f" {state['undefined']} had an undefined MNL objective (zero denominator);"
                " the best well-defined incumbent is reported, but global MNL"
                " optimality over all feasible selections is not certified"
            ),
            **common,
        )

    if state["leaves"] != estimated:
        return _base_result(
            model,
            status="incomplete_enumeration",
            certified=False,
            message=(
                f"enumerated {state['leaves']} selections but the DP estimate was"
                f" {estimated}; the MNL optimum is not certified"
            ),
            **common,
        )

    ties = state["ties"]
    return _base_result(
        model,
        status="optimal",
        certified=True,
        message=(
            f"complete enumeration of all {estimated} budget-feasible MNL selections;"
            " certified optimal for the MNL objective only (not the TLA/exact omega"
            " objective)"
        ),
        optimal_selection_count=len(ties),
        optimal_selections=[
            selection_payload(model, t) for t in ties[:MAX_REPORTED_OPTIMAL_SELECTIONS]
        ],
        **common,
    )


__all__ = [
    "DEFAULT_MNL_MAX_CONFIGURATIONS",
    "DEFAULT_MNL_TIME_LIMIT",
    "MAX_REPORTED_OPTIMAL_SELECTIONS",
    "MNL_ASSUMPTIONS",
    "MNL_MODEL_ID",
    "MNL_OBJECTIVE_KIND",
    "MNL_TIE_TOL",
    "MNLError",
    "MNLSelectionError",
    "MNLUndefinedError",
    "count_mnl_configurations",
    "mnl_objective",
    "mnl_probability",
    "selection_cost",
    "selection_payload",
    "solve_mnl_exact_small",
    "validate_selection",
]
