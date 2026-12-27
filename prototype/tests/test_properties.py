"""Hypothesis property tests for the CFLDP prototype core (task 9).

Run from the repository root:
    python -m unittest prototype.tests.test_properties -v
    (or: python -m unittest discover -s prototype/tests -v)

Properties
----------
(a) omega monotonicity in u and derivative consistency on generated valid
    (u_c, lam, u) values.
(b) count_configurations equals brute-force enumeration for small
    n_sites / budget / costs.
(c) The exact-DFS admissible upper bound is >= the true objective for every
    feasible partial selection and completion, and the bound-enabled exact
    solver reproduces the brute-force optimum on small generated instances.
(d) MILP >= exact >= selected-true, asserted only under explicit
    preconditions: MILP status == "optimal", exact status == "optimal" with
    certified == True, and both solves use the same model object.
    selected-true := evaluate_selection(model, tla selected).true_objective.
(e) Structural invariants of the faithful TLA segmentation that are actually
    true: finite non-negative segment widths/slopes, pwl_value monotone in u,
    pwl_value(0) == 0.  The false unconditional
    omega <= PWL <= (1 + eps) * omega is NOT asserted for the faithful port
    (its slack accumulates above the nominal epsilon; see test_cfldp.py).

The Hypothesis settings used here disable the example database (so no
.hypothesis directory is written into the checkout) and the per-example
deadline (pure-Python model construction can exceed the 200 ms default on a
slow runner), and bound max_examples so this module stays well under ~20 s.
No custom HYPOTHESIS_PROFILE is required; the defaults work.
"""

from __future__ import annotations

import itertools
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "prototype"))

# Keep Hypothesis's on-disk storage (constants, example database) outside the
# checkout so running the tests never creates a .hypothesis/ directory in the
# repository root.
os.environ.setdefault(
    "HYPOTHESIS_STORAGE_DIRECTORY",
    str(Path(tempfile.gettempdir()) / "cfldp_hypothesis_storage"),
)

from core import cfldp as C  # noqa: E402

try:
    from hypothesis import given, settings, strategies as st
    HYPOTHESIS_OK = True
except Exception:  # pragma: no cover - only when hypothesis is not installed
    HYPOTHESIS_OK = False

    def given(*args, **kwargs):
        def _decorator(fn):
            return fn
        return _decorator

    def settings(*args, **kwargs):
        def _decorator(fn):
            return fn
        return _decorator

    class _StubStrategies:
        def __getattr__(self, name):
            return lambda *a, **k: None

    st = _StubStrategies()  # type: ignore[assignment]

MILP_OK = C.tla_milp_available()

# Moderate parameter ranges: small instances where brute force is cheap and
# the faithful TLA segmentation is numerically well behaved.
_SMALL_N = st.sampled_from([9, 10, 12, 15])
_SMALL_SEED = st.integers(min_value=0, max_value=5000)
_BETA = st.floats(min_value=0.5, max_value=2.0)
_LAM = st.floats(min_value=0.3, max_value=3.0)
_THETA = st.floats(min_value=0.3, max_value=2.0)


def _brute_force_optimum(model):
    """Independent exhaustive enumeration over (none | scenario) per site."""
    sites = model.site_ids
    sc_ids = [s["id"] for s in model.scenario_table]
    options = [None] + sc_ids
    best = -1.0
    best_sel = ()
    for combo in itertools.product(options, repeat=len(sites)):
        sel = [(j, r) for j, r in zip(sites, combo) if r is not None]
        if sum(model.scenario_by_id[r]["cost"] for _, r in sel) > model.budget:
            continue
        val = C.evaluate_selection(model, sel)["true_objective"]
        if val > best:
            best = val
            best_sel = tuple(sel)
    return best, best_sel


def _check_bound_admissible_everywhere(testcase, model):
    """Check UB >= true objective for every feasible DFS prefix and completion.

    Enumerates every partial selection over the prefix sites 0..idx-1 (for all
    idx) and every budget-feasible completion over the suffix sites idx..n-1.
    Returns (number of (prefix, completion) pairs checked, minimum slack).
    """
    bound_data = C.build_exact_bound_data(model)
    sites = model.site_ids
    sc_ids = [s["id"] for s in model.scenario_table]
    cost = {s["id"]: s["cost"] for s in model.scenario_table}
    n_sites = len(sites)
    n_cust = len(model.customer_ids)
    checked = 0
    min_slack = float("inf")

    def completions(idx, remaining, sel):
        if idx == n_sites:
            yield C.evaluate_selection(model, list(sel))["true_objective"]
            return
        j = sites[idx]
        yield from completions(idx + 1, remaining, sel)
        for r in sc_ids:
            c = cost[r]
            if c <= remaining:
                sel.append((j, r))
                yield from completions(idx + 1, remaining - c, sel)
                sel.pop()

    def prefixes(idx, remaining, sel, cur):
        nonlocal checked, min_slack
        ub = bound_data.upper_bound(cur, idx, remaining)
        for obj in completions(idx, remaining, list(sel)):
            checked += 1
            min_slack = min(min_slack, ub - obj)
            # 1e-12 relative slack only for floating-point rounding of the
            # true object (summation order differences ~1 ulp).
            testcase.assertGreaterEqual(ub, obj - 1e-12 * max(1.0, abs(obj)))
        if idx < n_sites:
            j = sites[idx]
            # site j not opened
            prefixes(idx + 1, remaining, sel, cur)
            # site j opened with one scenario
            for r in sc_ids:
                c = cost[r]
                if c <= remaining:
                    vec = [model.utility[(i, j, r)] for i in model.customer_ids]
                    prefixes(idx + 1, remaining - c, sel + [(j, r)],
                             [cur[k] + vec[k] for k in range(n_cust)])

    prefixes(0, model.budget, [], [0.0] * n_cust)
    return checked, min_slack


# ---------------------------------------------------------------------------
# (a) omega monotonicity and derivative consistency
# ---------------------------------------------------------------------------
@unittest.skipUnless(HYPOTHESIS_OK, "hypothesis not installed")
class TestOmegaProperties(unittest.TestCase):
    @settings(max_examples=150, deadline=None, database=None)
    @given(
        uc=st.floats(min_value=0.05, max_value=5.0),
        lam=st.floats(min_value=0.05, max_value=5.0),
        u1=st.floats(min_value=0.0, max_value=10.0),
        du=st.floats(min_value=0.0, max_value=10.0),
    )
    def test_omega_monotone_and_derivative_consistent(self, uc, lam, u1, du):
        u2 = u1 + du
        o1 = C.get_omega(u1, uc, lam)
        o2 = C.get_omega(u2, uc, lam)
        self.assertGreaterEqual(o1, 0.0)
        self.assertLess(o1, 1.0)
        self.assertLessEqual(o1, o2 + 1e-15)          # monotone non-decreasing in u
        self.assertLess(o2, 1.0)
        d1 = C.get_omega_derivative(u1, uc, lam)
        self.assertGreaterEqual(d1, 0.0)              # derivative sign
        if u1 == 0.0:
            # Closed form at 0 (no finite-difference truncation error):
            # omega'(0) = (1 - exp(-lam*uc)) / uc.
            self.assertAlmostEqual(d1, (1.0 - math.exp(-lam * uc)) / uc, delta=1e-12)
        else:
            # Central difference with a step scaled to the local curvature
            # scale (curvature at u is ~1/(u+uc)^2): O(h^2) truncation error.
            h = 1e-5 * max(1.0, u1, uc)
            num = (C.get_omega(u1 + h, uc, lam) - C.get_omega(u1 - h, uc, lam)) / (2.0 * h)
            self.assertAlmostEqual(num, d1, delta=5e-5 * max(1.0, abs(d1)))
        # g(0) = 0 and g'(0) = 0 identities used by the omega formulas
        self.assertEqual(C.get_g(0.0, lam), 0.0)
        self.assertEqual(C.get_g_derivative(0.0, lam), 0.0)


# ---------------------------------------------------------------------------
# (b) count_configurations vs brute force
# ---------------------------------------------------------------------------
@unittest.skipUnless(HYPOTHESIS_OK, "hypothesis not installed")
class TestCountConfigurationsProperties(unittest.TestCase):
    @settings(max_examples=120, deadline=None, database=None)
    @given(
        n_sites=st.integers(min_value=0, max_value=5),
        budget=st.integers(min_value=0, max_value=6),
        costs=st.lists(st.integers(min_value=1, max_value=4), min_size=0, max_size=3),
    )
    def test_count_configurations_matches_bruteforce(self, n_sites, budget, costs):
        expected = 0
        for combo in itertools.product([0] + list(costs), repeat=n_sites):
            if sum(combo) <= budget:
                expected += 1
        self.assertEqual(C.count_configurations(n_sites, budget, costs), expected)


# ---------------------------------------------------------------------------
# (c) bound admissibility / exact solver vs brute force
# ---------------------------------------------------------------------------
@unittest.skipUnless(HYPOTHESIS_OK, "hypothesis not installed")
class TestExactBoundProperties(unittest.TestCase):
    @settings(max_examples=25, deadline=None, database=None)
    @given(
        n=st.sampled_from([9, 10, 12]),
        seed=_SMALL_SEED,
        budget=st.integers(min_value=1, max_value=5),
        beta=_BETA, lam=_LAM, theta=_THETA,
    )
    def test_bound_admissible_for_every_prefix_and_completion(self, n, seed, budget, beta, lam, theta):
        model = C.build_model(C.generate_instance(n, seed), beta, lam, theta, budget=budget)
        checked, min_slack = _check_bound_admissible_everywhere(self, model)
        self.assertGreater(checked, 0)
        # At a leaf the bound degenerates to the true objective, so the
        # minimum slack is ~0 and never materially negative.
        self.assertGreater(min_slack, -1e-11)
        self.assertTrue(math.isfinite(min_slack))

    @settings(max_examples=20, deadline=None, database=None)
    @given(
        n=_SMALL_N,
        seed=_SMALL_SEED,
        budget=st.integers(min_value=1, max_value=6),
        beta=_BETA, lam=_LAM, theta=_THETA,
    )
    def test_exact_solver_matches_bruteforce(self, n, seed, budget, beta, lam, theta):
        model = C.build_model(C.generate_instance(n, seed), beta, lam, theta, budget=budget)
        bf_best, _bf_sel = _brute_force_optimum(model)
        res = C.solve_exact_exhaustive(model, max_configurations=1_000_000, time_limit=30.0)
        self.assertEqual(res["status"], "optimal")
        self.assertTrue(res["certified"])
        self.assertAlmostEqual(res["exact_objective"], bf_best, delta=1e-9)
        selected = [(s["site"], s["scenario"]) for s in res["selected"]]
        ev = C.evaluate_selection(model, selected)
        self.assertLessEqual(ev["budget_used"], budget)
        self.assertAlmostEqual(ev["true_objective"], res["exact_objective"],
                               delta=1e-12 * max(1.0, abs(res["exact_objective"])))
        self.assertAlmostEqual(ev["true_objective"], bf_best, delta=1e-9)


# ---------------------------------------------------------------------------
# (d) MILP >= exact >= selected-true under explicit preconditions
# ---------------------------------------------------------------------------
@unittest.skipUnless(HYPOTHESIS_OK, "hypothesis not installed")
@unittest.skipUnless(MILP_OK, "SciPy MILP (HiGHS) not installed")
class TestMilpExactProperties(unittest.TestCase):
    @settings(max_examples=12, deadline=None, database=None)
    @given(
        n=st.sampled_from([9, 12, 15]),
        seed=st.integers(min_value=0, max_value=3000),
        budget=st.integers(min_value=2, max_value=6),
        beta=_BETA, lam=_LAM, theta=_THETA,
        eps=st.sampled_from([0.02, 0.05, 0.1]),
    )
    def test_milp_ge_exact_ge_selected_true_under_preconditions(
            self, n, seed, budget, beta, lam, theta, eps):
        inst = C.generate_instance(n, seed)
        model = C.build_model(inst, beta, lam, theta, budget=budget)
        segments = C.tla_segments(model, eps)
        milp = C.solve_tla_milp(model, segments, eps, time_limit=10.0)
        exact = C.solve_exact_exhaustive(model, max_configurations=1_000_000, time_limit=30.0)

        # Explicit preconditions for the inequality chain:
        #  * both solves use the same model object;
        #  * MILP status is optimal (not time/iteration limit or invalid);
        #  * exact status is optimal and certified.
        if milp["status"] != "optimal":
            return
        if exact["status"] != "optimal" or not exact.get("certified"):
            return

        selected = [(s["site"], s["scenario"]) for s in milp["selected"]]
        ev_sel = C.evaluate_selection(model, selected)
        # selected-true := true objective of the TLA MILP selection, evaluated
        # on the same model with the true (non-PWL) objective.
        selected_true = ev_sel["true_objective"]
        self.assertLessEqual(ev_sel["budget_used"], budget)
        scale = max(1.0, abs(exact["exact_objective"]))
        tol = 1e-6 * scale
        # MILP upper bound >= certified exact optimum >= true objective of the
        # selection the MILP returned.
        self.assertGreaterEqual(milp["milp_objective"] + tol, exact["exact_objective"])
        self.assertGreaterEqual(exact["exact_objective"] + tol, selected_true)
        self.assertGreaterEqual(milp["milp_objective"] + tol, selected_true)


# ---------------------------------------------------------------------------
# (e) faithful TLA structural invariants (no false epsilon claim)
# ---------------------------------------------------------------------------
@unittest.skipUnless(HYPOTHESIS_OK, "hypothesis not installed")
class TestFaithfulTlaInvariantProperties(unittest.TestCase):
    @settings(max_examples=12, deadline=None, database=None)
    @given(
        n=st.sampled_from([9, 12, 15, 20]),
        seed=st.integers(min_value=0, max_value=5000),
        budget=st.integers(min_value=1, max_value=6),
        beta=_BETA, lam=_LAM, theta=_THETA,
        eps=st.sampled_from([0.02, 0.05, 0.1]),
    )
    def test_faithful_segment_invariants(self, n, seed, budget, beta, lam, theta, eps):
        inst = C.generate_instance(n, seed)
        model = C.build_model(inst, beta, lam, theta, budget=budget)
        seg = C.tla_segments(model, eps)
        self.assertEqual(set(seg["l_dict"]), set(model.customer_ids))
        for i in model.customer_ids:
            L = seg["l_dict"][i]
            self.assertGreaterEqual(L, 1)
            total_width = 0.0
            for l in range(1, L + 1):
                a = seg["a_dict"][(i, l)]
                b = seg["b_dict"][(i, l)]
                self.assertTrue(math.isfinite(a))
                self.assertTrue(math.isfinite(b))
                self.assertGreaterEqual(a, 0.0)    # non-negative segment width
                self.assertGreaterEqual(b, 0.0)    # non-negative segment slope
                total_width += a
            phi = model.phi[i]
            self.assertAlmostEqual(total_width, phi, delta=1e-6 * max(1.0, phi))
            # pwl_value(0) == 0 and pwl_value non-decreasing in u (slopes >= 0)
            self.assertEqual(C.pwl_value(seg, i, 0.0), 0.0)
            grid = [phi * k / 16.0 for k in range(17)]
            vals = [C.pwl_value(seg, i, u) for u in grid]
            self.assertEqual(vals[0], 0.0)
            for v1, v2 in zip(vals, vals[1:]):
                self.assertLessEqual(v1, v2 + 1e-12 * max(1.0, abs(v2)))
        # NOTE: omega <= PWL <= (1 + eps) * omega is deliberately NOT asserted:
        # for the faithful port the upper inequality is false (documented slack
        # accumulation above the nominal epsilon, see test_cfldp.py).


if __name__ == "__main__":
    unittest.main()
