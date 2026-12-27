"""Tests: ``mnl_small`` small multinomial-logit comparison arm.

Covers the ``mnl_small`` comparison arm properties:

* hand-computed 2-customer / 1-site fixture (exact rational values);
* probability normalisation (per-customer probabilities + competitor share = 1);
* objective bounds / identity (MNL(S) = sum_i w_i * U_i / (v_c(i) + U_i)) and
  monotonicity when a facility is added;
* selection feasibility validation (unknown site/scenario, one scenario per
  site, budget) and order invariance;
* explicit zero-denominator / degenerate-customer handling (typed errors,
  flagged degenerate empty-selection rows, honest solver status);
* exact enumeration on the fixed small shared cases (>= 3) cross-checked by an
  independent itertools brute force, with status/certification honesty for the
  cap, time limit, undefined configurations and tied optima;
* deterministic repeat and non-mutation of the TLA/exact metrics.

Run from the repository root:
    python -m unittest prototype.tests.test_mnl -v
or:
    python -m unittest discover -s prototype/tests -p "test_mnl.py" -v
"""

from __future__ import annotations

import copy
import itertools
import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "prototype"))

from core import cfldp as C  # noqa: E402
from core import mnl  # noqa: E402

MILP_OK = C.tla_milp_available()

SITE_FIXTURE = 101


# ---------------------------------------------------------------------------
# Instances and shared cases
# ---------------------------------------------------------------------------

def make_instance(customers, sites, competitors, scenarios):
    """Minimal ``cfldp.instance.v1`` dict (only the fields build_model reads)."""
    return {
        "schema": "cfldp.instance.v1",
        "customers": customers,
        "controlled_sites": sites,
        "competitor_facilities": competitors,
        "scenarios": scenarios,
    }


def fixture_2c_1s_instance():
    """Hand-computed 2-customer / 1-site fixture.

    Customer 1 (0,0) w=2; customer 2 (10,0) w=1.
    Site 101 at (10,0) -> dist(c2,101)=0.1 (coincident rule), dist(c1,101)=10.
    Competitor 201 at (0,0), attractiveness 2 -> dist(c1,201)=0.1, dist(c2,201)=10.
    Scenarios: 1 -> levels [0,0] cost 1 attr 1; 2 -> levels [1,0] cost 2 attr 2
    (theta = 1, beta = 1, budget = 2).
    """
    return make_instance(
        customers=[
            {"id": 1, "x": 0, "y": 0, "weight": 2, "role": "customer_only"},
            {"id": 2, "x": 10, "y": 0, "weight": 1, "role": "customer_only"},
        ],
        sites=[{"id": SITE_FIXTURE, "x": 10, "y": 0, "label": "S101"}],
        competitors=[{"id": 201, "x": 0, "y": 0, "attractiveness": 2}],
        scenarios=[{"id": 1, "levels": [0, 0]}, {"id": 2, "levels": [1, 0]}],
    )


def no_competitor_instance():
    """Same layout as the fixture but with no competitor (v_c(i) = 0)."""
    inst = fixture_2c_1s_instance()
    inst["competitor_facilities"] = []
    return inst


def symmetric_two_sites_instance():
    """Two utility-identical sites (same coordinates) -> MNL tie (budget 1)."""
    return make_instance(
        customers=[{"id": 1, "x": 0, "y": 0, "weight": 1, "role": "customer_only"}],
        sites=[
            {"id": 101, "x": 5, "y": 5, "label": "S1"},
            {"id": 102, "x": 5, "y": 5, "label": "S2"},
        ],
        competitors=[{"id": 201, "x": 10, "y": 0, "attractiveness": 2}],
        scenarios=[{"id": 1, "levels": [0, 0]}],
    )


def asymmetric_diff_instance():
    """Synthetic 4-customer / 3-site / 2-scenario fixture where the MNL optimum
    differs from the exact (omega) optimum.

    Origin (disclosed): first differing case found by a seeded random search
    (``random.Random(20261224)``, trial index 5; search over small synthetic
    instances).  It was chosen *to illustrate a difference*, not because either
    model is better; it is a simple fixture, not a canonical instance.
    """
    return make_instance(
        customers=[
            {"id": 1, "x": 10, "y": 4, "weight": 2, "role": "customer_only"},
            {"id": 2, "x": 7, "y": 9, "weight": 1, "role": "customer_only"},
            {"id": 3, "x": 20, "y": 13, "weight": 1, "role": "customer_only"},
            {"id": 4, "x": 6, "y": 3, "weight": 1, "role": "customer_only"},
        ],
        sites=[
            {"id": 101, "x": 15, "y": 15, "label": "S1"},
            {"id": 102, "x": 1, "y": 6, "label": "S2"},
            {"id": 103, "x": 12, "y": 5, "label": "S3"},
        ],
        competitors=[{"id": 200, "x": 13, "y": 19, "attractiveness": 4}],
        scenarios=[{"id": 1, "levels": [0]}, {"id": 2, "levels": [1]}],
    )


def shared_cases():
    """The fixed small shared cases (>= 3) used by the tests.

    Each entry: name, origin, instance, beta, lam, theta, budget, epsilon.
    """
    return [
        {
            "name": "fixture_2c_1s",
            "origin": "hand-computed 2-customer/1-site fixture (exercises the coincident-coordinate 0.1 distance rule)",
            "instance": fixture_2c_1s_instance(),
            "beta": 1.0, "lam": 1.0, "theta": 1.0, "budget": 2, "epsilon": 0.05,
        },
        {
            "name": "canonical_n9_seed100",
            "origin": "canonical generator generate_instance(9, 100) (same instance as test_cfldp.test_n9_boundary_tla_matches_exact)",
            "instance": C.generate_instance(9, 100),
            "beta": 1.0, "lam": 1.0, "theta": 1.0, "budget": 5, "epsilon": 0.05,
        },
        {
            "name": "canonical_n9_seed101",
            "origin": "canonical generator generate_instance(9, 101)",
            "instance": C.generate_instance(9, 101),
            "beta": 1.0, "lam": 1.0, "theta": 1.0, "budget": 5, "epsilon": 0.05,
        },
        {
            "name": "canonical_n12_seed7",
            "origin": "canonical generator generate_instance(12, 7)",
            "instance": C.generate_instance(12, 7),
            "beta": 1.0, "lam": 1.0, "theta": 1.0, "budget": 5, "epsilon": 0.05,
        },
        {
            "name": "asymmetric_diff_4c_3s",
            "origin": "synthetic fixture: first MNL-vs-exact selection difference found by a seeded random search (random.Random(20261224), trial 5); chosen to illustrate a difference, not evidence of a better model",
            "instance": asymmetric_diff_instance(),
            "beta": 0.5, "lam": 0.5, "theta": 2.0, "budget": 3, "epsilon": 0.05,
        },
    ]


def build_case_model(case):
    return C.build_model(
        case["instance"], case["beta"], case["lam"], case["theta"], budget=case["budget"]
    )


def brute_force_mnl(model):
    """Independent exhaustive MNL enumeration using the simplified identity.

    For every combination (no facility / one scenario per site) that fits the
    budget, computes ``sum_i w_i * U_i / (v_c(i) + U_i)`` with U_i the sum of the
    selected utilities.  Returns (n_feasible, best_objective, best_pairs,
    optimal_pairs) using the module tie tolerance.
    """
    sites = list(model.site_ids)
    options = [None] + [s["id"] for s in model.scenario_table]
    best = None
    best_sel = None
    ties = []
    n = 0
    for combo in itertools.product(options, repeat=len(sites)):
        sel = [(j, r) for j, r in zip(sites, combo) if r is not None]
        if sum(model.scenario_by_id[r]["cost"] for _, r in sel) > model.budget:
            continue
        n += 1
        val = 0.0
        for i in model.customer_ids:
            vc = model.u_c[i]
            u = sum(model.utility[(i, j, r)] for (j, r) in sel)
            if vc + u == 0.0:
                if sel:
                    raise AssertionError("degenerate non-empty selection in brute force")
                continue
            val += model.weight[i] * (u / (vc + u))
        if best is None or val > best + mnl.MNL_TIE_TOL * max(1.0, abs(best)):
            best = val
            best_sel = sel
            ties = [sel]
        elif abs(val - best) <= mnl.MNL_TIE_TOL * max(1.0, abs(best)):
            ties.append(sel)
    return n, best, best_sel, ties


def pairs_of(selection):
    """Normalise a payload (dicts or pairs) to a sorted tuple of (site, scenario)."""
    out = []
    for item in selection:
        if isinstance(item, dict):
            out.append((item["site"], item["scenario"]))
        else:
            out.append((item[0], item[1]))
    return tuple(sorted(out))


def without_time(result):
    return {k: v for k, v in result.items() if k not in ("time_ms", "tla_build_time_ms", "milp_solve_time_ms")}


# ---------------------------------------------------------------------------
# 1. Hand-computed fixture and probability normalisation
# ---------------------------------------------------------------------------

class TestMNLHandComputedFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = C.build_model(fixture_2c_1s_instance(), 1.0, 1.0, 1.0, budget=2)

    def test_model_values_match_hand_computation(self):
        m = self.model
        self.assertAlmostEqual(m.u_c[1], 20.0 / 11.0, delta=1e-12)
        self.assertAlmostEqual(m.u_c[2], 2.0 / 11.0, delta=1e-12)
        self.assertAlmostEqual(m.utility[(1, 101, 1)], 1.0 / 11.0, delta=1e-12)
        self.assertAlmostEqual(m.utility[(1, 101, 2)], 2.0 / 11.0, delta=1e-12)
        self.assertAlmostEqual(m.utility[(2, 101, 1)], 10.0 / 11.0, delta=1e-12)
        self.assertAlmostEqual(m.utility[(2, 101, 2)], 20.0 / 11.0, delta=1e-12)

    def test_hand_computed_probabilities_scenario_1(self):
        p1 = mnl.mnl_probability(self.model, 1, [(101, 1)])
        p2 = mnl.mnl_probability(self.model, 2, [(101, 1)])
        # customer 1: (1/11) / (20/11 + 1/11) = 1/21 ; customer 2: (10/11) / (2/11 + 10/11) = 5/6
        self.assertEqual(len(p1["probabilities"]), 1)
        self.assertAlmostEqual(p1["probabilities"][0]["probability"], float(Fraction(1, 21)), delta=1e-12)
        self.assertAlmostEqual(p1["competitor_probability"], float(Fraction(20, 21)), delta=1e-12)
        self.assertAlmostEqual(p2["probabilities"][0]["probability"], float(Fraction(5, 6)), delta=1e-12)
        self.assertAlmostEqual(p2["competitor_probability"], float(Fraction(1, 6)), delta=1e-12)
        # probability sum = 1 for each customer
        for row in (p1, p2):
            self.assertAlmostEqual(
                sum(x["probability"] for x in row["probabilities"]) + row["competitor_probability"],
                1.0, delta=1e-12,
            )
            self.assertAlmostEqual(row["probability_sum"], 1.0, delta=1e-12)
        # MNL objective = 2*(1/21) + 1*(5/6) = 13/14
        ev = mnl.mnl_objective(self.model, [(101, 1)])
        self.assertAlmostEqual(ev["objective"], float(Fraction(13, 14)), delta=1e-12)
        self.assertEqual(ev["degenerate_customers"], [])
        self.assertEqual(ev["budget_used"], 1)

    def test_hand_computed_probabilities_scenario_2(self):
        p1 = mnl.mnl_probability(self.model, 1, [(101, 2)])
        p2 = mnl.mnl_probability(self.model, 2, [(101, 2)])
        self.assertAlmostEqual(p1["probabilities"][0]["probability"], float(Fraction(1, 11)), delta=1e-12)
        self.assertAlmostEqual(p1["competitor_probability"], float(Fraction(10, 11)), delta=1e-12)
        self.assertAlmostEqual(p2["probabilities"][0]["probability"], float(Fraction(10, 11)), delta=1e-12)
        self.assertAlmostEqual(p2["competitor_probability"], float(Fraction(1, 11)), delta=1e-12)
        ev = mnl.mnl_objective(self.model, [(101, 2)])
        # 2*(1/11) + 1*(10/11) = 12/11
        self.assertAlmostEqual(ev["objective"], float(Fraction(12, 11)), delta=1e-12)
        self.assertEqual(ev["budget_used"], 2)

    def test_probability_normalisation_all_feasible_selections(self):
        m = self.model
        options = [None] + [s["id"] for s in m.scenario_table]
        n = 0
        for combo in itertools.product(options, repeat=len(m.site_ids)):
            sel = [(j, r) for j, r in zip(m.site_ids, combo) if r is not None]
            if sum(m.scenario_by_id[r]["cost"] for _, r in sel) > m.budget:
                continue
            n += 1
            ev = mnl.mnl_objective(m, sel)
            for row in ev["per_customer"]:
                probs = [p["probability"] for p in row["probabilities"]]
                self.assertEqual(len(probs), len(sel))
                for p in probs:
                    self.assertGreaterEqual(p, 0.0)
                    self.assertLessEqual(p, 1.0)
                total = sum(probs) + row["competitor_probability"]
                self.assertAlmostEqual(total, 1.0, delta=1e-12)
                self.assertAlmostEqual(sum(probs), row["controlled_probability"], delta=1e-15)
                self.assertAlmostEqual(
                    row["weighted_share"], row["weight"] * row["controlled_probability"], delta=1e-15
                )
            self.assertGreaterEqual(ev["objective"], 0.0)
            self.assertLessEqual(ev["objective"], float(sum(m.weight.values())) + 1e-12)
        self.assertEqual(n, 3)  # empty, (101,1), (101,2)

    def test_objective_identity_and_empty_selection(self):
        m = self.model
        for sel in ([], [(101, 1)], [(101, 2)]):
            ev = mnl.mnl_objective(m, sel)
            expected = 0.0
            for i in m.customer_ids:
                vc = m.u_c[i]
                u = sum(m.utility[(i, j, r)] for (j, r) in sel)
                expected += m.weight[i] * (u / (vc + u))
            self.assertAlmostEqual(ev["objective"], expected, delta=1e-12)
        empty = mnl.mnl_objective(m, [])
        self.assertEqual(empty["objective"], 0.0)
        self.assertEqual(empty["selected"], [])
        for row in empty["per_customer"]:
            self.assertEqual(row["controlled_probability"], 0.0)
            self.assertAlmostEqual(row["competitor_probability"], 1.0, delta=1e-15)

    def test_monotonicity_adding_a_facility(self):
        # Adding a positive-value facility cannot lower any customer's controlled probability.
        case = next(c for c in shared_cases() if c["name"] == "canonical_n9_seed100")
        m = build_case_model(case)
        small = [(8, 4)]
        big = [(8, 4), (4, 2)]
        ev_small = mnl.mnl_objective(m, small)
        ev_big = mnl.mnl_objective(m, big)
        for r_s, r_b in zip(ev_small["per_customer"], ev_big["per_customer"]):
            self.assertGreaterEqual(r_b["controlled_probability"], r_s["controlled_probability"] - 1e-15)
        self.assertGreaterEqual(ev_big["objective"], ev_small["objective"])


# ---------------------------------------------------------------------------
# 2. Selection validation and order invariance
# ---------------------------------------------------------------------------

class TestMNLSelectionValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = C.build_model(fixture_2c_1s_instance(), 1.0, 1.0, 1.0, budget=2)
        cls.tight = C.build_model(fixture_2c_1s_instance(), 1.0, 1.0, 1.0, budget=1)

    def test_valid_selections_and_normalisation(self):
        m = self.model
        self.assertEqual(mnl.validate_selection(m, []), [])
        self.assertEqual(mnl.validate_selection(m, None), [])
        self.assertEqual(mnl.validate_selection(m, [(101, 1)]), [(101, 1)])
        self.assertEqual(mnl.validate_selection(m, [{"site": 101, "scenario": 2}]), [(101, 2)])
        self.assertEqual(mnl.selection_cost(m, [(101, 2)]), 2)

    def test_unknown_site_rejected(self):
        with self.assertRaises(mnl.MNLSelectionError):
            mnl.validate_selection(self.model, [(999, 1)])

    def test_unknown_scenario_rejected(self):
        with self.assertRaises(mnl.MNLSelectionError):
            mnl.validate_selection(self.model, [(101, 99)])

    def test_duplicate_site_rejected(self):
        with self.assertRaises(mnl.MNLSelectionError):
            mnl.validate_selection(self.model, [(101, 1), (101, 2)])

    def test_budget_exceeded_rejected(self):
        with self.assertRaises(mnl.MNLSelectionError):
            mnl.validate_selection(self.tight, [(101, 2)])
        with self.assertRaises(mnl.MNLSelectionError):
            mnl.mnl_objective(self.tight, [(101, 2)])

    def test_bad_selection_shapes_rejected(self):
        for bad in ({"site": 101, "scenario": 1}, "abc", [(101, 1, 2)], [object()], [{"site": 101}]):
            with self.subTest(bad=bad):
                with self.assertRaises(mnl.MNLSelectionError):
                    mnl.validate_selection(self.model, bad)

    def test_selection_order_invariance_and_site_ordering(self):
        case = next(c for c in shared_cases() if c["name"] == "canonical_n9_seed100")
        m = build_case_model(case)
        a, b = (8, 4), (4, 2)
        ev_ab = mnl.mnl_objective(m, [a, b])
        ev_ba = mnl.mnl_objective(m, [b, a])
        self.assertAlmostEqual(ev_ab["objective"], ev_ba["objective"], delta=1e-15)
        self.assertEqual(ev_ab["selected"], ev_ba["selected"])
        self.assertEqual(
            [pairs_of([s])[0] for s in ev_ab["selected"]],
            sorted([a, b], key=lambda p: m.site_ids.index(p[0])),
        )
        self.assertAlmostEqual(
            mnl.mnl_objective(m, ev_ba["selected"])["objective"], ev_ab["objective"], delta=1e-15
        )


# ---------------------------------------------------------------------------
# 3. Zero denominators / degenerate customers / bad values
# ---------------------------------------------------------------------------

class TestMNLDegenerateHandling(unittest.TestCase):
    def test_no_competitor_empty_selection(self):
        m = C.build_model(no_competitor_instance(), 1.0, 1.0, 1.0, budget=2)
        self.assertEqual(m.u_c[1], 0.0)
        self.assertEqual(m.u_c[2], 0.0)
        with self.assertRaises(mnl.MNLUndefinedError) as ctx:
            mnl.mnl_probability(m, 1, [])
        self.assertIn("denominator", str(ctx.exception))
        # MNL(empty) = 0 by the empty sum; rows are flagged degenerate explicitly.
        ev = mnl.mnl_objective(m, [])
        self.assertEqual(ev["objective"], 0.0)
        self.assertEqual(ev["degenerate_customers"], [1, 2])
        for row in ev["per_customer"]:
            self.assertTrue(row["degenerate"])
            self.assertIsNone(row["controlled_probability"])
            self.assertIsNone(row["competitor_probability"])
            self.assertEqual(row["probabilities"], [])

    def test_no_competitor_nonempty_selection_is_well_defined(self):
        m = C.build_model(no_competitor_instance(), 1.0, 1.0, 1.0, budget=2)
        p1 = mnl.mnl_probability(m, 1, [(101, 1)])
        p2 = mnl.mnl_probability(m, 2, [(101, 1)])
        self.assertAlmostEqual(p1["controlled_probability"], 1.0, delta=1e-15)
        self.assertAlmostEqual(p2["controlled_probability"], 1.0, delta=1e-15)
        self.assertEqual(p1["competitor_probability"], 0.0)
        ev = mnl.mnl_objective(m, [(101, 1)])
        self.assertAlmostEqual(ev["objective"], 3.0, delta=1e-12)  # all weight captured
        self.assertEqual(ev["degenerate_customers"], [])

    def test_forced_zero_values_nonempty_selection_raises_and_solver_is_honest(self):
        m = copy.deepcopy(C.build_model(fixture_2c_1s_instance(), 1.0, 1.0, 1.0, budget=2))
        m.u_c[1] = 0.0
        for r in (1, 2):
            m.utility[(1, 101, r)] = 0.0
        with self.assertRaises(mnl.MNLUndefinedError):
            mnl.mnl_probability(m, 1, [(101, 1)])
        with self.assertRaises(mnl.MNLUndefinedError):
            mnl.mnl_objective(m, [(101, 1)])
        # Empty selection stays a well-defined 0 with the degenerate customer flagged.
        ev_empty = mnl.mnl_objective(m, [])
        self.assertEqual(ev_empty["objective"], 0.0)
        self.assertEqual(ev_empty["degenerate_customers"], [1])
        res = mnl.solve_mnl_exact_small(m)
        self.assertEqual(res["status"], "undefined_configurations")
        self.assertFalse(res["certified"])
        self.assertEqual(res["estimated_configurations"], 3)
        self.assertEqual(res["configurations_enumerated"], 3)
        self.assertEqual(res["undefined_configurations"], 2)  # both non-empty selections
        self.assertEqual(res["selected"], [])
        self.assertEqual(res["mnl_objective"], 0.0)
        self.assertEqual(res["optimal_selection_count"], 0)
        self.assertEqual(res["optimal_selections"], [])
        self.assertIn("not certified", res["message"])

    def test_negative_and_non_finite_values_rejected(self):
        for bad_value in (-1.0, float("nan"), float("inf")):
            m = copy.deepcopy(C.build_model(fixture_2c_1s_instance(), 1.0, 1.0, 1.0, budget=2))
            m.utility[(1, 101, 1)] = bad_value
            with self.subTest(bad_value=bad_value):
                with self.assertRaises(mnl.MNLError):
                    mnl.mnl_probability(m, 1, [(101, 1)])
                with self.assertRaises(mnl.MNLError):
                    mnl.mnl_objective(m, [(101, 1)])

    def test_unknown_customer_rejected(self):
        m = C.build_model(fixture_2c_1s_instance(), 1.0, 1.0, 1.0, budget=2)
        with self.assertRaises(mnl.MNLError):
            mnl.mnl_probability(m, 999, [])

    def test_assumptions_are_explicit(self):
        text = " ".join(mnl.MNL_ASSUMPTIONS)
        self.assertIn("exp(utility)", text)
        self.assertIn("passive", text)
        self.assertIn("single firm", text)
        self.assertIn("DIFFERENT choice model", text)
        self.assertIn("not comparable", text)
        self.assertIn("no 'better model'", text)


# ---------------------------------------------------------------------------
# 4. Exact enumeration: shared cases, limits, status honesty, ties, determinism
# ---------------------------------------------------------------------------

class TestMNLExactEnumeration(unittest.TestCase):
    def test_shared_cases_cover_at_least_three(self):
        cases = shared_cases()
        self.assertGreaterEqual(len(cases), 3)
        names = [c["name"] for c in cases]
        self.assertEqual(len(names), len(set(names)))
        self.assertIn("canonical_n9_seed100", names)
        self.assertIn("fixture_2c_1s", names)

    def test_exact_matches_independent_bruteforce_on_shared_cases(self):
        for case in shared_cases():
            with self.subTest(case=case["name"]):
                m = build_case_model(case)
                res = mnl.solve_mnl_exact_small(m)
                n, best, best_sel, ties = brute_force_mnl(m)
                self.assertEqual(res["status"], "optimal")
                self.assertTrue(res["certified"])
                self.assertEqual(res["estimated_configurations"], n)
                self.assertEqual(res["configurations_enumerated"], n)
                self.assertEqual(res["undefined_configurations"], 0)
                self.assertAlmostEqual(
                    res["mnl_objective"], best, delta=mnl.MNL_TIE_TOL * max(1.0, abs(best))
                )
                # enumerator count agrees with the shared DP helper
                self.assertEqual(mnl.count_mnl_configurations(m), n)
                # reported selection is feasible, within budget, and attains the optimum
                pairs = mnl.validate_selection(m, res["selected"])
                self.assertLessEqual(
                    sum(m.scenario_by_id[r]["cost"] for _, r in pairs), m.budget
                )
                self.assertEqual(len({j for j, _ in pairs}), len(pairs))  # one scenario per site
                self.assertEqual(mnl.mnl_objective(m, pairs)["objective"], res["mnl_objective"])
                # tie bookkeeping: same number of optimal selections as brute force
                self.assertEqual(res["optimal_selection_count"], len(ties))
                self.assertEqual(
                    len(res["optimal_selections"]),
                    min(len(ties), mnl.MAX_REPORTED_OPTIMAL_SELECTIONS),
                )
                # every reported optimal selection attains the optimal objective
                for t in res["optimal_selections"]:
                    self.assertAlmostEqual(
                        mnl.mnl_objective(m, t)["objective"], best,
                        delta=mnl.MNL_TIE_TOL * max(1.0, abs(best)),
                    )
                # solver echoes the assumptions in every result
                self.assertEqual(res["assumptions"], mnl.MNL_ASSUMPTIONS)
                self.assertLessEqual(res["evaluation"]["budget_used"], m.budget)

    def test_known_difference_case(self):
        """The asymmetric fixture: MNL optimum differs from the exact (omega) optimum."""
        case = next(c for c in shared_cases() if c["name"] == "asymmetric_diff_4c_3s")
        m = build_case_model(case)
        mnl_res = mnl.solve_mnl_exact_small(m)
        ex = C.solve_exact_exhaustive(m, max_configurations=1000, time_limit=10.0)
        self.assertEqual(mnl_res["status"], "optimal")
        self.assertEqual(ex["status"], "optimal")
        mnl_sel = pairs_of(mnl_res["selected"])
        ex_sel = pairs_of(ex["selected"])
        self.assertNotEqual(mnl_sel, ex_sel)  # honest difference, recorded (not "better")
        # each selection is feasible; each objective is evaluated by its own model
        self.assertLessEqual(mnl.selection_cost(m, mnl_res["selected"]), m.budget)
        self.assertLessEqual(mnl.selection_cost(m, ex["selected"]), m.budget)
        self.assertLessEqual(
            mnl.mnl_objective(m, ex["selected"])["objective"], mnl_res["mnl_objective"] + 1e-12
        )
        self.assertLessEqual(
            C.evaluate_selection(m, mnl_sel)["true_objective"], ex["exact_objective"] + 1e-12
        )

    def test_cap_skip_is_honest(self):
        m = C.build_model(fixture_2c_1s_instance(), 1.0, 1.0, 1.0, budget=2)
        self.assertEqual(mnl.count_mnl_configurations(m), 3)
        res = mnl.solve_mnl_exact_small(m, max_configurations=2)
        self.assertEqual(res["status"], "skipped")
        self.assertFalse(res["certified"])
        self.assertEqual(res["estimated_configurations"], 3)
        self.assertEqual(res["configurations_enumerated"], 0)
        self.assertEqual(res["selected"], [])
        self.assertIsNone(res["mnl_objective"])
        self.assertIsNone(res["evaluation"])
        self.assertIn("not certified", res["message"])
        # at the cap the enumeration runs and is complete
        res = mnl.solve_mnl_exact_small(m, max_configurations=3)
        self.assertEqual(res["status"], "optimal")
        self.assertTrue(res["certified"])
        self.assertEqual(res["configurations_enumerated"], 3)

    def test_time_limit_zero_is_honest(self):
        m = C.build_model(fixture_2c_1s_instance(), 1.0, 1.0, 1.0, budget=2)
        res = mnl.solve_mnl_exact_small(m, time_limit=0.0)
        self.assertEqual(res["status"], "limit")
        self.assertFalse(res["certified"])
        self.assertEqual(res["configurations_enumerated"], 0)
        self.assertEqual(res["selected"], [])
        self.assertIsNone(res["mnl_objective"])
        self.assertIn("not certified", res["message"])

    def test_invalid_limits_rejected(self):
        m = C.build_model(fixture_2c_1s_instance(), 1.0, 1.0, 1.0, budget=2)
        for kw in ({"max_configurations": -1}, {"max_configurations": 1.5},
                   {"max_configurations": True}, {"time_limit": -1.0},
                   {"time_limit": float("nan")}, {"time_limit": "x"}):
            with self.subTest(kw=kw):
                with self.assertRaises(mnl.MNLError):
                    mnl.solve_mnl_exact_small(m, **kw)

    def test_ties_with_two_identical_sites(self):
        m = C.build_model(symmetric_two_sites_instance(), 1.0, 1.0, 1.0, budget=1)
        self.assertEqual(mnl.count_mnl_configurations(m), 3)
        res = mnl.solve_mnl_exact_small(m)
        self.assertEqual(res["status"], "optimal")
        self.assertTrue(res["certified"])
        self.assertEqual(res["configurations_enumerated"], 3)
        self.assertEqual(res["optimal_selection_count"], 2)
        self.assertEqual(len(res["optimal_selections"]), 2)
        got = {pairs_of(t) for t in res["optimal_selections"]}
        self.assertEqual(got, {((101, 1),), ((102, 1),)})
        n, best, _best_sel, ties = brute_force_mnl(m)
        self.assertEqual(n, 3)
        self.assertEqual(len(ties), 2)
        self.assertAlmostEqual(res["mnl_objective"], best, delta=1e-12)

    def test_deterministic_repeat(self):
        for case in shared_cases():
            with self.subTest(case=case["name"]):
                m = build_case_model(case)
                r1 = mnl.solve_mnl_exact_small(m)
                r2 = mnl.solve_mnl_exact_small(m)
                self.assertEqual(without_time(r1), without_time(r2))
                ev1 = mnl.mnl_objective(m, r1["selected"])
                ev2 = mnl.mnl_objective(m, r1["selected"])
                self.assertEqual(ev1, ev2)
                self.assertAlmostEqual(r1["mnl_objective"], ev1["objective"], delta=1e-15)

    def test_result_schema_and_status_taxonomy(self):
        m = C.build_model(fixture_2c_1s_instance(), 1.0, 1.0, 1.0, budget=2)
        res = mnl.solve_mnl_exact_small(m)
        required = {
            "model", "objective_kind", "status", "certified", "message",
            "estimated_configurations", "configurations_enumerated",
            "undefined_configurations", "max_configurations", "time_limit",
            "budget", "selected", "mnl_objective", "evaluation",
            "optimal_selection_count", "optimal_selections", "time_ms", "assumptions",
        }
        self.assertTrue(required.issubset(set(res)))
        self.assertEqual(res["model"], "mnl_small")
        self.assertEqual(res["objective_kind"], "mnl_expected_weighted_share")
        self.assertEqual(res["status"], "optimal")
        self.assertEqual(res["selected"], [
            {"site": 101, "scenario": 2, "cost": 2, "attractiveness": 2.0}
        ])


# ---------------------------------------------------------------------------
# 5. TLA / exact metrics are not modified by the MNL arm
# ---------------------------------------------------------------------------

class TestMNLDoesNotMutateTLAExactMetrics(unittest.TestCase):
    def test_mnl_does_not_change_model_or_tla_exact_results(self):
        for case in shared_cases():
            with self.subTest(case=case["name"]):
                m = build_case_model(case)
                u_c_before = copy.deepcopy(m.u_c)
                util_before = copy.deepcopy(m.utility)
                weight_before = copy.deepcopy(m.weight)
                pre_sel = [(m.site_ids[0], m.scenario_table[0]["id"])]
                ev_before = C.evaluate_selection(m, pre_sel)

                ex_before = C.solve_exact_exhaustive(m, max_configurations=1000, time_limit=10.0)
                tla_before = None
                if MILP_OK:
                    seg = C.tla_segments(m, case["epsilon"])
                    tla_before = C.solve_tla_milp(m, seg, case["epsilon"], time_limit=10.0)

                mnl_res = mnl.solve_mnl_exact_small(m)
                for i in m.customer_ids:
                    _ = mnl.mnl_probability(m, i, mnl_res["selected"])

                ev_after = C.evaluate_selection(m, pre_sel)
                ex_after = C.solve_exact_exhaustive(m, max_configurations=1000, time_limit=10.0)
                self.assertEqual(m.u_c, u_c_before)
                self.assertEqual(m.utility, util_before)
                self.assertEqual(m.weight, weight_before)
                self.assertEqual(ev_before, ev_after)
                self.assertEqual(ex_before["status"], "optimal")
                self.assertEqual(ex_before["status"], ex_after["status"])
                self.assertEqual(ex_before["selected"], ex_after["selected"])
                self.assertAlmostEqual(
                    ex_before["exact_objective"], ex_after["exact_objective"], delta=1e-15
                )
                if MILP_OK:
                    seg_after = C.tla_segments(m, case["epsilon"])
                    tla_after = C.solve_tla_milp(m, seg_after, case["epsilon"], time_limit=10.0)
                    self.assertEqual(tla_before["status"], tla_after["status"])
                    self.assertAlmostEqual(
                        tla_before["milp_objective"], tla_after["milp_objective"], delta=1e-12
                    )
                    self.assertAlmostEqual(
                        tla_before["evaluation"]["true_objective"],
                        tla_after["evaluation"]["true_objective"], delta=1e-15,
                    )


if __name__ == "__main__":
    unittest.main()
