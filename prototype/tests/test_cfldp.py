"""Test suite for the Gurobi-free CFLDP prototype core and data artifacts.

Run from the repository root:
    python -m unittest discover -s prototype/tests -v

The tests are grouped into:
* generator parity / structural invariants (golden values from main.py's RNG order),
* model formula invariants (property-style randomized checks),
* TLA segmentation invariants and documented implementation defects,
* open-source TLA MILP + certified exact enumeration checks,
* admissible upper-bound / exact-DFS pruning checks (bound admissibility,
  identical optima to the pre-bound exhaustive results, cap gate unchanged),
* standalone benchmark tool smoke test (``prototype/tools/benchmark.py``),
* CSV / Excel / data-bundle provenance checks,
* API and browser smoke tests live in separate modules in this directory.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "prototype"))

from core import cfldp as C  # noqa: E402

MILP_OK = C.tla_milp_available()


# ---------------------------------------------------------------------------
# Instance generator
# ---------------------------------------------------------------------------
class TestInstanceGenerator(unittest.TestCase):
    def test_golden_n80_seed100_matches_research_rng_order(self):
        inst = C.generate_instance(80, 100)
        self.assertEqual(inst["schema"], C.SCHEMA_INSTANCE)
        self.assertEqual(inst["params"]["potential_location"], 26)
        self.assertEqual(inst["params"]["existing_competitive_facilities"], 8)
        self.assertEqual(inst["params"]["available_locations"], 18)
        # Golden values obtained by executing main.py's RNG sequence (stdlib only).
        self.assertEqual(inst["potential_site_ids"][:6], [19, 59, 79, 23, 51, 45])
        self.assertEqual([c["id"] for c in inst["competitor_facilities"]], [11, 50, 34, 56, 78, 7, 72, 15])
        self.assertEqual([s["id"] for s in inst["controlled_sites"]][:10],
                         [19, 59, 79, 23, 51, 45, 65, 69, 16, 27])
        c1 = inst["customers"][0]
        self.assertEqual((c1["id"], c1["x"], c1["y"], c1["weight"]), (1, 49, 21, 3))
        c2 = inst["customers"][1]
        self.assertEqual((c2["x"], c2["y"], c2["weight"]), (84, 82, 1))
        c5 = inst["customers"][4]
        self.assertEqual((c5["x"], c5["y"], c5["weight"]), (51, 19, 3))
        self.assertEqual({c["id"]: c["attractiveness"] for c in inst["competitor_facilities"]},
                         {11: 3, 50: 3, 34: 4, 56: 5, 78: 5, 7: 4, 72: 5, 15: 5})
        self.assertEqual([s["levels"] for s in inst["scenarios"]], [[0, 0], [0, 1], [1, 0], [1, 1]])
        self.assertEqual(inst["customers"][10]["role"], "competitor")
        self.assertEqual(inst["customers"][18]["role"], "controlled_candidate")
        self.assertEqual(inst["customers"][0]["role"], "customer_only")

    def test_deterministic_reproduction(self):
        for n, seed in [(9, 0), (30, 101), (80, 100), (120, 104)]:
            a = C.generate_instance(n, seed)
            b = C.generate_instance(n, seed)
            self.assertEqual(a, b)
        self.assertNotEqual(C.generate_instance(80, 100), C.generate_instance(80, 101))

    def test_structure_invariants_randomized(self):
        rng = random.Random(20261221)
        ns = [9, 10, 11, 12, 17, 18, 27, 30, 50, 80, 100, 120] + [rng.randint(9, 200) for _ in range(6)]
        for n in ns:
            seed = rng.randint(0, 2_000_000_000)
            inst = C.generate_instance(n, seed)
            p = inst["params"]
            self.assertEqual(p["potential_location"], n // 3)
            self.assertEqual(p["existing_competitive_facilities"], (n // 3) // 3)
            self.assertEqual(p["available_locations"], n // 3 - (n // 3) // 3)
            self.assertEqual(len(inst["customers"]), n)
            self.assertEqual(len(inst["potential_site_ids"]), p["potential_location"])
            self.assertEqual(len(inst["competitor_facilities"]), p["existing_competitive_facilities"])
            self.assertEqual(len(inst["controlled_sites"]), p["available_locations"])
            ids = [c["id"] for c in inst["customers"]]
            self.assertEqual(ids, list(range(1, n + 1)))
            # Duplicate coordinates prohibited; all inside [1, map_size - 1].
            coords = [(c["x"], c["y"]) for c in inst["customers"]]
            self.assertEqual(len(set(coords)), n)
            self.assertTrue(all(1 <= x <= 99 and 1 <= y <= 99 for x, y in coords))
            # Roles and membership
            comp_ids = {c["id"] for c in inst["competitor_facilities"]}
            cand_ids = {s["id"] for s in inst["controlled_sites"]}
            pot_ids = set(inst["potential_site_ids"])
            self.assertTrue(comp_ids <= pot_ids)
            self.assertTrue(cand_ids <= pot_ids)
            self.assertFalse(comp_ids & cand_ids)
            self.assertEqual(comp_ids | cand_ids, pot_ids)
            for c in inst["customers"]:
                expected_role = "competitor" if c["id"] in comp_ids else ("controlled_candidate" if c["id"] in cand_ids else "customer_only")
                self.assertEqual(c["role"], expected_role)
                self.assertIn(c["weight"], range(1, 6))
            for comp in inst["competitor_facilities"]:
                self.assertIn(comp["attractiveness"], range(3, 6))
            # distance rule
            self.assertEqual(inst["distance_rule"]["same_node"], 0.1)

    def test_boundaries_and_invalid_inputs(self):
        # N = 9: the smallest N with at least one competitor (|P|=3, |C|=1, |S|=2).
        inst9 = C.generate_instance(9, 100)
        self.assertEqual(len(inst9["competitor_facilities"]), 1)
        self.assertEqual(len(inst9["controlled_sites"]), 2)
        for bad_n in [8, 3, 0, -5]:
            with self.assertRaises(C.CFLDModelError):
                C.generate_instance(bad_n, 100)
        with self.assertRaises(C.CFLDModelError):
            C.generate_instance(20.0, 100)  # type: ignore[arg-type]
        with self.assertRaises(C.CFLDModelError):
            C.generate_instance(20, "100")  # type: ignore[arg-type]
        # N < 9 has u_c = 0 and makes omega' undefined at u = 0 (main.py lines 116-117).
        with self.assertRaises(C.CFLDModelError):
            C.get_omega(0.0, 0.0, 1.0)
        with self.assertRaises(C.CFLDModelError):
            C.get_omega_derivative(0.0, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Model formulas / properties
# ---------------------------------------------------------------------------
class TestModelFormulas(unittest.TestCase):
    def test_scenario_cost_and_attractiveness_formulas(self):
        defs = [{"id": 1, "levels": [0, 0]}, {"id": 2, "levels": [0, 1]},
                {"id": 3, "levels": [1, 0]}, {"id": 4, "levels": [1, 1]}]
        for theta in [0.1, 0.5, 1.0, 2.5, 5.0]:
            tab = C.scenario_tables(defs, theta)
            self.assertEqual([s["cost"] for s in tab], [1, 2, 2, 3])
            for s, expected in zip(tab, [1.0, 2.0 ** theta, 2.0 ** theta, 4.0 ** theta]):
                self.assertAlmostEqual(s["attractiveness"], expected, delta=1e-12 * max(1.0, expected))
            self.assertTrue(all(s["attractiveness"] >= 1.0 for s in tab))

    def test_omega_bounds_monotonicity_and_derivative(self):
        rng = random.Random(77)
        for _ in range(200):
            uc = 10 ** rng.uniform(-2, 1.2)
            lam = rng.uniform(0.01, 8.0)
            u_low = rng.uniform(0, 10)
            u_high = u_low + rng.uniform(0.01, 10)
            o_low = C.get_omega(u_low, uc, lam)
            o_high = C.get_omega(u_high, uc, lam)
            self.assertGreaterEqual(o_low, 0.0)
            self.assertLess(o_low, 1.0)
            self.assertLessEqual(o_low, o_high + 1e-15)  # monotone non-decreasing in u
            self.assertLess(o_high, 1.0)
            # derivative check: at u = 0 a one-sided difference has O(h) truncation error
            # (~h * |omega''| / 2, so 5e-4 relative is a justified tolerance for h = 1e-5);
            # interior central differences have O(h^2) error, checked to 2e-5 relative.
            for u in [0.0, rng.uniform(0.01, 8.0)]:
                ana = C.get_omega_derivative(u, uc, lam)
                if u == 0.0:
                    h = 1e-5
                    num = (C.get_omega(h, uc, lam) - C.get_omega(0.0, uc, lam)) / h
                    self.assertAlmostEqual(num, ana, delta=5e-4 * max(1.0, abs(ana)))
                else:
                    h = 1e-5 * max(1.0, u)
                    num = (C.get_omega(u + h, uc, lam) - C.get_omega(u - h, uc, lam)) / (2.0 * h)
                    self.assertAlmostEqual(num, ana, delta=2e-5 * max(1.0, abs(ana)))
            self.assertEqual(C.get_omega(0.0, uc, lam), 0.0)
            # g(0)=0, g'(0)=lambda, g' identity
            self.assertEqual(C.get_g(0.0, lam), 0.0)
            self.assertAlmostEqual(C.get_g_derivative(0.0, lam), 0.0, delta=0.0)
            U = rng.uniform(0.01, 10)
            self.assertAlmostEqual(C.get_g_derivative(U, lam), lam * math.exp(-lam * U), delta=1e-15)

    def test_exact_model_algebraic_identity(self):
        # Exact model objective w*(1-u4)*u3 with u2=1/u1, u3=1-u_c*u2, u4=(e^-lambda)^u1
        # equals w*omega(u_s, i). Check on randomized values.
        rng = random.Random(99)
        for _ in range(100):
            lam = rng.uniform(1e-4, 10)
            uc = rng.uniform(0.05, 8)
            us = rng.uniform(0.0, 8.0)
            U = uc + us
            u2 = 1.0 / U
            u3 = 1.0 - uc * u2
            u4 = math.exp(-lam) ** U
            expr = (1.0 - u4) * u3
            om = C.get_omega(us, uc, lam)
            self.assertAlmostEqual(expr, om, delta=1e-12 * max(1.0, abs(om)))

    def test_model_utilities_and_upper_limit(self):
        inst = C.generate_instance(80, 100)
        m = C.build_model(inst, 1.0, 1.0, 1.0, budget=5)
        self.assertAlmostEqual(m.u_c[1], 1.9546287090407803, delta=1e-12)
        self.assertAlmostEqual(m.phi[1], 1.909766357689953, delta=1e-12)
        # self-distance is 0.1 -> utility = attractiveness * 1.1^(-beta)
        for j in m.site_ids[:5]:
            self.assertAlmostEqual(m.utility[(j, j, 1)], 1.1 ** (-1.0), delta=1e-12)
            self.assertAlmostEqual(m.utility[(j, j, 4)], 4.0 * 1.1 ** (-1.0), delta=1e-12)
        self.assertTrue(all(m.u_c[i] > 0 for i in m.customer_ids))
        self.assertTrue(all(m.phi[i] > 0 for i in m.customer_ids))
        # phi is a valid upper bound on any feasible controlled utility
        for _ in range(10):
            sel = [(j, 4) for j in m.site_ids]
            ev = C.evaluate_selection(m, sel)
            for p in ev["per_customer"]:
                self.assertLessEqual(p["utility"], m.phi[p["customer"]] + 1e-9)

    def test_evaluate_selection_empty_and_legacy_discrepancy(self):
        inst = C.generate_instance(80, 100)
        m = C.build_model(inst, 1.0, 1.0, 1.0, budget=5)
        empty = C.evaluate_selection(m, [])
        self.assertEqual(empty["true_objective"], 0.0)
        self.assertEqual(empty["legacy_additive_metric"], 0.0)
        self.assertEqual(empty["facility_count"], 0)
        self.assertEqual(empty["budget_used"], 0)
        # With several facilities the legacy sum-of-omega differs from omega of sum.
        sel = [(79, 1), (65, 1), (54, 4)]
        ev = C.evaluate_selection(m, sel)
        self.assertEqual(ev["budget_used"], 5)
        self.assertEqual(ev["facility_count"], 3)
        self.assertAlmostEqual(ev["true_objective"], 29.024730973595172, delta=1e-9)
        self.assertAlmostEqual(ev["legacy_additive_metric"], 30.3358, delta=1e-3)
        self.assertGreater(ev["legacy_additive_metric"], ev["true_objective"])
        # per-customer tuple consistency
        recomputed = sum(m.weight[p["customer"]] * m.omega(p["utility"], p["customer"]) for p in ev["per_customer"])
        self.assertAlmostEqual(recomputed, ev["true_objective"], delta=1e-12)

    def test_parameter_validation(self):
        C.validate_parameters(1.0, 1.0, 1.0, 5, 0.05)
        bad = [(0.0, 1, 1, 5, 0.05), (5.1, 1, 1, 5, 0.05), (1, 0, 1, 5, 0.05),
               (1, 11, 1, 5, 0.05), (1, 1, 0, 5, 0.05), (1, 1, 1, 0, 0.05),
               (1, 1, 1, 5, 0.0), (1, 1, 1, 5, 0.6), (float("nan"), 1, 1, 5, 0.05),
               (1, 1, 1, 5.5, 0.05)]
        for args in bad:
            with self.assertRaises(C.CFLDModelError):
                C.validate_parameters(*args)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# TLA segmentation properties and documented defects
# ---------------------------------------------------------------------------
class TestTLASegmentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inst80 = C.generate_instance(80, 100)
        cls.m80 = C.build_model(cls.inst80, 1.0, 1.0, 1.0, budget=5)
        cls.seg5 = C.tla_segments(cls.m80, 0.05)
        cls.seg1 = C.tla_segments(cls.m80, 0.01)

    def _check_invariants(self, model, seg, eps):
        self.assertEqual(set(seg["l_dict"].keys()), set(model.customer_ids))
        for i in model.customer_ids:
            L = seg["l_dict"][i]
            self.assertGreaterEqual(L, 1)
            phi = model.phi[i]
            self.assertAlmostEqual(seg["c_dict"][(i, 1)], 0.0, delta=1e-15)
            self.assertAlmostEqual(seg["c_dict"][(i, L + 1)], phi, delta=1e-6 * max(1.0, phi))
            total_width = 0.0
            prev_b = None
            for l in range(1, L + 1):
                a = seg["a_dict"][(i, l)]
                b = seg["b_dict"][(i, l)]
                self.assertGreaterEqual(a, 0.0)
                self.assertGreaterEqual(b, 0.0)
                self.assertTrue(math.isfinite(a) and math.isfinite(b))
                total_width += a
                if prev_b is not None:
                    # Observed non-increasing slopes on tested instances
                    self.assertLessEqual(b, prev_b + 1e-9)
                prev_b = b
            self.assertAlmostEqual(total_width, phi, delta=1e-6 * max(1.0, phi))
            # The MILP piecewise-linear function is an upper approximation of omega.
            for k in range(41):
                u = phi * k / 40
                pv = C.pwl_value(seg, i, u)
                ov = model.omega(u, i)
                self.assertGreaterEqual(pv, ov - 1e-8 * max(1.0, ov))
                # Accumulation bound: each additional segment adds at most eps*omega(c_l),
                # so PWL_i(u) <= (1 + L*eps)*omega_i(u); we use the looser 2L*eps sanity cap.
                self.assertLessEqual(pv, (1.0 + 2.0 * eps * L) * max(ov, 1e-12) + 1e-9)

    def test_segment_invariants_n80(self):
        self._check_invariants(self.m80, self.seg5, 0.05)
        self._check_invariants(self.m80, self.seg1, 0.01)

    def test_segment_count_golden_range_n80(self):
        # Deterministic on CPython: 579 (eps=0.05) and 1254 (eps=0.01).
        self.assertAlmostEqual(self.seg5["total_segments"], 579, delta=20)
        self.assertAlmostEqual(self.seg1["total_segments"], 1254, delta=40)
        self.assertGreater(self.seg1["total_segments"], self.seg5["total_segments"])

    def test_segment_invariants_randomized(self):
        rng = random.Random(4242)
        for _ in range(4):
            n = rng.choice([9, 15, 24, 30, 40])
            seed = rng.randint(0, 100000)
            beta = rng.uniform(0.3, 2.5)
            lam = rng.uniform(0.3, 3.0)
            theta = rng.uniform(0.3, 2.0)
            eps = rng.choice([0.05, 0.02, 0.1])
            inst = C.generate_instance(n, seed)
            m = C.build_model(inst, beta, lam, theta, budget=5)
            seg = C.tla_segments(m, eps)
            self._check_invariants(m, seg, eps)

    def test_documented_bisection_degeneracy(self):
        # (1) first bisection call starts at a zero residual -> ~1e-8-wide first segment for every customer.
        # (2) Step 3b collapses to c_t = c_l on concave omega; slopes = omega'(c_l) for l >= 2.
        for i in self.m80.customer_ids:
            a1 = self.seg5["a_dict"][(i, 1)]
            self.assertLess(a1, 1e-7)
            L = self.seg5["l_dict"][i]
            for l in range(2, L + 1):
                c_l = self.seg5["c_dict"][(i, l)]
                b_l = self.seg5["b_dict"][(i, l)]
                omd = self.m80.omega_derivative(c_l, i)
                self.assertAlmostEqual(b_l, omd, delta=2e-4 * max(1.0, abs(omd)))

    def test_documented_slack_accumulation_above_nominal_epsilon(self):
        # The coded cumulative PWL exceeds (1+eps)*omega(phi) for all customers at N=80 seed=100.
        for eps, seg in [(0.05, self.seg5), (0.01, self.seg1)]:
            ratios = []
            for i in self.m80.customer_ids:
                phi = self.m80.phi[i]
                pv = C.pwl_value(seg, i, phi)
                ov = self.m80.omega(phi, i)
                ratios.append(pv / ov)
                self.assertGreaterEqual(pv, ov - 1e-9)
            self.assertGreater(min(ratios), 1.02)
            if abs(eps - 0.05) < 1e-12:
                self.assertGreater(max(ratios), 1.2)   # observed 1.2326 for customer 65
                self.assertGreater(min(ratios), 1.07)
            else:
                self.assertGreater(max(ratios), 1.09)  # observed 1.0995

    def test_beta100_top_level_call_is_degenerate(self):
        # With beta=100, utilities underflow so 1-exp(-U) rounds to 0 for far
        # customers and the unguarded while-condition 0 >= 0 never terminates;
        # our guarded port must fail fast.
        inst = C.generate_instance(50, 100)
        m = C.build_model(inst, 100.0, 1.0, 1.0, budget=5)
        self.assertLess(min(m.phi.values()), 1e-100)
        with self.assertRaises(C.CFLDModelError):
            C.tla_segments(m, 0.05)


# ---------------------------------------------------------------------------
# Solvers: TLA MILP (HiGHS) + certified exact enumeration
# ---------------------------------------------------------------------------
@unittest.skipUnless(MILP_OK, "SciPy MILP (HiGHS) not installed")
class TestSolvers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inst80 = C.generate_instance(80, 100)
        cls.m80 = C.build_model(cls.inst80, 1.0, 1.0, 1.0, budget=5)
        cls.seg80 = C.tla_segments(cls.m80, 0.05)
        cls.tla80 = C.solve_tla_milp(cls.m80, cls.seg80, 0.05, time_limit=20.0)
        cls.exact80 = C.solve_exact_exhaustive(cls.m80, max_configurations=250000, time_limit=20.0)

    def _assert_feasible_selection(self, model, selected):
        sites = [s["site"] for s in selected]
        self.assertEqual(len(sites), len(set(sites)), "one design per site")
        self.assertTrue(all(j in model.site_ids for j in sites))
        self.assertTrue(all(s["scenario"] in model.scenario_by_id for s in selected))
        cost = sum(model.scenario_by_id[s["scenario"]]["cost"] for s in selected)
        self.assertLessEqual(cost, model.budget)
        return cost

    def test_canonical_n80_budget5_live_tla_and_exact(self):
        res = self.tla80
        self.assertEqual(res["status"], "optimal")
        self._assert_feasible_selection(self.m80, res["selected"])
        self.assertEqual([(s["site"], s["scenario"]) for s in res["selected"]], [(79, 1), (65, 1), (54, 4)])
        ev = res["evaluation"]
        self.assertAlmostEqual(ev["true_objective"], 29.024730973595172, delta=1e-7)
        # MILP upper bound >= true objective at the selected x; PWL total equals MILP objective.
        self.assertGreaterEqual(res["milp_objective"], ev["true_objective"] - 1e-9)
        self.assertAlmostEqual(res["selected_pwl_total"], res["milp_objective"], delta=1e-5)
        # Certified exact optimum
        ex = self.exact80
        self.assertEqual(ex["status"], "optimal")
        self.assertTrue(ex["certified"])
        self.assertEqual(ex["estimated_configurations"], 56428)
        self.assertAlmostEqual(ex["exact_objective"], ev["true_objective"], delta=1e-9)
        self.assertEqual(sorted((s["site"], s["scenario"]) for s in ex["selected"]),
                         sorted((s["site"], s["scenario"]) for s in res["selected"]))
        # Positive true relative error (~0) vs negative legacy relative error from the additive metric.
        rel_true = (ex["exact_objective"] - ev["true_objective"]) / ex["exact_objective"]
        rel_legacy = (ex["exact_objective"] - ev["legacy_additive_metric"]) / ex["exact_objective"]
        self.assertAlmostEqual(rel_true, 0.0, delta=1e-9)
        self.assertAlmostEqual(rel_legacy, -0.04517, delta=1e-3)
        self.assertLess(rel_legacy, 0.0)

    def test_exact_enumeration_matches_independent_bruteforce_n9(self):
        inst = C.generate_instance(9, 100)
        m = C.build_model(inst, 1.0, 1.0, 1.0, budget=5)
        res = C.solve_exact_exhaustive(m, max_configurations=1000)
        self.assertEqual(res["status"], "optimal")
        self.assertEqual(res["estimated_configurations"], 24)
        # Independent brute force over all (none or scenario) assignments.
        best = -1.0
        best_sel = None
        options = [None] + [s["id"] for s in m.scenario_table]
        for combo in itertools.product(options, repeat=len(m.site_ids)):
            sel = [(j, r) for j, r in zip(m.site_ids, combo) if r is not None]
            if sum(m.scenario_by_id[r]["cost"] for _, r in sel) > m.budget:
                continue
            val = C.evaluate_selection(m, sel)["true_objective"]
            if val > best + 1e-15:
                best = val
                best_sel = sel
        self.assertAlmostEqual(res["exact_objective"], best, delta=1e-10)
        self.assertEqual(sorted((s["site"], s["scenario"]) for s in res["selected"]), sorted(best_sel))

    def test_n9_boundary_tla_matches_exact(self):
        inst = C.generate_instance(9, 100)
        for budget in [1, 5, 9]:
            m = C.build_model(inst, 1.0, 1.0, 1.0, budget=budget)
            seg = C.tla_segments(m, 0.05)
            tla = C.solve_tla_milp(m, seg, 0.05, time_limit=10.0)
            ex = C.solve_exact_exhaustive(m, max_configurations=1000)
            self.assertEqual(tla["status"], "optimal")
            self.assertEqual(ex["status"], "optimal")
            self._assert_feasible_selection(m, tla["selected"])
            self.assertLessEqual(tla["evaluation"]["true_objective"], ex["exact_objective"] + 1e-9)
            self.assertLessEqual(ex["exact_objective"], tla["milp_objective"] + 1e-6)

    def test_tight_budget_and_extreme_parameters(self):
        inst = C.generate_instance(20, 101)
        cases = [
            (0.05, 0.01, 0.1, 5, 0.05),
            (5.0, 10.0, 5.0, 5, 0.05),
            (1.0, 1.0, 1.0, 1, 0.05),     # tight budget: only cost-1 facilities fit
            (1.0, 1.0, 2.5, 8, 0.01),
        ]
        for beta, lam, theta, budget, eps in cases:
            with self.subTest(beta=beta, lam=lam, theta=theta, budget=budget, eps=eps):
                m = C.build_model(inst, beta, lam, theta, budget=budget)
                seg = C.tla_segments(m, eps)
                tla = C.solve_tla_milp(m, seg, eps, time_limit=15.0)
                ex = C.solve_exact_exhaustive(m, max_configurations=100000, time_limit=15.0)
                self.assertEqual(tla["status"], "optimal")
                cost = self._assert_feasible_selection(m, tla["selected"])
                self.assertLessEqual(cost, budget)
                if budget == 1:
                    self.assertTrue(all(s["scenario"] == 1 for s in tla["selected"]))
                    self.assertLessEqual(len(tla["selected"]), 1)
                self.assertEqual(ex["status"], "optimal")
                ev = tla["evaluation"]
                self.assertLessEqual(ev["true_objective"], ex["exact_objective"] + 1e-7)   # feasible <= optimum
                self.assertLessEqual(ex["exact_objective"], tla["milp_objective"] + 1e-5)  # upper bound property
                self.assertGreaterEqual(ev["true_objective"], 0.0)

    def test_tla_epsilon_and_budget_effects(self):
        inst = C.generate_instance(30, 100)
        m9 = C.build_model(inst, 1.0, 1.0, 1.0, budget=9)
        ex = C.solve_exact_exhaustive(m9, max_configurations=250000)
        self.assertEqual(ex["status"], "optimal")
        self.assertEqual(ex["estimated_configurations"], 20575)
        for eps in [0.1, 0.05, 0.01]:
            seg = C.tla_segments(m9, eps)
            res = C.solve_tla_milp(m9, seg, eps, time_limit=15.0)
            self.assertEqual(res["status"], "optimal")
            self.assertLessEqual(res["evaluation"]["true_objective"], ex["exact_objective"] + 1e-8)
            self.assertLessEqual(ex["exact_objective"], res["milp_objective"] + 1e-5)
            self.assertGreaterEqual(res["evaluation"]["true_objective"], 0.0)
        # Budget 9 selects 3 cost-3 facilities at N=30 seed=100 (matches research pattern).
        res05 = C.solve_tla_milp(m9, C.tla_segments(m9, 0.05), 0.05, time_limit=15.0)
        self.assertEqual(len(res05["selected"]), 3)
        self.assertTrue(all(s["cost"] == 3 for s in res05["selected"]))

    def test_exact_skips_above_cap(self):
        inst = C.generate_instance(60, 100)
        m = C.build_model(inst, 1.0, 1.0, 1.0, budget=9)
        self.assertEqual(C.count_configurations(len(m.site_ids), 9, [1, 2, 2, 3]), 2331542)
        res = C.solve_exact_exhaustive(m, max_configurations=1000)
        self.assertEqual(res["status"], "skipped")
        self.assertIn("exceed", res["message"])
        self.assertEqual(res["selected"], [])

    def test_budget5_optimal_uses_three_facilities_not_five(self):
        # Reconciles result_15.csv: budget 5 is NOT the budget behind its 5 facilities.
        counts = C.count_configurations(len(self.m80.site_ids), 5, [1, 2, 2, 3])
        self.assertEqual(counts, 56428)
        self.assertEqual(len(self.tla80["selected"]), 3)
        self.assertEqual(self.tla80["evaluation"]["budget_used"], 5)

    def test_configuration_counts_golden(self):
        costs = [1, 2, 2, 3]
        for sites, budget, expected in [(2, 5, 24), (4, 5, 204), (7, 5, 1450), (7, 9, 20575),
                                        (9, 5, 3685), (11, 5, 7932), (18, 5, 56428)]:
            self.assertEqual(C.count_configurations(sites, budget, costs), expected)


# ---------------------------------------------------------------------------
# Admissible upper bound and exact-DFS pruning (task 9)
# ---------------------------------------------------------------------------
class TestExactBoundAndPruning(unittest.TestCase):
    """Tests for the admissible upper bound of ``solve_exact_exhaustive``.

    Bound formula (see ``C.build_exact_bound_data``):
        UB(current, idx, R) = sum_k w_k * omega_k(current[k] + b_k(idx, R)),
    where ``b_k(idx, R)`` is the optimal value of the LP relaxation of
    customer k's multiple-choice knapsack over the remaining sites
    ``idx..n_sites-1`` with remaining budget ``R`` (upper concave hull per
    site, steepest hull slopes filled first).  ``omega_k`` is non-decreasing
    in u, so UB >= the true objective of every completion.
    """

    def test_bound_is_admissible_for_every_prefix_and_completion(self):
        # Enumerate every DFS prefix (partial selection among the first idx
        # sites) and every budget-feasible completion of the suffix; assert
        # the bound is >= the true objective of every completion.
        for n, seed, budget in [(9, 100, 5), (12, 101, 5), (15, 100, 6)]:
            with self.subTest(n=n, seed=seed, budget=budget):
                inst = C.generate_instance(n, seed)
                model = C.build_model(inst, 1.0, 1.0, 1.0, budget=budget)
                bound_data = C.build_exact_bound_data(model)
                sites = model.site_ids
                sc_ids = [s["id"] for s in model.scenario_table]
                cost = {s["id"]: s["cost"] for s in model.scenario_table}
                n_sites = len(sites)
                n_cust = len(model.customer_ids)
                checked = 0
                min_slack = float("inf")

                def enumerate_completions(idx, remaining, sel):
                    if idx == n_sites:
                        yield C.evaluate_selection(model, list(sel))["true_objective"]
                        return
                    j = sites[idx]
                    yield from enumerate_completions(idx + 1, remaining, sel)
                    for r in sc_ids:
                        c = cost[r]
                        if c <= remaining:
                            sel.append((j, r))
                            yield from enumerate_completions(idx + 1, remaining - c, sel)
                            sel.pop()

                def check_prefixes(idx, remaining, sel, cur):
                    nonlocal checked, min_slack
                    ub = bound_data.upper_bound(cur, idx, remaining)
                    for obj in enumerate_completions(idx, remaining, list(sel)):
                        checked += 1
                        slack = ub - obj
                        if slack < min_slack:
                            min_slack = slack
                        self.assertGreaterEqual(
                            ub, obj - 1e-12 * max(1.0, abs(obj)),
                            msg=f"bound {ub!r} < true objective {obj!r} "
                                f"(idx={idx}, remaining={remaining}, sel={sel})",
                        )
                    if idx < n_sites:
                        j = sites[idx]
                        # site j not opened
                        check_prefixes(idx + 1, remaining, sel, cur)
                        # site j opened with one scenario
                        for r in sc_ids:
                            c = cost[r]
                            if c <= remaining:
                                vec = [model.utility[(i, j, r)] for i in model.customer_ids]
                                check_prefixes(
                                    idx + 1, remaining - c, sel + [(j, r)],
                                    [cur[k] + vec[k] for k in range(n_cust)],
                                )

                check_prefixes(0, budget, [], [0.0] * n_cust)
                self.assertGreater(checked, 0)
                # At a leaf the bound degenerates to the true objective, so the
                # minimum slack must be ~0 (never materially negative).
                self.assertGreater(min_slack, -1e-11)
                # The bound is not vacuous: no completion may beat it.
                self.assertTrue(math.isfinite(min_slack))

    def test_bound_enabled_optima_match_previous_exhaustive_results(self):
        # Expected objectives are the previous (pre-bound) exhaustive results
        # saved in the baseline exhaustive run; the reported
        # exact_objective is now recomputed at the best leaf in
        # evaluate_selection order, so values agree within 1e-9, not bitwise.
        cases = [
            (9, 100, 5, 6.315997975961325, {(4, 2), (8, 4)}),
            (30, 100, 5, 17.30562315927528, {(5, 1), (6, 1), (13, 4)}),
            (30, 100, 9, 26.935310387512953, {(5, 4), (6, 4), (13, 4)}),
            (80, 100, 5, 29.024730973595172, {(79, 1), (65, 1), (54, 4)}),
        ]
        for n, seed, budget, previous_obj, expected_set in cases:
            with self.subTest(n=n, seed=seed, budget=budget):
                inst = C.generate_instance(n, seed)
                model = C.build_model(inst, 1.0, 1.0, 1.0, budget=budget)
                res = C.solve_exact_exhaustive(model, max_configurations=250_000, time_limit=60.0)
                self.assertEqual(res["status"], "optimal")
                self.assertTrue(res["certified"])
                self.assertAlmostEqual(res["exact_objective"], previous_obj, delta=1e-9)
                self.assertEqual({(s["site"], s["scenario"]) for s in res["selected"]}, expected_set)
                # Pruning is real and the diagnostics are consistent.
                self.assertGreater(res["pruned_nodes"], 0)
                self.assertEqual(res["bound_checks"], res["nodes_visited"])
                self.assertLessEqual(res["pruned_nodes"] + res["leaves_evaluated"], res["nodes_visited"])
                # The reported optimum is the true objective of the selection.
                sel = [(s["site"], s["scenario"]) for s in res["selected"]]
                ev = C.evaluate_selection(model, sel)
                self.assertAlmostEqual(ev["true_objective"], res["exact_objective"],
                                       delta=1e-12 * max(1.0, abs(res["exact_objective"])))
                self.assertLessEqual(ev["budget_used"], budget)

    def test_exact_objective_equals_evaluate_selection_for_no_pruning_n9(self):
        inst = C.generate_instance(9, 100)
        model = C.build_model(inst, 1.0, 1.0, 1.0, budget=5)
        res = C.solve_exact_exhaustive(model, max_configurations=1000)
        # The N=9 B=5 optimum is tied between scenarios 2 and 3 at site 4
        # (same cost 2 and same attractiveness 2); the original DFS order and
        # the representative-scenario collapse both return (4, 2), (8, 4).
        self.assertEqual(sorted((s["site"], s["scenario"]) for s in res["selected"]),
                         [(4, 2), (8, 4)])
        self.assertAlmostEqual(res["exact_objective"], res["evaluation"]["true_objective"],
                               delta=1e-12 * max(1.0, abs(res["exact_objective"])))

    def test_scenario_representatives_collapse_utility_identical_scenarios(self):
        for theta in (1.0, 2.5):
            inst = C.generate_instance(30, 100)
            m = C.build_model(inst, 1.0, 1.0, theta, budget=5)
            reps = C.equivalent_scenario_representatives(m)
            self.assertEqual(reps, [1, 2, 4])
            self.assertEqual(m.scenario_by_id[2]["cost"], m.scenario_by_id[3]["cost"])
            self.assertEqual(m.scenario_by_id[2]["attractiveness"], m.scenario_by_id[3]["attractiveness"])
            for i in m.customer_ids:
                for j in m.site_ids:
                    self.assertEqual(m.utility[(i, j, 2)], m.utility[(i, j, 3)])
            # The bound tables only keep the best utility per cost, so passing
            # representatives gives exactly the same tables as all scenarios.
            self.assertEqual(C.build_exact_bound_data(m).add, C.build_exact_bound_data(m, reps).add)

    def test_cap_gate_unchanged_for_n60_b9(self):
        # The admissible bound must not silently turn a cap-skipped solve into
        # a search: the gate still compares the full configuration count.
        inst = C.generate_instance(60, 100)
        m = C.build_model(inst, 1.0, 1.0, 1.0, budget=9)
        for cap in (250_000, 1_000_000, 2_000_000):
            res = C.solve_exact_exhaustive(m, max_configurations=cap)
            self.assertEqual(res["status"], "skipped")
            self.assertEqual(res["estimated_configurations"], 2331542)
            self.assertEqual(res["selected"], [])
            self.assertIsNone(res["exact_objective"])


# ---------------------------------------------------------------------------
# CSV, Excel and bundle artifacts
# ---------------------------------------------------------------------------
class TestResearchArtifacts(unittest.TestCase):
    @staticmethod
    def _rows(name):
        with (ROOT / name).open(newline="", encoding="utf-8-sig") as fh:
            return list(csv.DictReader(fh))

    def test_result_9_schema_and_statistics(self):
        rows = self._rows("result_9.csv")
        self.assertEqual(len(rows), 90)
        self.assertEqual(list(rows[0].keys()), [
            "", "N", "Seed", "Lambda", "Beta", "Theta", "Relative Error 5%", "TLA.Time 5%",
            "IP.Time 5%", "Total.TLA.Time 5%", "Relative Error 1%", "TLA.Time 1%",
            "IP.Time 1%", "Total.TLA.Time 1%", "Exact.Time", "Num.Facilities"])
        ns = sorted({int(float(r["N"])) for r in rows})
        self.assertEqual(ns, [80, 90, 100, 110, 120, 130, 140, 160, 180, 200, 250, 300, 350, 400, 450, 500, 550, 600])
        self.assertEqual(sorted({int(float(r["Seed"])) for r in rows}), [100, 101, 102, 103, 104])
        self.assertEqual({r["Lambda"] for r in rows}, {"1"})
        self.assertEqual({r["Beta"] for r in rows}, {"1"})
        self.assertEqual({r["Theta"] for r in rows}, {"1"})
        self.assertEqual({r["Num.Facilities"] for r in rows}, {"3"})
        negs = [(int(float(r["N"])), int(float(r["Seed"]))) for r in rows if float(r["Relative Error 1%"]) < 0]
        self.assertEqual(negs, [(130, 101), (140, 100), (180, 104)])
        self.assertTrue(all(float(r["Relative Error 5%"]) >= 0 for r in rows))
        self.assertTrue(all(float(r["Relative Error 5%"]) <= 0.05 for r in rows))
        self.assertTrue(all(float(r["Relative Error 1%"]) <= 0.01 for r in rows))
        for r in rows:
            self.assertAlmostEqual(float(r["TLA.Time 5%"]) + float(r["IP.Time 5%"]), float(r["Total.TLA.Time 5%"]), delta=0.011)
            self.assertAlmostEqual(float(r["TLA.Time 1%"]) + float(r["IP.Time 1%"]), float(r["Total.TLA.Time 1%"]), delta=0.011)
        first = rows[0]
        self.assertEqual(int(first["N"]), 80)
        self.assertEqual(int(first["Seed"]), 100)
        self.assertAlmostEqual(float(first["Relative Error 5%"]), 0.002662215, delta=1e-9)
        self.assertAlmostEqual(float(first["Relative Error 1%"]), 0.0, delta=1e-12)
        self.assertAlmostEqual(float(first["TLA.Time 5%"]), 2.6, delta=1e-9)
        self.assertAlmostEqual(float(first["Exact.Time"]), 18.42, delta=1e-9)

    def test_result_15_schema_and_statistics(self):
        rows = self._rows("result_15.csv")
        self.assertEqual(len(rows), 70)
        ns = sorted({int(float(r["N"])) for r in rows})
        self.assertEqual(ns, [80, 90, 100, 110, 120, 130, 140, 160, 180, 200, 250, 300, 350, 400])
        self.assertEqual({r["Num.Facilities"] for r in rows}, {"5"})
        neg5 = [(int(float(r["N"])), int(float(r["Seed"]))) for r in rows if float(r["Relative Error 5%"]) < 0]
        neg1 = [(int(float(r["N"])), int(float(r["Seed"]))) for r in rows if float(r["Relative Error 1%"]) < 0]
        self.assertEqual(len(neg5), 16)
        self.assertEqual(len(neg1), 9)
        self.assertIn((130, 102), neg5)
        self.assertAlmostEqual(next(float(r["Relative Error 5%"]) for r in rows if int(float(r["N"])) == 130 and int(float(r["Seed"])) == 102), -0.049970391, delta=1e-9)
        over1 = [(int(float(r["N"])), int(float(r["Seed"])), float(r["Relative Error 1%"])) for r in rows if float(r["Relative Error 1%"]) > 0.01 + 1e-12]
        self.assertEqual(over1, [(120, 100, over1[0][2])])
        self.assertAlmostEqual(over1[0][2], 0.015740087, delta=1e-9)
        self.assertTrue(all(float(r["Relative Error 5%"]) <= 0.05 for r in rows))
        first = rows[0]
        self.assertEqual((int(first["N"]), int(first["Seed"])), (80, 100))
        self.assertAlmostEqual(float(first["Relative Error 5%"]), 0.001900501, delta=1e-9)
        self.assertAlmostEqual(float(first["Exact.Time"]), 58.3, delta=1e-9)
        # N=400 exact times are the rounded values current in the CSV.
        exact400 = [float(r["Exact.Time"]) for r in rows if int(float(r["N"])) == 400]
        self.assertEqual(exact400, [191.52, 229.72, 407.41, 154.99, 243.96])

    def test_research_bundle_matches_csv(self):
        bundle = json.loads((ROOT / "prototype" / "data" / "research_runs.json").read_text(encoding="utf-8"))
        self.assertEqual(bundle["schema"], "cfldp.research_runs.v1")
        self.assertEqual([d["id"] for d in bundle["datasets"]], ["result_9", "result_15"])
        for ds in bundle["datasets"]:
            raw = (ROOT / ds["file"]).read_bytes()
            self.assertEqual(ds["sha256"], hashlib.sha256(raw).hexdigest())
            rows = self._rows(ds["file"])
            self.assertEqual(ds["row_count"], len(rows))
            self.assertEqual(len(ds["rows"]), len(rows))
            self.assertEqual(ds["inferred_budget"], 9 if ds["id"] == "result_9" else 15)
        self.assertEqual(bundle["datasets"][0]["budget_confidence"], "verified")
        self.assertEqual(bundle["datasets"][1]["budget_confidence"], "inferred")
        # summary per-N means agree with CSV
        ds = bundle["datasets"][1]
        for item in ds["summary"]["per_n"][:3]:
            sub = [r for r in ds["rows"] if r["N"] == item["N"]]
            self.assertAlmostEqual(item["mean_exact"], sum(r["Exact.Time"] for r in sub) / len(sub), delta=1e-9)
            self.assertEqual(item["neg_rel5"], sum(1 for r in sub if r["Relative Error 5%"] < 0))

    def test_excel_cleaning_and_anomalies(self):
        try:
            import openpyxl
        except Exception:
            self.skipTest("openpyxl not installed")
        xlsx = ROOT / "Results.xlsx"
        if not xlsx.exists():
            self.skipTest(
                "Results.xlsx is not present (untracked local research workbook); "
                "Excel cleaning checks are skipped on a clean checkout"
            )
        wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
        self.assertEqual(wb.sheetnames, ["Sheet9", "Sheet15", "pivot9", "pivot15", "result"])
        rows9 = [list(r) for r in wb["Sheet9"].iter_rows(values_only=True)]
        rows15 = [list(r) for r in wb["Sheet15"].iter_rows(values_only=True)]
        data9 = [[c for c in r if c is not None] for r in rows9[2:] if any(c is not None for c in r)]
        data15 = [[c for c in r if c is not None] for r in rows15[2:] if any(c is not None for c in r)]
        self.assertEqual(len(data9), 70)   # subset N=80..400 of the 90-row result_9.csv
        self.assertEqual(len(data15), 70)
        # Negative relative errors were replaced by 0 in the workbook.
        csv9 = self._rows("result_9.csv")
        csv15 = self._rows("result_15.csv")
        sheet9_map = {(int(r[1]), int(r[2])): r for r in data9}
        sheet15_map = {(int(r[0]), int(r[1])): r for r in data15}
        for r in csv9:
            key = (int(float(r["N"])), int(float(r["Seed"])))
            if float(r["Relative Error 1%"]) < 0:
                self.assertEqual(sheet9_map[key][7], 0)
        for r in csv15:
            key = (int(float(r["N"])), int(float(r["Seed"])))
            if float(r["Relative Error 5%"]) < 0:
                self.assertEqual(sheet15_map[key][2], 0)
            if float(r["Relative Error 1%"]) < 0:
                self.assertEqual(sheet15_map[key][6], 0)
        # N=400 exact times in Sheet15 are 100 s lower than the current CSV (old run / workbook snapshot).
        for seed in [100, 101, 102, 103, 104]:
            csv_val = next(float(r["Exact.Time"]) for r in csv15 if int(float(r["N"])) == 400 and int(float(r["Seed"])) == seed)
            self.assertAlmostEqual(sheet15_map[(400, seed)][10], csv_val - 100.0, delta=1e-9)
        # pivot15 / result sheet exact mean for N=400 is 145.52, CSV mean is 245.52.
        pivot15 = {}
        for r in wb["pivot15"].iter_rows(values_only=True):
            vals = [v for v in r if v is not None]
            if vals and isinstance(vals[0], (int, float)):
                pivot15[int(vals[0])] = vals
        self.assertAlmostEqual(pivot15[400][9], 145.52, delta=1e-6)
        csv400 = [float(r["Exact.Time"]) for r in csv15 if int(float(r["N"])) == 400]
        self.assertAlmostEqual(sum(csv400) / 5.0, 245.52, delta=1e-6)
        # Sheet9 relative-error columns match the CSV for non-negative rows.
        for r in csv9:
            key = (int(float(r["N"])), int(float(r["Seed"])))
            if key in sheet9_map and float(r["Relative Error 5%"]) >= 0:
                self.assertAlmostEqual(sheet9_map[key][3], float(r["Relative Error 5%"]), delta=1e-6)

    def test_precomputed_demo_bundle_is_labelled_and_consistent(self):
        path = ROOT / "prototype" / "data" / "precomputed_demo.json"
        if not path.exists():
            self.skipTest("precomputed demo not built")
        demo = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(demo["schema"], "cfldp.precomputed_demo.v1")
        self.assertIn("NOT Gurobi", demo["provenance"]["label"])
        case = demo["cases"][0]
        self.assertEqual((case["n_customer"], case["seed"], case["budget"]), (80, 100, 5))
        self.assertEqual(case["exact"]["status"], "optimal")
        self.assertAlmostEqual(case["exact"]["exact_objective"], 29.024730973595172, delta=1e-6)
        for run in case["runs"]:
            m = run["metrics"]
            self.assertAlmostEqual(m["relative_error_true"], (m["exact_objective"] - run["true_objective"]) / m["exact_objective"], delta=1e-12)
            self.assertAlmostEqual(m["relative_error_legacy_additive"], (m["exact_objective"] - run["legacy_additive_metric"]) / m["exact_objective"], delta=1e-12)
            self.assertAlmostEqual(m["relative_error_true"], 0.0, delta=1e-7)
            self.assertLess(m["relative_error_legacy_additive"], -0.04)
            self.assertGreater(m["milp_bound_overestimate"], 0.0)

    def test_canonical_instance_files_reproducible(self):
        for n, seed in [(80, 100), (30, 100), (30, 101), (120, 100)]:
            path = ROOT / "prototype" / "data" / "instances" / f"cfldp_n{n}_s{seed}.json"
            if not path.exists():
                self.skipTest("canonical instances not built")
            loaded = json.loads(path.read_text(encoding="utf-8"))
            fresh = C.generate_instance(n, seed)
            loaded_copy = dict(loaded)
            fresh_copy = dict(fresh)
            loaded_copy["provenance"] = {k: v for k, v in loaded["provenance"].items() if k != "exported_by"}
            fresh_copy["provenance"] = {k: v for k, v in fresh["provenance"].items() if k != "exported_by"}
            self.assertEqual(loaded_copy, fresh_copy)


class TestBenchmarkTool(unittest.TestCase):
    def test_benchmark_help_and_small_case_json(self):
        import subprocess
        import tempfile
        script = ROOT / "prototype" / "tools" / "benchmark.py"
        self.assertTrue(script.exists(), "prototype/tools/benchmark.py is missing")
        help_run = subprocess.run(
            [sys.executable, str(script), "--help"], capture_output=True, text=True, timeout=60)
        self.assertEqual(help_run.returncode, 0, help_run.stderr)
        self.assertIn("--exact-cap", help_run.stdout)
        self.assertIn("--time-limit", help_run.stdout)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bench.json"
            run = subprocess.run(
                [sys.executable, str(script), "--n", "9", "--seed", "100", "--budget", "5",
                 "--exact-cap", "1000", "--time-limit", "10", "--json", str(out)],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("N=9 seed=100 B=5", run.stdout)
            payload = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema"], "cfldp.benchmark.v1")
        case = payload["cases"][0]
        self.assertEqual((case["n"], case["seed"], case["budget"]), (9, 100, 5))
        self.assertEqual(case["status"], "optimal")
        self.assertTrue(case["certified"])
        self.assertAlmostEqual(case["exact_objective"], 6.315997975961325, delta=1e-9)
        self.assertGreater(case["pruned_nodes"], 0)
        self.assertTrue(case["optimal_and_under_time_limit"])


if __name__ == "__main__":
    unittest.main()
