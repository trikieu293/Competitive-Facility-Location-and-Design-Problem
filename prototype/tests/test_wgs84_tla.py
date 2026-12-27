"""Tests: WGS84 model, exact normalisation, stable forms, TLA.

Run from the repository root:
    python -B -m unittest prototype.tests.test_wgs84_tla -v

Covers: Haversine/u utilities, phi = sum_j max_r U_ijr, B_upper =
sum w_i omega_i(phi_i), alpha = 1/B_upper, tiny-utility stable -expm1 /
U/(U+u_C) evaluation where naive 1-exp(-x) rounds to zero, omega invariance
under the exact per-customer rescaling, derivative cross-check, B_upper as a
true upper bound, scaled TLA/MILP evaluation on the unscaled model, exact
enumeration parity (unscaled), u extremes, no-competitor edge and canonical
default bit-identity.
"""

from __future__ import annotations

import itertools
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "prototype"))

from core import cfldp as C  # noqa: E402
def _make_wgs84_instance(customers, controlled_sites, competitor_facilities, scenarios):
    return {
        "schema": "cfldp.instance.v1",
        "customers": customers,
        "controlled_sites": controlled_sites,
        "competitor_facilities": competitor_facilities,
        "scenarios": scenarios,
        "provenance": {"contract": "cfldp.custom_map.wgs84.v1"},
    }


def _to_model_instance(instance):
    return {
        "schema": "cfldp.instance.v1",
        "customers": instance["customers"],
        "controlled_sites": instance["controlled_sites"],
        "competitor_facilities": instance["competitor_facilities"],
        "scenarios": instance["scenarios"],
    }
from core import geo  # noqa: E402
from core import solve as SV  # noqa: E402
from core import wgs84_model as W  # noqa: E402
from core.bench import CFLDModelError  # noqa: E402


def scenarios3():
    return [
        {"id": 1, "levels": [0, 0]},
        {"id": 2, "levels": [1, 0]},
        {"id": 3, "levels": [0, 1]},
    ]


def passau_instance():
    return _make_wgs84_instance(
        customers=[
            {"id": "c1", "latitude": 48.560, "longitude": 13.440, "weight": 2},
            {"id": "c2", "latitude": 48.580, "longitude": 13.470, "weight": 3},
        ],
        controlled_sites=[
            {"id": "s1", "latitude": 48.565, "longitude": 13.445},
            {"id": "s2", "latitude": 48.575, "longitude": 13.460},
        ],
        competitor_facilities=[
            {"id": "k1", "latitude": 48.590, "longitude": 13.480, "attractiveness": 3.5},
        ],
        scenarios=scenarios3(),
    )


def tiny_instance():
    # 1 degree of longitude at the equator = 111.195 km; u = 0.01 km ->
    # d/u ~ 11119.5, beta=5 -> U ~ 6e-26; lam*phi ~ 3e-26 -> naive
    # 1 - exp(-x) rounds to exactly 0.0 in binary64.
    return _make_wgs84_instance(
        customers=[{"id": "c1", "latitude": 0.0, "longitude": 0.0, "weight": 1}],
        controlled_sites=[{"id": "s1", "latitude": 0.0, "longitude": 10.0}],
        competitor_facilities=[
            {"id": "k1", "latitude": 0.0, "longitude": -10.0, "attractiveness": 0.5},
        ],
        scenarios=scenarios3()[:2],
    )


def build(instance, beta=1.2, lam=0.8, theta=1.1, budget=3, u=1.0):
    mi = _to_model_instance(instance)
    return W.build_unscaled(mi, beta, lam, theta, budget, u)


def brute_force_best(model):
    options = [None] + list(model.scenario_by_id)
    best = -1.0
    best_pairs = []
    tested = 0
    for combo in itertools.product(options, repeat=len(model.site_ids)):
        pairs = [(j, r) for j, r in zip(model.site_ids, combo) if r is not None]
        cost = sum(model.scenario_by_id[r]["cost"] for _, r in pairs)
        if cost > model.budget:
            continue
        tested += 1
        value = SV.evaluate_selection(model, pairs)["true_objective"]
        if value > best:
            best = value
            best_pairs = pairs
    return best, best_pairs, tested


class TestBuildAndFormulas(unittest.TestCase):
    def test_utility_phi_uc_b_formulas(self):
        inst = passau_instance()
        m = build(inst, beta=1.2, lam=0.8, theta=1.1, budget=3, u=1.0)
        self.assertEqual(m.distance_unit_km, 1.0)
        self.assertEqual(m.objective_scale, 1.0)
        self.assertEqual(m.alpha, 1.0)
        for c in inst["customers"]:
            for s in inst["controlled_sites"]:
                d = geo.haversine_km(c["latitude"], c["longitude"],
                                     s["latitude"], s["longitude"])
                self.assertEqual(m.distance_km[(c["id"], s["id"])], d)
                base = (d / 1.0 + 1.0) ** (-1.2)
                for sc in m.scenario_table:
                    self.assertEqual(m.utility[(c["id"], s["id"], sc["id"])],
                                     sc["attractiveness"] * base)
        for c in inst["customers"]:
            d = geo.haversine_km(c["latitude"], c["longitude"], 48.590, 13.480)
            expected_uc = 3.5 * (d / 1.0 + 1.0) ** (-1.2)
            self.assertEqual(m.u_c[c["id"]], expected_uc)
            phi_expected = sum(
                max(m.utility[(c["id"], s["id"], sc["id"])] for sc in m.scenario_table)
                for s in inst["controlled_sites"])
            self.assertEqual(m.phi[c["id"]], phi_expected)
        expected_b = sum(
            c["weight"] * W.stable_omega(m.phi[c["id"]], m.u_c[c["id"]], 0.8)
            for c in inst["customers"])
        self.assertEqual(m.b_upper, expected_b)
        self.assertGreater(m.b_upper, 0.0)
        self.assertTrue(math.isfinite(m.b_upper))

    def test_u_changes_utilities_and_scaled_model(self):
        inst = passau_instance()
        m1 = build(inst, u=1.0)
        m2 = build(inst, u=0.25)
        d = m1.distance_km[("c1", "s1")]
        attr = m1.scenario_by_id[1]["attractiveness"]
        self.assertEqual(m1.utility[("c1", "s1", 1)], attr * (d / 1.0 + 1.0) ** (-1.2))
        self.assertEqual(m2.utility[("c1", "s1", 1)], attr * (d / 0.25 + 1.0) ** (-1.2))
        # Smaller u makes distance matter more: for d > 0 the utility and phi
        # strictly decrease as u shrinks (d/u grows).
        self.assertLess(m2.utility[("c1", "s1", 1)], m1.utility[("c1", "s1", 1)])
        self.assertLess(m2.phi["c1"], m1.phi["c1"])
        scaled = W.build_scaled(m1)
        self.assertTrue(scaled.scaled)
        self.assertIs(scaled.unscaled, m1)
        self.assertEqual(scaled.phi, {"c1": 1.0, "c2": 1.0})
        self.assertEqual(scaled.objective_scale, 1.0 / m1.b_upper)
        self.assertEqual(scaled.alpha, 1.0 / m1.b_upper)
        self.assertEqual(scaled.b_upper, m1.b_upper)
        for i in m1.customer_ids:
            self.assertEqual(scaled.lambdas[i], 0.8 * m1.phi[i])
            self.assertEqual(scaled.u_c[i], m1.u_c[i] / m1.phi[i])
            bracket = sum(
                max(scaled.utility[(i, j, r)] for r in scaled.scenario_by_id)
                for j in scaled.site_ids)
            self.assertAlmostEqual(bracket, 1.0, delta=1e-12)

    def test_u_extremes_build_finite(self):
        inst = passau_instance()
        for u in (0.01, 1000.0):
            with self.subTest(u=u):
                m = build(inst, u=u)
                for i in m.customer_ids:
                    self.assertTrue(math.isfinite(m.phi[i]) and m.phi[i] > 0.0)
                self.assertTrue(math.isfinite(m.b_upper) and m.b_upper > 0.0)
                s = W.build_scaled(m)
                self.assertTrue(math.isfinite(s.objective_scale) and s.objective_scale > 0.0)

    def test_build_validation_errors(self):
        inst = passau_instance()
        mi = _to_model_instance(inst)
        with self.assertRaises(CFLDModelError):
            W.build_unscaled(mi, 1.0, 1.0, 1.0, 3, 0.009)
        with self.assertRaises(CFLDModelError):
            W.build_unscaled(mi, 1.0, 1.0, 1.0, 3, 1.2345)
        with self.assertRaises(CFLDModelError):
            W.build_unscaled(mi, 0.0, 1.0, 1.0, 3, 1.0)
        with self.assertRaises(CFLDModelError):
            W.build_unscaled(mi, 1.0, 1.0, 1.0, 13, 1.0)
        bad = _make_wgs84_instance(
            [{"id": "c1", "x": 10, "y": 10, "weight": 1}],
            [{"id": "s1", "latitude": 48.5, "longitude": 13.4}],
            [], [{"id": 1, "levels": [0]}])
        with self.assertRaises(CFLDModelError):
            W.build_unscaled(bad, 1.0, 1.0, 1.0, 3, 1.0)
        with self.assertRaises(TypeError):
            W.build_scaled(mi)


class TestStableEvaluation(unittest.TestCase):
    def test_tiny_utilities_do_not_underflow(self):
        m = build(tiny_instance(), beta=5.0, lam=0.5, theta=1.0, budget=2, u=0.01)
        phi = m.phi["c1"]
        self.assertGreater(phi, 0.0)
        self.assertLess(phi, 1e-20)
        # The naive canonical formula collapses to exactly zero here ...
        naive = (1.0 - math.exp(-0.5 * phi)) * (1.0 - m.u_c["c1"] / (phi + m.u_c["c1"]))
        self.assertEqual(naive, 0.0)
        # ... while the stable -expm1 / ratio form stays positive and equal to
        # its mathematical definition.
        uc = m.u_c["c1"]
        expected = -math.expm1(-0.5 * (phi + uc)) * (phi / (phi + uc))
        self.assertEqual(m.omega(phi, "c1"), expected)
        self.assertGreater(m.omega(phi, "c1"), 0.0)
        self.assertGreater(m.b_upper, 0.0)
        scaled = W.build_scaled(m)
        self.assertGreater(scaled.omega(phi / phi, "c1"), 0.0)
        self.assertTrue(math.isfinite(scaled.objective_scale))
        # A selection with a single site has positive realized objective.
        ev = SV.evaluate_selection(m, [("s1", 1)])
        self.assertGreater(ev["true_objective"], 0.0)
        evs = SV.evaluate_selection(scaled, [("s1", 1)])
        self.assertAlmostEqual(evs["true_objective"], ev["true_objective"], delta=1e-12 * ev["true_objective"])

    def test_omega_invariance_and_derivative(self):
        m = build(passau_instance())
        scaled = W.build_scaled(m)
        for i in m.customer_ids:
            phi = m.phi[i]
            for u in (0.0, 1e-12, 0.1 * phi, 0.5 * phi, phi, 2.0 * phi):
                a = m.omega(u, i)
                b = scaled.omega(u / phi, i)
                scale = max(abs(a), 1e-300)
                self.assertLessEqual(abs(a - b), 1e-12 * scale + 1e-300, (i, u, a, b))
                da = m.omega_derivative(u, i)
                db = scaled.omega_derivative(u / phi, i) / phi
                self.assertLessEqual(abs(da - db), 1e-11 * max(abs(da), 1e-300) + 1e-300)
            # non-negative derivative on u >= 0 and analytic value at u = 0
            for u in (0.0, 0.2 * phi, phi):
                self.assertGreaterEqual(m.omega_derivative(u, i), 0.0)
            expected_d0 = -math.expm1(-0.8 * m.u_c[i]) / m.u_c[i] if m.u_c[i] > 0 else 0.8
            self.assertAlmostEqual(m.omega_derivative(0.0, i), expected_d0,
                                   delta=1e-12 * max(abs(expected_d0), 1e-300))
            # finite-difference cross-check (step is 1e-6 relative of total)
            for u in (0.2 * phi, 0.5 * phi):
                fd = W.omega_derivative_fd(m, u, i)
                exact = m.omega_derivative(u, i)
                self.assertLessEqual(abs(fd - exact), 1e-5 * max(abs(exact), 1e-12))

    def test_no_competitor_edge(self):
        inst = _make_wgs84_instance(
            customers=[{"id": "c1", "latitude": 48.56, "longitude": 13.44, "weight": 2}],
            controlled_sites=[{"id": "s1", "latitude": 48.57, "longitude": 13.45}],
            competitor_facilities=[],
            scenarios=[{"id": 1, "levels": [0, 0]}])
        m = build(inst, beta=1.0, lam=1.0, theta=1.0, budget=1)
        self.assertEqual(m.u_c["c1"], 0.0)
        self.assertGreater(m.b_upper, 0.0)
        self.assertGreater(m.omega(m.phi["c1"], "c1"), 0.0)
        # Removable limit at u = u_c = 0: omega(0) = 0, omega'(0) = lam.
        self.assertEqual(m.omega(0.0, "c1"), 0.0)
        self.assertEqual(m.omega_derivative(0.0, "c1"), 1.0)
        # TLA segmentation must work on a 0-competitor WGS84 map.
        segs = SV.tla_segments(m, 0.05)
        self.assertGreaterEqual(segs["total_segments"], 1)
        self.assertEqual(SV.evaluate_selection(m, [])["true_objective"], 0.0)


class TestBoundAndSolve(unittest.TestCase):
    def test_b_upper_true_upper_bound_no_competitor_too(self):
        inst = passau_instance()
        m = build(inst)
        best, pairs, tested = brute_force_best(m)
        self.assertGreater(tested, 0)
        self.assertLessEqual(best, m.b_upper + 1e-12)
        ev = SV.evaluate_selection(m, pairs)
        self.assertAlmostEqual(ev["true_objective"], best, delta=1e-15)
        # Scaled evaluation is invariant for every brute-force selection.
        scaled = W.build_scaled(m)
        evs = SV.evaluate_selection(scaled, pairs)
        self.assertAlmostEqual(evs["true_objective"], best, delta=1e-12 * best)

    def test_scaled_tla_and_milp_report_unscaled(self):
        if not SV.tla_milp_available():
            self.skipTest("SciPy/HiGHS not installed in this environment")
        m = build(passau_instance())
        scaled = W.build_scaled(m)
        eps = 0.05
        segs = SV.tla_segments(scaled, eps)
        for i in m.customer_ids:
            L = segs["l_dict"][i]
            # bracket is exactly phi' = 1; widths positive and sum to 1
            self.assertEqual(segs["c_dict"][(i, L + 1)], 1.0)
            widths = [segs["a_dict"][(i, l)] for l in range(1, L + 1)]
            self.assertTrue(all(w >= -1e-12 for w in widths))
            self.assertAlmostEqual(sum(widths), 1.0, delta=1e-12)
            for u in (0.0, 0.25, 0.5, 0.75, 1.0):
                self.assertGreaterEqual(
                    SV.pwl_value(segs, i, u), scaled.omega(u, i) - 1e-9)
        res = SV.solve_tla_milp(scaled, segs, eps,
                                objective_scale=scaled.objective_scale,
                                evaluation_model=m)
        self.assertEqual(res["status"], "optimal")
        pairs = [(s["site"], s["scenario"]) for s in res["selected"]]
        ev = SV.evaluate_selection(m, pairs)
        self.assertEqual(res["evaluation"]["true_objective"], ev["true_objective"])
        self.assertEqual(res["evaluation"]["legacy_additive_metric"],
                         ev["legacy_additive_metric"])
        for got, want in zip(res["evaluation"]["per_customer"], ev["per_customer"]):
            self.assertEqual(got["customer"], want["customer"])
            self.assertEqual(got["utility"], want["utility"])
            self.assertEqual(got["omega"], want["omega"])
            self.assertEqual(got["weight"], want["weight"])
        # Every reported utility is the unscaled one; it differs from scaled.
        scaled_ev = SV.evaluate_selection(scaled, pairs)
        self.assertNotEqual(res["evaluation"]["per_customer"][0]["utility"],
                            scaled_ev["per_customer"][0]["utility"])
        for row in res["evaluation"]["per_customer"]:
            i = row["customer"]
            seg_u = sum(scaled.utility[(i, j, r)] for (j, r) in pairs)
            self.assertEqual(row["pwl_value"], SV.pwl_value(segs, i, seg_u))
            self.assertGreaterEqual(row["pwl_value"], row["omega"] - 1e-9)
        self.assertGreaterEqual(res["milp_objective"],
                                ev["true_objective"] - 1e-7 * max(1.0, ev["true_objective"]))
        self.assertTrue(math.isfinite(res["milp_objective"]))
        # Unscaled solve (default path) returns an evaluation from the model
        # passed in and stays close to the exact optimum.
        segs_u = SV.tla_segments(m, eps)
        res_u = SV.solve_tla_milp(m, segs_u, eps)
        pairs_u = [(s["site"], s["scenario"]) for s in res_u["selected"]]
        ev_u = SV.evaluate_selection(m, pairs_u)
        self.assertEqual(res_u["evaluation"]["true_objective"], ev_u["true_objective"])
        best, _, _ = brute_force_best(m)
        self.assertGreaterEqual(ev_u["true_objective"], best - 1e-2 * max(best, 1.0))
        self.assertGreaterEqual(ev["true_objective"], best - 1e-2 * max(best, 1.0))

    def test_exact_enumeration_unscaled_and_tiny(self):
        m = build(passau_instance())
        exact = SV.solve_exact_exhaustive(m, max_configurations=250000, time_limit=5.0)
        self.assertEqual(exact["status"], "optimal")
        self.assertTrue(exact["certified"])
        best, pairs, _ = brute_force_best(m)
        self.assertAlmostEqual(exact["exact_objective"], best, delta=1e-12 * best)
        ex_pairs = [(s["site"], s["scenario"]) for s in exact["selected"]]
        self.assertAlmostEqual(
            SV.evaluate_selection(m, ex_pairs)["true_objective"], best,
            delta=1e-12 * best)
        # Tiny utility: exact leaf objective uses the stable omega, stays > 0.
        mt = build(tiny_instance(), beta=5.0, lam=0.5, theta=1.0, budget=2, u=0.01)
        ex_tiny = SV.solve_exact_exhaustive(mt, max_configurations=250000, time_limit=5.0)
        self.assertEqual(ex_tiny["status"], "optimal")
        self.assertTrue(ex_tiny["certified"])
        self.assertGreater(ex_tiny["exact_objective"], 0.0)
        tiny_pairs = [(s["site"], s["scenario"]) for s in ex_tiny["selected"]]
        self.assertEqual(
            ex_tiny["exact_objective"],
            SV.evaluate_selection(mt, tiny_pairs)["true_objective"])

    def test_canonical_defaults_bit_identical(self):
        inst = C.generate_instance(9, 100)
        model = C.build_model(inst, 1.0, 1.0, 1.0, 5)
        segs = C.tla_segments(model, 0.05)
        p_default = C.build_tla_milp_problem(model, segs)
        p_explicit = C.build_tla_milp_problem(model, segs, objective_scale=1.0)
        self.assertEqual(p_default.c_obj, p_explicit.c_obj)
        self.assertEqual(p_default.rows, p_explicit.rows)
        self.assertEqual(p_default.vals, p_explicit.vals)
        expected_first = -model.weight[model.customer_ids[0]] * (
            segs["a_dict"][(model.customer_ids[0], 1)] * segs["b_dict"][(model.customer_ids[0], 1)])
        self.assertEqual(p_default.c_obj[p_default.n_x], expected_first)
        if SV.tla_milp_available():
            r1 = C.solve_tla_milp(model, segs, 0.05)
            r2 = C.solve_tla_milp(model, segs, 0.05,
                                  objective_scale=1.0, evaluation_model=model)
            self.assertEqual(r1["milp_objective"], r2["milp_objective"])
            self.assertEqual(r1["evaluation"], r2["evaluation"])
            self.assertEqual(r1["selected"], r2["selected"])
            self.assertEqual(r1["selected_pwl_total"], r2["selected_pwl_total"])

    def test_exact_bound_data_admissible_on_tiny_and_multiscale_wgs84(self):
        import random
        # Tiny-utility regime where literal 1 - exp(-lam * u_total) underflows to 0.0
        mt = build(tiny_instance(), beta=5.0, lam=0.5, theta=1.0, budget=2, u=0.01)
        bd = SV.build_exact_bound_data(mt)
        n_c = len(mt.customer_ids)
        root_ub = bd.upper_bound([0.0] * n_c, 0, mt.budget)
        # Confirm the old naive expression would indeed underflow on this instance
        naive_zero = all(
            (1.0 - math.exp(-mt.lam * (bd.base[0][mt.budget][k]))) == 0.0
            for k in range(n_c)
        )
        self.assertTrue(naive_zero, "fixture should trigger naive 1 - exp(-x) underflow")
        self.assertGreater(root_ub, 0.0)
        best_tiny, _, _ = brute_force_best(mt)
        self.assertGreaterEqual(root_ub, best_tiny - 1e-12 * max(1.0, best_tiny))

        # Pruning DFS must agree exactly with unpruned brute-force reference searcher
        dfs_res = SV.solve_exact_exhaustive(mt, max_configurations=250000, time_limit=5.0)
        bf_res = SV.solve_exact_exhaustive(
            mt, max_configurations=250000, time_limit=5.0,
            exact_searcher=SV.BruteForceReferenceSearcher(),
        )
        self.assertEqual(dfs_res["status"], "optimal")
        self.assertEqual(bf_res["status"], "optimal")
        self.assertAlmostEqual(
            dfs_res["exact_objective"], bf_res["exact_objective"],
            delta=1e-12 * max(1.0, bf_res["exact_objective"]),
        )

        # Randomized multi-scale (beta, lam, u) admissibility sweep
        rng = random.Random(20261226)
        base_inst = passau_instance()
        for _ in range(12):
            beta = rng.choice((0.5, 1.5, 3.0, 5.0))
            lam = rng.choice((1e-3, 0.05, 0.5, 2.0, 8.0))
            u = rng.choice((0.01, 0.1, 1.0, 25.0))
            m = build(base_inst, beta=beta, lam=lam, theta=1.0, budget=2, u=u)
            bd_m = SV.build_exact_bound_data(m)
            ub = bd_m.upper_bound([0.0] * len(m.customer_ids), 0, m.budget)
            best, _, _ = brute_force_best(m)
            self.assertGreaterEqual(
                ub, best - 1e-12 * max(1.0, best),
                f"inadmissible UB for beta={beta} lam={lam} u={u}: ub={ub} best={best}",
            )
            r_dfs = SV.solve_exact_exhaustive(m, max_configurations=250000, time_limit=5.0)
            r_bf = SV.solve_exact_exhaustive(
                m, max_configurations=250000, time_limit=5.0,
                exact_searcher=SV.BruteForceReferenceSearcher(),
            )
            self.assertAlmostEqual(
                r_dfs["exact_objective"], r_bf["exact_objective"],
                delta=1e-11 * max(1.0, r_bf["exact_objective"]),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
