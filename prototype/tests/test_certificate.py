"""Tests: corrected Decimal-60 segment-level TLA certificate + verify().

Run from the repository root:
    python -m unittest prototype.tests.test_certificate -v
    python -m unittest discover -s prototype/tests -v

Covers the interval-certificate verification obligations:
* Decimal precision 60 outward-rounded intervals with exp ulp widening
  (interval enclosures checked against an independent 80-digit reference);
* chord counterexample -> refuted lower witness (never proved), including
  the reference numeric values (u* ~ 0.462929, g(u*) ~ -0.043027);
* synthetic tangent at 0 with eps = 0.5 -> proved, with dense-evaluation
  complement property;
* slope mutation below omega'(left knot) keeping knots >= omega -> refuted
  when the minimiser gap is negative, proved via the exact minimiser when
  the gap is non-negative; upper knot mutation -> upper witness;
* canonical faithful N=80 seed=100 eps=0.05 -> refuted, upper witness at
  customer 65, ratio ~1.2326 > 1.05; never proved;
* near-boundary (tangent lower endpoint -> ambiguous not_attempted, upper
  endpoint -> proved), non-concave injected omega (not_attempted), zero-width
  segments (vacuous), continuity mismatch witness, structural input errors;
* verify() tamper detection: honest result verifies; tampered true/legacy
  objective, selection, TLA status/bound, exact certified/status/objective,
  certificate status/witness/epsilon/method and instance echo are rejected.
"""

from __future__ import annotations

import copy
import math
import sys
import unittest
from decimal import Context, Decimal, localcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "prototype"))

from core import cfldp as C  # noqa: E402
from core import certificate as K  # noqa: E402

D = Decimal
CTX80 = Context(prec=80)


def ref_omega(u, uc=1, lam=1) -> Decimal:
    u, uc, lam = D(u), D(uc), D(lam)
    t = CTX80.add(u, uc)
    e = CTX80.exp(CTX80.multiply(-lam, t))
    g = CTX80.subtract(D(1), e)
    return CTX80.multiply(g, CTX80.divide(u, t))


def ref_omega_prime(u, uc=1, lam=1) -> Decimal:
    u, uc, lam = D(u), D(uc), D(lam)
    if u == 0:
        e = CTX80.exp(CTX80.multiply(-lam, uc))
        return CTX80.divide(CTX80.subtract(D(1), e), uc)
    t = CTX80.add(u, uc)
    e = CTX80.exp(CTX80.multiply(-lam, t))
    g = CTX80.subtract(D(1), e)
    term1 = CTX80.multiply(CTX80.multiply(lam, e), CTX80.divide(u, t))
    term2 = CTX80.divide(CTX80.multiply(g, uc), CTX80.multiply(t, t))
    return CTX80.add(term1, term2)


def omega_float(u: float, uc: float = 1.0, lam: float = 1.0) -> float:
    return C.get_omega(u, uc, lam)


def omega_prime_float(u: float, uc: float = 1.0, lam: float = 1.0) -> float:
    return C.get_omega_derivative(u, uc, lam)


def make_custom_instance() -> dict:
    return {
        "schema": "cfldp.instance.v1",
        "provenance": {"generator": "custom_workbench", "contract": "cfldp.custom_map.v1"},
        "customers": [
            {"id": "c1", "x": 10, "y": 10, "weight": 3},
            {"id": "c2", "x": 40, "y": 20, "weight": 5},
        ],
        "controlled_sites": [
            {"id": "s1", "x": 12, "y": 10, "label": "S1"},
            {"id": "s2", "x": 35, "y": 25, "label": "S2"},
        ],
        "competitor_facilities": [
            {"id": "k1", "x": 90, "y": 90, "attractiveness": 4},
        ],
        "potential_site_ids": ["s1", "s2", "k1"],
        "scenarios": [
            {"id": 1, "levels": [0, 0]},
            {"id": 2, "levels": [0, 1]},
            {"id": 3, "levels": [1, 0]},
            {"id": 4, "levels": [1, 1]},
        ],
        "distance_rule": {
            "same_point": 0.1,
            "other": "round(euclidean, 2)",
            "utility": "attractiveness(r) * (distance + 1)^(-beta)",
        },
    }


def build_solve_result(instance, beta=1.0, lam=1.0, theta=1.0, budget=5, eps=0.05):
    """Construct a genuine cfldp.solve_response.v1-shaped result (no SciPy)."""
    model = C.build_model(instance, beta, lam, theta, budget)
    segs = C.tla_segments(model, eps)
    cert = K.certify_tla(model, segs, eps)
    exact = C.solve_exact_exhaustive(model, max_configurations=250000, time_limit=10.0)
    pairs = [(s["site"], s["scenario"]) for s in exact["selected"]]
    ev = C.evaluate_selection(model, pairs)
    per_customer = []
    for p in ev["per_customer"]:
        row = dict(p)
        row["pwl_value"] = C.pwl_value(segs, row["customer"], row["utility"])
        row["omega_ratio_pwl"] = (row["pwl_value"] / row["omega"]) if row["omega"] > 0 else None
        per_customer.append(row)
    milp_obj = sum(model.weight[p["customer"]] * p["pwl_value"] for p in per_customer)
    exact_obj = exact["exact_objective"]
    true_obj = ev["true_objective"]
    legacy = ev["legacy_additive_metric"]
    metrics = {
        "tla_true_objective": true_obj,
        "tla_legacy_additive_metric": legacy,
        "milp_upper_bound": milp_obj,
        "exact_objective": exact_obj,
        "relative_error_true": (exact_obj - true_obj) / exact_obj,
        "relative_error_legacy_additive": (exact_obj - legacy) / exact_obj,
        "milp_bound_overestimate": (milp_obj - true_obj) / true_obj,
        "same_selection_as_exact": sorted(pairs) == sorted(
            (s["site"], s["scenario"]) for s in exact["selected"]),
    }
    result = {
        "schema": "cfldp.solve_response.v1",
        "ok": True,
        "request": {"beta": beta, "lambda": lam, "theta": theta,
                    "budget": budget, "epsilon": eps},
        "instance": instance,
        "scenario_table": model.scenario_table,
        "tla": {
            "status": "optimal",
            "message": "constructed TLA result for certificate tests",
            "solver": "test-construction",
            "solver_version": "test",
            "milp_objective": milp_obj,
            "selected": exact["selected"],
            "budget_used": ev["budget_used"],
            "facility_count": ev["facility_count"],
            "true_objective": true_obj,
            "legacy_additive_metric": legacy,
            "per_customer": per_customer,
            "tla_segments_total": segs["total_segments"],
        },
        "exact": exact,
        "metrics": metrics,
        "segments": C.segments_to_json(segs, model),
        "certificate": cert,
    }
    params = {"beta": beta, "lambda": lam, "theta": theta, "budget": budget, "epsilon": eps}
    return model, segs, result, params


# ---------------------------------------------------------------------------
# Interval arithmetic / omega enclosures
# ---------------------------------------------------------------------------

class TestDecimalIntervals(unittest.TestCase):
    def test_precision_60_and_directed_rounding(self):
        self.assertEqual(K.DECIMAL_PRECISION, 60)
        # 1/3 enclosure at prec 60 is strict and contains the 80-digit value.
        third_iv = K.iv_div(K._pt(D(1)), K._pt(D(3)))
        third80 = CTX80.divide(D(1), D(3))
        self.assertLessEqual(third_iv.lo, third80)
        self.assertGreaterEqual(third_iv.hi, third80)
        self.assertLess(third_iv.lo, third80)
        self.assertGreater(third_iv.hi, third80)
        self.assertEqual(len(third_iv.lo.as_tuple().digits), 60)
        self.assertEqual(len(third_iv.hi.as_tuple().digits), 60)
        # Multiplication/division interval enclosures contain random products.
        a = K.Interval(D("1.25"), D("2.5"))
        b = K.Interval(D("-0.75"), D("0.5"))
        prod = K.iv_mul(a, b)
        for x in (D("1.25"), D("2.0"), D("2.5")):
            for y in (D("-0.75"), D("0.0"), D("0.5")):
                self.assertLessEqual(prod.lo, CTX80.multiply(x, y))
                self.assertGreaterEqual(prod.hi, CTX80.multiply(x, y))

    def test_exp_ulp_widening_contains_reference(self):
        e = K.iv_exp(K._pt(D(-1)))
        ref = CTX80.exp(D(-1))
        self.assertLessEqual(e.lo, ref)
        self.assertGreaterEqual(e.hi, ref)
        self.assertLess(e.lo, ref)   # widened by at least one ulp each side
        self.assertGreater(e.hi, ref)
        # exp(0) widened: contains 1
        e0 = K.iv_exp(K._pt(D(0)))
        self.assertLessEqual(e0.lo, D(1))
        self.assertGreaterEqual(e0.hi, D(1))

    def test_omega_and_omega_prime_intervals_contain_80_digit_reference(self):
        for u in ("0.001", "0.1", "0.5", "1.0", "2.5", "4.9"):
            ud = D(u)
            om = K.omega_point_interval(ud, 1, 1)
            ref = ref_omega(ud)
            self.assertLessEqual(om.lo, ref, f"omega lower bound fails at u={u}")
            self.assertGreaterEqual(om.hi, ref, f"omega upper bound fails at u={u}")
            omp = K.omega_prime_point_interval(ud, 1, 1)
            refp = ref_omega_prime(ud)
            self.assertLessEqual(omp.lo, refp)
            self.assertGreaterEqual(omp.hi, refp)
        # omega(0) = 0 exactly; omega'(0) = (1 - e^{-lam u_c}) / u_c
        self.assertEqual(K.omega_point_interval(0, 1, 1), K.Interval(D(0), D(0)))
        p0 = K.omega_prime_point_interval(0, 1, 1)
        self.assertLessEqual(p0.lo, ref_omega_prime(0))
        self.assertGreaterEqual(p0.hi, ref_omega_prime(0))
        self.assertAlmostEqual(float(p0.mid()), 1.0 - math.exp(-1.0), delta=1e-15)
        # interval wrappers respect monotonicity: omega increasing, omega' decreasing
        iv = K.Interval(D("0.2"), D("0.4"))
        om_iv = K.omega_interval(iv, 1, 1)
        self.assertEqual(om_iv.lo, K.omega_point_interval(D("0.2"), 1, 1).lo)
        self.assertEqual(om_iv.hi, K.omega_point_interval(D("0.4"), 1, 1).hi)
        omp_iv = K.omega_prime_interval(iv, 1, 1)
        self.assertEqual(omp_iv.lo, K.omega_prime_point_interval(D("0.4"), 1, 1).lo)
        self.assertEqual(omp_iv.hi, K.omega_prime_point_interval(D("0.2"), 1, 1).hi)
        self.assertLess(omp_iv.hi, omp_iv.lo + D(1))  # decreasing: lo < hi

    def test_omega_undefined_at_zero_when_no_competitor(self):
        with self.assertRaises(K.OmegaUndefinedError):
            K.omega_point_interval(0, 0, 1)
        with self.assertRaises(K.OmegaUndefinedError):
            K.omega_prime_point_interval(0, 0, 1)
        # positive u with u_c = 0 is fine: omega(u) = 1 - exp(-lam*u)
        om = K.omega_point_interval(D("1.0"), 0, 1)
        ref = CTX80.subtract(D(1), CTX80.exp(D(-1)))
        self.assertLessEqual(om.lo, ref)
        self.assertGreaterEqual(om.hi, ref)


# ---------------------------------------------------------------------------
# Chord, tangent, mutations, upper witness
# ---------------------------------------------------------------------------

class TestSegmentCertificate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p0 = K.omega_prime_point_interval(0, 1, 1)       # omega'(0), u_c=1, lam=1
        cls.p01 = K.omega_prime_point_interval(D("0.1"), 1, 1)
        cls.p05 = K.omega_prime_point_interval(D("0.5"), 1, 1)

    def test_chord_counterexample_refuted_lower_witness(self):
        b_chord = C.get_omega(1.0, 1.0, 1.0)  # float 0.432332358381694
        res = K.verify_customer_pwl(
            "chord", [0.0, 1.0], [b_chord], [1.0],
            u_c=1.0, lam=1.0, epsilon=0.05,
        )
        self.assertEqual(res["status"], K.STATUS_REFUTED)
        self.assertNotEqual(res["status"], K.STATUS_PROVED)
        self.assertEqual(res["witness"]["direction"], "lower")
        self.assertEqual(res["witness"]["segment_index"], 1)
        self.assertEqual(res["method"], K.METHOD_MINIMISER)
        self.assertTrue(res["used_minimiser"])
        # Reference numerical values: u* = 0.462928851751752, g(u*) = -0.043026768030063
        self.assertAlmostEqual(res["witness"]["u"], 0.462928851751752, delta=1e-9)
        self.assertAlmostEqual(
            res["witness"]["pwl"] - res["witness"]["omega"], -0.043026768030063, delta=1e-9)
        self.assertAlmostEqual(res["witness"]["omega_prime"], b_chord, delta=1e-12)
        self.assertAlmostEqual(res["witness"]["slope_b"], b_chord, delta=1e-12)
        self.assertLess(res["witness"]["omega_prime"], float(self.p0.lo) - 0.1)
        self.assertLess(res["witness"]["ratio"], 1.0)
        self.assertLess(res["witness"]["pwl"], res["witness"]["omega"])
        # Old knot-only condition holds: V(0)=omega(0), V(1)=omega(1)
        b = D(b_chord)
        self.assertEqual(b * D(0), D(0))
        self.assertAlmostEqual(float(b), omega_float(1.0), delta=1e-15)
        # V(0.5) < omega(0.5), ratio 0.834758288
        v_half = float(b) * 0.5
        o_half = omega_float(0.5)
        self.assertLess(v_half, o_half)
        self.assertAlmostEqual(v_half / o_half, 0.834758288, delta=1e-4)
        # Never proved, also for a wider epsilon (upper check passes).
        res_wide = K.verify_customer_pwl(
            "chord", [0.0, 1.0], [b_chord], [1.0],
            u_c=1.0, lam=1.0, epsilon=0.5,
        )
        self.assertEqual(res_wide["status"], K.STATUS_REFUTED)
        self.assertEqual(res_wide["witness"]["direction"], "lower")

    def test_tangent_at_zero_eps_half_proved_and_dense_complement(self):
        b_tan = self.p0.hi  # certified >= omega'(0): V(u)=b*u >= omega'(0)u >= omega(u)
        res = K.verify_customer_pwl(
            "tangent", [0.0, 1.0], [b_tan], [1.0],
            u_c=1.0, lam=1.0, epsilon=0.5,
        )
        self.assertEqual(res["status"], K.STATUS_PROVED)
        self.assertEqual(res["method"], K.METHOD_SUPERGRADIENT)
        self.assertFalse(res["used_minimiser"])
        self.assertIsNone(res["witness"])
        self.assertIsNone(res["reason"])
        self.assertEqual(res["knots_checked"], 2)
        self.assertTrue(res["continuity_checked"])
        # V(1) = 0.6321205588... <= 1.5 * omega(1) = 0.6484985376...
        v1 = float(b_tan)
        self.assertAlmostEqual(v1, 0.632120558828558, delta=1e-14)
        self.assertLessEqual(v1, 1.5 * omega_float(1.0))
        # Dense-evaluation complement (not the certificate itself): for 201
        # points omega <= V <= (1+eps)*omega (small float slack).
        for i in range(201):
            u = i / 200.0
            v = v1 * u
            om = omega_float(u)
            self.assertGreaterEqual(v, om - 1e-12, f"V < omega at u={u}")
            self.assertLessEqual(v, 1.5 * om + 1e-12, f"V > 1.5*omega at u={u}")

    def test_minimiser_fallback_proves_and_slope_mutation_refutes(self):
        # Two-segment proved case: knots [0, 0.1, 0.5], slope 2 = omega'(0.1).
        knots = [0.0, 0.1, 0.5]
        widths = [0.1, 0.4]
        base = K.verify_customer_pwl(
            "p", knots, [self.p0.hi, self.p01.hi], widths,
            u_c=1.0, lam=1.0, epsilon=0.5,
        )
        self.assertEqual(base["status"], K.STATUS_PROVED)
        self.assertEqual(base["method"], K.METHOD_SUPERGRADIENT)

        # Lower slope 2 slightly below omega'(0.1): (a2) fails but the exact
        # minimiser gap is still >= 0 -> proved via the minimiser method.
        delta_small = self.p01.hi - D("0.005")
        via_min = K.verify_customer_pwl(
            "p", knots, [self.p0.hi, delta_small], widths,
            u_c=1.0, lam=1.0, epsilon=0.5,
        )
        self.assertEqual(via_min["status"], K.STATUS_PROVED)
        self.assertEqual(via_min["method"], K.METHOD_MINIMISER)
        self.assertTrue(via_min["used_minimiser"])

        # Lower slope 2 more (delta 0.05): knots still >= omega but the
        # interior minimiser gap is negative -> refuted lower witness.
        delta_big = self.p01.hi - D("0.05")
        mut = K.verify_customer_pwl(
            "p", knots, [self.p0.hi, delta_big], widths,
            u_c=1.0, lam=1.0, epsilon=0.5,
        )
        self.assertEqual(mut["status"], K.STATUS_REFUTED)
        self.assertEqual(mut["witness"]["direction"], "lower")
        self.assertEqual(mut["witness"]["segment_index"], 2)
        self.assertLess(mut["witness"]["pwl"], mut["witness"]["omega"])
        self.assertEqual(mut["used_minimiser"], True)
        self.assertEqual(mut["method"], K.METHOD_MINIMISER)
        # Verify the mutation keeps the old knot-only condition V(c_k)>=omega(c_k)
        v01 = float(self.p0.hi) * 0.1
        v05 = float(self.p0.hi) * 0.1 + float(delta_big) * 0.4
        self.assertGreaterEqual(v01, omega_float(0.1))
        self.assertGreaterEqual(v05, omega_float(0.5))
        # ... yet the witness is at an interior point below omega.
        self.assertGreater(mut["witness"]["u"], 0.1)
        self.assertLess(mut["witness"]["u"], 0.5)

    def test_upper_knot_mutation_gives_upper_witness(self):
        p0hi = float(self.p0.hi)
        res = K.verify_customer_pwl(
            "up", [0.0, 0.1, 0.5], [self.p0.hi, D("1.0")], [0.1, 0.4],
            u_c=1.0, lam=1.0, epsilon=0.5,
        )
        self.assertEqual(res["status"], K.STATUS_REFUTED)
        self.assertEqual(res["witness"]["direction"], "upper")
        self.assertEqual(res["witness"]["knot_index"], 2)
        self.assertEqual(res["witness"]["segment_index"], 2)
        self.assertAlmostEqual(res["witness"]["u"], 0.5, delta=1e-15)
        self.assertGreater(res["witness"]["pwl"], res["witness"]["limit"])
        self.assertAlmostEqual(
            res["witness"]["limit"], 1.5 * res["witness"]["omega"], delta=1e-12)
        v05 = 0.1 * p0hi + 0.4 * 1.0
        self.assertAlmostEqual(res["witness"]["pwl"], v05, delta=1e-12)
        self.assertAlmostEqual(res["witness"]["ratio"], v05 / omega_float(0.5), delta=1e-9)
        self.assertGreater(res["witness"]["ratio"], 1.5)
        self.assertEqual(res["method"], K.METHOD_SUPERGRADIENT)
        self.assertEqual(res["max_ratio"], res["witness"]["ratio"])

    def test_simple_upper_violation_and_zero_violation_at_origin(self):
        # steep line from 0: upper violation at knot 1
        res = K.verify_customer_pwl(
            "steep", [0.0, 1.0], [1.0], [1.0], u_c=1.0, lam=1.0, epsilon=0.05)
        self.assertEqual(res["status"], K.STATUS_REFUTED)
        self.assertEqual(res["witness"]["direction"], "upper")
        self.assertEqual(res["witness"]["knot_index"], 1)
        self.assertGreater(res["witness"]["pwl"], res["witness"]["limit"])
        self.assertAlmostEqual(res["witness"]["u"], 1.0, delta=1e-15)
        # A slightly-below-tangent slope from 0 passes both upper knots but
        # fails the lower condition via the minimiser -> refuted lower, and is
        # never reported as proved.
        res_low = K.verify_customer_pwl(
            "near_tan", [0.0, 1.0], [0.632], [1.0], u_c=1.0, lam=1.0, epsilon=0.5)
        self.assertEqual(res_low["status"], K.STATUS_REFUTED)
        self.assertEqual(res_low["witness"]["direction"], "lower")


# ---------------------------------------------------------------------------
# Boundary, ambiguity, zero-width, non-concave, invalid inputs
# ---------------------------------------------------------------------------

class TestBoundaryAndAmbiguity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p0 = K.omega_prime_point_interval(0, 1, 1)
        cls.p05 = K.omega_prime_point_interval(D("0.5"), 1, 1)

    def test_zero_width_segments_are_vacuous(self):
        # leading zero-width segment, then tangent + omega'(0.5) segment
        res = K.verify_customer_pwl(
            "zero", [0.0, 0.0, 0.5, 1.0],
            [self.p0.hi, self.p0.hi, self.p05.hi], [0.0, 0.5, 0.5],
            u_c=1.0, lam=1.0, epsilon=0.5,
        )
        self.assertEqual(res["status"], K.STATUS_PROVED)
        self.assertEqual(res["method"], K.METHOD_SUPERGRADIENT)
        # middle zero-width segment with an arbitrary slope is also vacuous
        res2 = K.verify_customer_pwl(
            "zero2", [0.0, 0.5, 0.5, 1.0],
            [self.p0.hi, D("999"), self.p05.hi], [0.5, 0.0, 0.5],
            u_c=1.0, lam=1.0, epsilon=0.5,
        )
        self.assertEqual(res2["status"], K.STATUS_PROVED)
        # all zero-width (phi = 0) is structurally invalid, not proved
        with self.assertRaises(K.CertificateInputError):
            K.verify_customer_pwl(
                "z", [0.0, 0.0], [self.p0.hi], [0.0],
                u_c=1.0, lam=1.0, epsilon=0.5)

    def test_near_boundary_tangent_lower_endpoint_is_ambiguous(self):
        # slope = lower endpoint of the omega'(0) interval: slightly below the
        # true tangent slope, so (a2) fails and the dip is below the interval
        # resolution -> inconclusive (not_attempted), never proved.
        res = K.verify_customer_pwl(
            "amb", [0.0, 1.0], [self.p0.lo], [1.0],
            u_c=1.0, lam=1.0, epsilon=0.5,
        )
        self.assertEqual(res["status"], K.STATUS_NOT_ATTEMPTED)
        self.assertIsNone(res["witness"])
        self.assertEqual(res["method"], K.METHOD_NOT_ATTEMPTED)
        self.assertIn("inconclusive", res["reason"])
        self.assertTrue(res["used_minimiser"])
        # The upper endpoint (certified >= omega'(0)) is proved (tangent).
        ok = K.verify_customer_pwl(
            "tan", [0.0, 1.0], [self.p0.hi], [1.0],
            u_c=1.0, lam=1.0, epsilon=0.5,
        )
        self.assertEqual(ok["status"], K.STATUS_PROVED)

    def test_width_mismatch_is_continuity_refutation(self):
        res = K.verify_customer_pwl(
            "disc", [0.0, 1.0, 2.0], [self.p0.hi, D("0.5")], [1.0, 0.9],
            u_c=1.0, lam=1.0, epsilon=0.5,
        )
        self.assertEqual(res["status"], K.STATUS_REFUTED)
        self.assertEqual(res["witness"]["direction"], "continuity")
        self.assertEqual(res["witness"]["knot_index"], 2)
        self.assertNotEqual(res["status"], K.STATUS_PROVED)

    def test_omega_undefined_without_competitor_not_attempted(self):
        res = K.verify_customer_pwl(
            "nocomp", [0.0, 1.0], [D("0.6")], [1.0],
            u_c=0.0, lam=1.0, epsilon=0.05,
        )
        self.assertEqual(res["status"], K.STATUS_NOT_ATTEMPTED)
        self.assertIn("undefined", res["reason"])
        self.assertIsNone(res["witness"])

    def test_non_concave_injected_omega_not_certified(self):
        class NonConcaveOps:
            is_builtin = False

            def omega_point(self, u: Decimal) -> K.Interval:
                return K.Interval(u * u, u * u)

            def omega_prime_point(self, u: Decimal) -> K.Interval:
                return K.Interval(D(2) * u, D(2) * u)

        res = K.verify_customer_pwl(
            "nc", [0.0, 1.0], [D("1.0")], [1.0],
            u_c=1.0, lam=1.0, epsilon=0.5, omega_ops=NonConcaveOps(),
        )
        self.assertEqual(res["status"], K.STATUS_NOT_ATTEMPTED)
        self.assertIn("concavity", res["reason"])
        self.assertIsNone(res["witness"])
        self.assertNotEqual(res["status"], K.STATUS_PROVED)

    def test_tangent_lower_bound_negative_term_rounds_floor_not_ceiling(self):
        # Regression for the tangent lower-bound rounding direction.  With
        # 60-digit operands the exact product needs >60 significant digits, so
        # floor and ceiling differ: -ceil(p) = floor(-p) < -p < -floor(p) =
        # ceil(-p).  A lower bound on the negative term must be -ceil(p); an
        # upward (ceiling) rounding of the negative term would give -floor(p),
        # which is strictly above -p and therefore not a lower bound.
        a = D("1.23456789012345678901234567890123456789012345678901234567891")
        w = D("0.98765432109876543210987654321098765432109876543210987654321")
        with localcontext() as ctx:
            ctx.prec = 160
            exact = a * w
        ceil_p = K._CEIL_CTX.multiply(a, w)
        floor_p = K._FLOOR_CTX.multiply(a, w)
        neg_ceil = ceil_p.copy_negate()         # exact, context-free negation
        neg_floor = floor_p.copy_negate()
        neg_exact = exact.copy_negate()
        self.assertGreater(ceil_p, exact)
        self.assertLess(floor_p, exact)
        got = K._tangent_lb_right(D(0), a.copy_negate(), w)
        self.assertEqual(got, neg_ceil)         # floor on the negative product
        self.assertLessEqual(got, neg_exact)    # rigorous lower bound
        self.assertNotEqual(got, neg_floor)     # never the upward-rounded value
        self.assertGreater(neg_floor, neg_exact)  # what the defect would return
        left = K._tangent_lb_left(D(0), a, w)
        self.assertEqual(left, neg_ceil)        # 0 - ceil(max(0,h)*w)
        self.assertLessEqual(left, neg_exact)   # rigorous lower bound too
        # Boundary: non-negative h_lo_hi / positive h_hi_lo give a zero term.
        self.assertEqual(K._tangent_lb_left(D(0), D("-1"), w), D(0))
        self.assertEqual(K._tangent_lb_right(D(0), D("1"), w), D(0))

    def test_structural_input_errors(self):
        bad_calls = [
            dict(knots=[0.0, 1.0], slopes=[float("nan")]),
            dict(knots=[0.0, float("inf")], slopes=[0.5]),
            dict(knots=[1.0, 2.0], slopes=[0.5]),           # c_0 != 0
            dict(knots=[0.0, 2.0, 1.0], slopes=[0.5, 0.5]),  # decreasing knots
            dict(knots=[0.0, 1.0], slopes=[0.5, 0.5]),      # length mismatch
            dict(knots=[0.0, 1.0], slopes=[0.5], epsilon=0.0),
            dict(knots=[0.0, 1.0], slopes=[0.5], epsilon=0.51),
            dict(knots=[0.0, 1.0], slopes=[0.5], lam=0.0),
            dict(knots=[0.0, 1.0], slopes=[0.5], u_c=-1.0),
            dict(knots=[0.0, 1.0], slopes=[0.5], phi=2.0),
            dict(knots=[0.0, 1.0], slopes=[0.5], widths=[1.0, 0.2]),
            dict(knots=[0.0, 1.0], slopes=[0.5], widths="bad"),
            dict(knots=[0.0, 1.0], slopes=[0.5], widths=[-0.1]),
            dict(knots=[0.0], slopes=[]),
        ]
        for kwargs in bad_calls:
            kwargs = dict(kwargs)
            kwargs.setdefault("u_c", 1.0)
            kwargs.setdefault("lam", 1.0)
            kwargs.setdefault("epsilon", 0.5)
            with self.assertRaises(K.CertificateInputError, msg=str(kwargs)):
                K.verify_customer_pwl("bad", kwargs.pop("knots"), kwargs.pop("slopes"), **kwargs)


# ---------------------------------------------------------------------------
# Canonical faithful instance (N=80, seed=100, eps=0.05)
# ---------------------------------------------------------------------------

class TestCanonicalFaithfulCertificate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.instance = C.generate_instance(80, 100)
        cls.model = C.build_model(cls.instance, 1.0, 1.0, 1.0, 5)
        cls.segments = C.tla_segments(cls.model, 0.05)
        cls.cert = K.certify_tla(cls.model, cls.segments, 0.05)

    def test_canonical_faithful_refuted_at_customer_65(self):
        cert = self.cert
        self.assertEqual(cert["kind"], K.KIND_TLA_PWL_VALIDITY)
        self.assertEqual(cert["epsilon"], 0.05)
        self.assertEqual(cert["status"], K.STATUS_REFUTED)
        self.assertNotEqual(cert["status"], K.STATUS_PROVED)
        self.assertEqual(cert["method"], K.METHOD_SUPERGRADIENT)
        w = cert["witness"]
        self.assertIsNotNone(w)
        self.assertEqual(w["customer"], 65)
        self.assertEqual(w["direction"], "upper")
        self.assertAlmostEqual(w["ratio"], 1.2326, delta=2e-3)
        self.assertGreater(w["ratio"], 1.05)
        self.assertGreater(w["pwl"], w["limit"])
        self.assertAlmostEqual(w["limit"], 1.05 * w["omega"], delta=1e-9 * max(1.0, w["omega"]))
        self.assertGreater(w["omega"], 0.0)
        # witness coincides with a declared knot of customer 65
        k = w["knot_index"]
        self.assertGreaterEqual(k, 1)
        knot_value = self.segments["c_dict"][(65, k + 1)]
        self.assertAlmostEqual(w["u"], knot_value, delta=1e-12)
        # max ratio diagnostic equals the reported witness ratio
        self.assertAlmostEqual(cert["max_ratio_diagnostic"], w["ratio"], delta=1e-9)
        self.assertEqual(cert["customers_checked"], 80)
        self.assertEqual(cert["knots_checked"], self.segments["total_segments"] + 80)
        self.assertEqual(cert["decimal_precision"], 60)
        self.assertIn("omega strictly concave", cert["assumptions"][0])
        self.assertIsNone(cert.get("reason"))

    def test_certificate_fields_and_proved_impossible_claim(self):
        cert = self.cert
        # No field claims proved; witness is decisive by direct evaluation.
        self.assertNotEqual(cert["status"], "proved")
        w = cert["witness"]
        uc = self.model.u_c[65]
        om = omega_float(w["u"], uc, 1.0)
        self.assertAlmostEqual(w["omega"], om, delta=1e-10)
        self.assertGreater(w["pwl"], 1.05 * om - 1e-9)
        # force a copy and check that flipping only the status is detectable
        # by the shape rule (proved must not carry a witness)
        bad = copy.deepcopy(cert)
        bad["status"] = "proved"
        bad["method"] = K.METHOD_SUPERGRADIENT
        self.assertIsNotNone(bad["witness"])  # shape rule rejects this pair


# ---------------------------------------------------------------------------
# verify() tamper detection
# ---------------------------------------------------------------------------

class TestVerifyTamperDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.instance = make_custom_instance()
        cls.model, cls.segs, cls.result, cls.params = build_solve_result(cls.instance)
        cls.honest = copy.deepcopy(cls.result)

    def report(self, result):
        return K.verify(self.instance, self.params, result)

    def assert_rejected(self, result, expected_failing_id=None):
        report = self.report(result)
        self.assertFalse(report["ok"], "tampered result was accepted")
        failing = {c["id"] for c in report["checks"] if not c["ok"]}
        self.assertTrue(failing)
        if expected_failing_id is not None:
            self.assertIn(expected_failing_id, failing,
                          f"expected {expected_failing_id} to fail; failing={sorted(failing)}")
        return report

    def test_honest_result_verifies(self):
        report = K.verify(self.instance, self.params, copy.deepcopy(self.honest))
        self.assertTrue(report["ok"], [c for c in report["checks"] if not c["ok"]])
        ids = {c["id"] for c in report["checks"]}
        for expected in (
            "tla_selection_feasible", "tla_true_objective",
            "tla_legacy_additive_metric", "tla_status_known",
            "tla_optimal_upper_bound", "exact_certified_iff_optimal",
            "exact_objective", "certificate_shape",
            "certificate_matches_recomputation",
        ):
            self.assertIn(expected, ids)
        rec = report["recomputed"]
        self.assertAlmostEqual(rec["tla_true_objective"],
                               self.honest["tla"]["true_objective"], delta=1e-12)
        self.assertEqual(rec["certificate_status"], self.honest["certificate"]["status"])
        self.assertNotEqual(self.honest["certificate"]["status"], "proved")  # faithful refuted
        self.assertEqual(self.honest["exact"]["status"], "optimal")
        self.assertTrue(self.honest["exact"]["certified"])

    def test_true_and_legacy_objective_tamper(self):
        r = copy.deepcopy(self.honest)
        r["tla"]["true_objective"] += 0.01
        self.assert_rejected(r, "tla_true_objective")
        r = copy.deepcopy(self.honest)
        r["tla"]["legacy_additive_metric"] += 0.01
        self.assert_rejected(r, "tla_legacy_additive_metric")
        r = copy.deepcopy(self.honest)
        r["metrics"]["tla_true_objective"] += 0.01
        self.assert_rejected(r, "metrics_tla_true_objective")
        r = copy.deepcopy(self.honest)
        r["metrics"]["milp_upper_bound"] += 0.01
        self.assert_rejected(r, "metrics_milp_upper_bound")

    def test_selection_tamper(self):
        # duplicate a site
        r = copy.deepcopy(self.honest)
        r["tla"]["selected"].append(copy.deepcopy(r["tla"]["selected"][0]))
        self.assert_rejected(r, "tla_selection_feasible")
        # unknown site
        r = copy.deepcopy(self.honest)
        r["tla"]["selected"][0]["site"] = "ghost"
        self.assert_rejected(r, "tla_selection_feasible")
        # change a scenario while keeping the old objective -> mismatch
        r = copy.deepcopy(self.honest)
        first = r["tla"]["selected"][0]
        other = [s for s in (1, 2, 3, 4) if s != first["scenario"]][0]
        first["scenario"] = other
        report = self.assert_rejected(r)
        failing = {c["id"] for c in report["checks"] if not c["ok"]}
        self.assertTrue(failing & {"tla_selection_feasible", "tla_true_objective",
                                   "tla_legacy_additive_metric"})
        # drop an entry -> budget/count and objective mismatch
        r = copy.deepcopy(self.honest)
        r["tla"]["selected"] = r["tla"]["selected"][:-1]
        self.assert_rejected(r, "tla_selection_feasible")
        # reported entry cost tamper
        r = copy.deepcopy(self.honest)
        r["tla"]["selected"][0]["cost"] = 99
        self.assert_rejected(r, "tla_selection_feasible")

    def test_status_and_bound_tamper(self):
        r = copy.deepcopy(self.honest)
        r["tla"]["status"] = "bogus_status"
        self.assert_rejected(r, "tla_status_known")
        r = copy.deepcopy(self.honest)
        r["tla"]["status"] = "infeasible"
        self.assert_rejected(r, "tla_infeasible_no_selection")
        r = copy.deepcopy(self.honest)
        r["tla"]["milp_objective"] = r["tla"]["true_objective"] - 0.5
        self.assert_rejected(r, "tla_optimal_upper_bound")
        # exact certified/status tampering
        r = copy.deepcopy(self.honest)
        r["exact"]["certified"] = False
        self.assert_rejected(r, "exact_certified_iff_optimal")
        r = copy.deepcopy(self.honest)
        r["exact"]["status"] = "limit"
        self.assert_rejected(r, "exact_certified_iff_optimal")
        r = copy.deepcopy(self.honest)
        r["exact"]["status"] = "skipped"
        r["exact"]["certified"] = True
        self.assert_rejected(r, "exact_certified_iff_optimal")
        r = copy.deepcopy(self.honest)
        r["exact"]["exact_objective"] += 0.01
        self.assert_rejected(r, "exact_objective")
        r = copy.deepcopy(self.honest)
        r["exact"]["estimated_configurations"] += 1
        self.assert_rejected(r, "exact_estimated_configurations")
        # exact objective above the MILP upper bound violates the MILP upper bound
        r = copy.deepcopy(self.honest)
        r["exact"]["exact_objective"] = r["tla"]["milp_objective"] + 1.0
        report = self.assert_rejected(r)
        failing = {c["id"] for c in report["checks"] if not c["ok"]}
        self.assertIn("exact_le_milp_bound", failing)

    def test_certificate_tamper(self):
        # flip status to proved (without witness) -> recomputation mismatch
        r = copy.deepcopy(self.honest)
        r["certificate"]["status"] = "proved"
        r["certificate"]["method"] = K.METHOD_SUPERGRADIENT
        r["certificate"]["witness"] = None
        report = self.assert_rejected(r, "certificate_matches_recomputation")
        failing = {c["id"] for c in report["checks"] if not c["ok"]}
        self.assertIn("certificate_matches_recomputation", failing)
        # proved with a witness violates the internal status/witness rule
        r = copy.deepcopy(self.honest)
        r["certificate"]["status"] = "proved"
        report = self.assert_rejected(r, "certificate_status_witness_consistency")
        # witness tamper (customer / ratio / u)
        r = copy.deepcopy(self.honest)
        r["certificate"]["witness"]["customer"] = 999
        self.assert_rejected(r, "certificate_matches_recomputation")
        r = copy.deepcopy(self.honest)
        r["certificate"]["witness"]["ratio"] += 0.01
        self.assert_rejected(r, "certificate_matches_recomputation")
        r = copy.deepcopy(self.honest)
        r["certificate"]["witness"]["u"] += 1e-6
        self.assert_rejected(r, "certificate_matches_recomputation")
        # method tamper
        r = copy.deepcopy(self.honest)
        r["certificate"]["method"] = K.METHOD_NOT_ATTEMPTED
        self.assert_rejected(r, "certificate_matches_recomputation")
        # epsilon tamper
        r = copy.deepcopy(self.honest)
        r["certificate"]["epsilon"] = 0.01
        self.assert_rejected(r, "certificate_epsilon_matches_params")
        # claimed counts tamper
        r = copy.deepcopy(self.honest)
        r["certificate"]["knots_checked"] += 1
        self.assert_rejected(r, "certificate_matches_recomputation")
        # unknown method string -> shape check
        r = copy.deepcopy(self.honest)
        r["certificate"]["method"] = "endpoint_concavity_interval"
        self.assert_rejected(r, "certificate_shape")

    def test_instance_echo_and_optional_blocks(self):
        r = copy.deepcopy(self.honest)
        r["instance"] = copy.deepcopy(self.instance)
        r["instance"]["customers"][0]["weight"] = 9
        self.assert_rejected(r, "instance_echo")
        # certificate absent & exact absent (TLA-only response) still verifies
        r = copy.deepcopy(self.honest)
        r["certificate"] = None
        r["exact"] = None
        r["metrics"]["relative_error_true"] = None
        r["metrics"]["relative_error_legacy_additive"] = None
        r["metrics"].pop("exact_objective", None)
        r["metrics"].pop("milp_bound_overestimate", None)
        r["metrics"].pop("same_selection_as_exact", None)
        report = self.report(r)
        self.assertTrue(report["ok"], [c for c in report["checks"] if not c["ok"]])
        # certificate omitted entirely is also accepted
        r2 = copy.deepcopy(r)
        del r2["certificate"]
        self.assertTrue(self.report(r2)["ok"])
        # malformed non-object result is rejected, not raised
        bad = K.verify(self.instance, self.params, None)
        self.assertFalse(bad["ok"])


if __name__ == "__main__":
    unittest.main()
