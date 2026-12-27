"""Corrected sound segment-level TLA certificate verifier.

Implements the corrected segment-level bound check described in section
2.5 (the earlier knot-only lower-bound certificate was false: chord
counterexample).  Standard library only (``decimal`` + ``math``).

Mathematical contract
---------------------
For customer ``i`` let ``omega_i(u) = (1 - exp(-lam*(u + u_c))) * u/(u + u_c)``
for ``u >= 0`` (``omega_i(0) = 0``; undefined at ``u = 0`` only when
``u_c = 0``).  ``omega_i`` is strictly concave on ``[0, inf)`` (Lemma 1:
``omega'' < 0`` for ``lam > 0, u_c > 0``) and ``omega_i'`` is strictly
decreasing.  Let the candidate PWL ``V_i`` be continuous on ``[0, phi]``,
affine on every segment ``[c_{k-1}, c_k]`` with slope ``b_k`` (derived from
the declared knots; zero-width segments are vacuous).

* Lower bound (sufficient segment-level condition): if for every
  non-degenerate segment ``[c_{k-1}, c_k]``
  (a1) ``V_i(c_{k-1}) >= omega_i(c_{k-1})`` and
  (a2) ``b_k >= omega_i'(c_{k-1})``,
  then ``V_i(u) >= omega_i(u)`` on ``[0, phi]`` (supergradient inequality of
  the concave differentiable ``omega_i``).  When (a2) fails, the *exact*
  segment test minimises the strictly convex ``g(u) = V_i(u) - omega_i(u)``
  on the segment: at ``c_{k-1}`` if ``b_k >= omega_i'(c_{k-1})``, at
  ``c_k`` if ``b_k <= omega_i'(c_k)``, otherwise at the unique ``u*`` with
  ``omega_i'(u*) = b_k`` (interval bisection, <= 120 iterations / width
  <= 1e-20) with a certified tangent lower bound on ``g(u*)``.
* Upper bound (knot check, necessary and sufficient): ``V_i(u) <=
  (1+eps) * omega_i(u)`` on ``[0, phi]`` iff ``V_i(c_k) <=
  (1+eps)*omega_i(c_k)`` at every knot (``(1+eps)*omega_i - V_i`` is concave
  on each segment).

Interval arithmetic
-------------------
All evaluations use :class:`decimal.Decimal` at precision 60 with *outward
rounding* (``ROUND_FLOOR`` for lower bounds, ``ROUND_CEILING`` for upper
bounds).  Addition, subtraction, multiplication and division are directed
per operation; ``exp`` is evaluated with directed rounding in both
directions and then widened by one ulp on each side (``next_minus`` /
``next_plus`` in the prec-60 contexts).  Input floats are converted with
``Decimal(float)`` (exact binary value); epsilon is enclosed between its
short decimal spelling and its exact binary float value.  A candidate knot
list ``c`` and optional widths ``a`` must agree within the documented float
rounding bound ``2**-50 * max(1, |width|)`` (the faithful TLA widths are
floats of knot differences); a larger mismatch is a continuity/affine
structure failure and is reported as ``refuted`` with a continuity witness.

Status rules
---------------------
* ``proved`` only if, for every customer, the knot upper check and the
  segment-level lower condition (a1+a2 or the exact minimiser test) pass.
* ``refuted`` only with a witness exhibiting a point where the bound is
  violated: ``V(u) < omega(u)`` (direction ``"lower"``) or
  ``V(c_k) > (1+eps)*omega(c_k)`` (direction ``"upper"``); a discontinuous /
  inconsistent candidate yields a ``"continuity"`` witness.  A knot-only
  check ``V(c_k) >= omega(c_k)`` never certifies the lower bound.
* ``not_attempted`` otherwise (inconclusive interval / bisection, omega
  undefined, or a failed concavity precondition for an injected omega).
* Failure of (a2) alone is neither ``proved`` nor by itself a refutation.

Verification order: continuity, then the upper knot check for every knot,
then the lower segment check.  A decisive upper witness refutes immediately
(so the canonical faithful port reports the documented customer-65 upper
witness ratio ~1.2326 at eps=0.05), then lower checks run only when the
upper check does not refute.

Callable API
--------------------------------------------------------
* ``certify_tla(model, segments, epsilon)`` -> certificate dict
  (``cfldp.certificate.v1`` shape from ``module_contracts.md`` section 2.3:
  ``kind, variant, epsilon, status, reason?, customers_checked,
  knots_checked, max_ratio_diagnostic, witness, method, assumptions`` plus
  ``decimal_precision`` / bisection settings).
* ``verify_customer_pwl(customer_id, knots, slopes, widths=None, *, u_c, lam,
  epsilon, phi=None, omega_ops=None)`` -> per-customer verdict dict (same
  status/witness/method vocabulary).
* ``verify(instance, params, result)`` -> ``{"ok": bool, "checks": [...],
  "recomputed": {...}}`` tamper detection for a ``cfldp.solve_response.v1``
  result: recomputes the true/legacy objective and feasibility from the
  instance + selection, checks exact-certification / status / metrics
  consistency, and (by default) recomputes the TLA certificate from the
  instance + params and rejects any mismatch (objective, selection,
  status/certified, certificate status or witness).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import (
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_EVEN,
)
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import cfldp as C

#: Decimal working precision for every outward-rounded interval operation.
DECIMAL_PRECISION = 60
#: Exact-minimiser bisection limits (contract: <= 120 iterations / width <= 1e-20).
BISECTION_MAX_ITERATIONS = 120
BISECTION_WIDTH_TOL = Decimal("1e-20")
#: Float-rounding tolerance for optional declared widths vs knot differences.
CANDIDATE_WIDTH_REL_TOL = Decimal(2) ** -50

CERT_SCHEMA = "cfldp.certificate.v1"
KIND_TLA_PWL_VALIDITY = "tla_pwl_validity"
VARIANT_FAITHFUL = "faithful"

METHOD_SUPERGRADIENT = "segment_supergradient_and_knot_upper_interval"
METHOD_MINIMISER = "segment_minimiser_and_knot_upper_interval"
METHOD_NOT_ATTEMPTED = "not_attempted"

STATUS_PROVED = "proved"
STATUS_REFUTED = "refuted"
STATUS_NOT_ATTEMPTED = "not_attempted"

ASSUMPTIONS = [
    "omega strictly concave on [0, inf) (Lemma 1)",
    "V continuous and affine on each segment",
]

_FLOOR_CTX = Context(prec=DECIMAL_PRECISION, rounding=ROUND_FLOOR)
_CEIL_CTX = Context(prec=DECIMAL_PRECISION, rounding=ROUND_CEILING)
_NEAR_CTX = Context(prec=DECIMAL_PRECISION, rounding=ROUND_HALF_EVEN)

_ZERO = Decimal(0)
_ONE = Decimal(1)
_TWO = Decimal(2)


class CertificateInputError(ValueError):
    """Raised for structurally invalid verifier input (not a refutation)."""


class OmegaUndefinedError(CertificateInputError):
    """omega (or omega') is undefined at u = 0 when u_c = 0."""


# ---------------------------------------------------------------------------
# Outward-rounded Decimal intervals (precision 60)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Interval:
    """Closed real interval ``[lo, hi]`` with Decimal endpoints."""

    lo: Decimal
    hi: Decimal

    def __post_init__(self) -> None:
        if not (self.lo.is_finite() and self.hi.is_finite()):
            raise CertificateInputError("non-finite interval endpoint")
        if self.lo > self.hi:
            raise CertificateInputError(f"empty interval [{self.lo}, {self.hi}]")

    def mid(self) -> Decimal:
        return _NEAR_CTX.divide(_NEAR_CTX.add(self.lo, self.hi), _TWO)

    def width(self) -> Decimal:
        return _CEIL_CTX.subtract(self.hi, self.lo)


def _dec(value: Any) -> Decimal:
    """Convert an int/float/Decimal to an exact finite Decimal."""
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise CertificateInputError(f"non-finite Decimal input: {value!r}")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CertificateInputError(f"expected a finite number, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise CertificateInputError(f"non-finite float input: {value!r}")
    return Decimal(value)


def _pt(value: Decimal) -> Interval:
    return Interval(value, value)


def iv_add(a: Interval, b: Interval) -> Interval:
    return Interval(_FLOOR_CTX.add(a.lo, b.lo), _CEIL_CTX.add(a.hi, b.hi))


def iv_sub(a: Interval, b: Interval) -> Interval:
    return Interval(_FLOOR_CTX.subtract(a.lo, b.hi), _CEIL_CTX.subtract(a.hi, b.lo))


def iv_mul(a: Interval, b: Interval) -> Interval:
    xs = (a.lo, a.hi)
    ys = (b.lo, b.hi)
    lo = min(_FLOOR_CTX.multiply(x, y) for x in xs for y in ys)
    hi = max(_CEIL_CTX.multiply(x, y) for x in xs for y in ys)
    return Interval(lo, hi)


def iv_div(a: Interval, b: Interval) -> Interval:
    if b.lo <= 0 <= b.hi:
        raise CertificateInputError("interval division by an interval containing 0")
    xs = (a.lo, a.hi)
    ys = (b.lo, b.hi)
    lo = min(_FLOOR_CTX.divide(x, y) for x in xs for y in ys)
    hi = max(_CEIL_CTX.divide(x, y) for x in xs for y in ys)
    return Interval(lo, hi)


def iv_exp(x: Interval) -> Interval:
    """Directed ``exp`` enclosure widened by one precision-60 ulp each side."""
    try:
        lo_raw = _FLOOR_CTX.exp(x.lo)
        hi_raw = _CEIL_CTX.exp(x.hi)
    except (InvalidOperation, Overflow, DivisionByZero) as exc:  # pragma: no cover
        raise CertificateInputError(f"exp evaluation failed: {exc}") from exc
    lo = lo_raw.next_minus(_FLOOR_CTX) if lo_raw != 0 else _ZERO
    hi = hi_raw.next_plus(_CEIL_CTX)
    if x.hi <= 0 and hi > _ONE:
        hi = _ONE  # exp(t) <= 1 for t <= 0; avoids one-ulp overshoot at 0
    return Interval(lo, hi)


def _epsilon_bounds(epsilon: Any) -> Interval:
    """Enclose epsilon (strictly positive, <= 0.5) from the conservative side."""
    if isinstance(epsilon, Decimal):
        if not epsilon.is_finite() or epsilon <= 0 or epsilon > Decimal("0.5"):
            raise CertificateInputError("epsilon must satisfy 0 < epsilon <= 0.5")
        return Interval(epsilon, epsilon)
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise CertificateInputError("epsilon must be a finite number")
    if not math.isfinite(float(epsilon)) or not (0.0 < float(epsilon) <= 0.5):
        raise CertificateInputError("epsilon must satisfy 0 < epsilon <= 0.5")
    exact = Decimal(float(epsilon))
    short = Decimal(repr(float(epsilon)))
    return Interval(min(exact, short), max(exact, short))


def _tangent_lb_left(g_lo: Decimal, h_lo_hi: Decimal, w: Decimal) -> Decimal:
    """Lower bound of ``g(lo) - max(0, h(lo)) * w`` for ``w >= 0``.

    ``g(lo) >= g_lo`` and ``0 <= h(lo) <= h_lo_hi``.  The positive product is
    subtracted, so it must be rounded *up* (ceiling) before the downward
    (floor) subtraction.
    """
    return _FLOOR_CTX.subtract(g_lo, _CEIL_CTX.multiply(max(_ZERO, h_lo_hi), w))


def _tangent_lb_right(g_hi: Decimal, h_hi_lo: Decimal, w: Decimal) -> Decimal:
    """Lower bound of ``g(hi) + min(0, h(hi)) * w`` for ``w >= 0``.

    ``h(hi) <= 0`` and ``h(hi) >= h_hi_lo``; the product ``min(0, h(hi)) * w``
    is ``<= 0``, so a lower bound requires rounding *down* (floor), never an
    upward rounding of the negative term.  Using the exact identity
    ``floor(-a) = -ceil(a)`` (``a >= 0``) the term is computed as
    ``-ceil(max(0, -h_hi_lo) * w)``: ceiling on a non-negative magnitude, then
    negated.  Equivalent to ``_FLOOR_CTX.multiply(min(_ZERO, h_hi_lo), w)``.
    """
    # copy_negate() is exact and context-free; unary minus would round a
    # 60-digit bound to the ambient (default prec-28) decimal context.
    mag = max(_ZERO, h_hi_lo.copy_negate())
    return _FLOOR_CTX.subtract(g_hi, _CEIL_CTX.multiply(mag, w))


# ---------------------------------------------------------------------------
# Decimal omega / omega' enclosures
# ---------------------------------------------------------------------------

def _hull_points(fn, a: Decimal, b: Decimal) -> Interval:
    """Union enclosure of point evaluations over [a, b] for monotone fn."""
    ia = fn(a)
    ib = fn(b)
    return Interval(min(ia.lo, ib.lo), max(ia.hi, ib.hi))


def omega_point_interval(u: Any, u_c: Any, lam: Any) -> Interval:
    """Outward-rounded enclosure of omega(u) at a point u >= 0."""
    ud = _dec(u)
    uc = _dec(u_c)
    ld = _dec(lam)
    if ld <= 0:
        raise CertificateInputError("lambda must be > 0")
    if uc < 0:
        raise CertificateInputError("u_c must be >= 0")
    if ud < 0:
        raise CertificateInputError("omega requires u >= 0")
    if ud == 0:
        if uc == 0:
            raise OmegaUndefinedError("omega undefined at u=0 when u_c=0")
        return Interval(_ZERO, _ZERO)
    t = iv_add(_pt(ud), _pt(uc))
    if t.lo <= 0:
        raise CertificateInputError("u + u_c must be > 0")
    e = iv_exp(iv_mul(_pt(-ld), t))
    g = iv_sub(_pt(_ONE), e)
    ratio = iv_div(_pt(ud), t)
    return iv_mul(g, ratio)


def omega_interval(u_iv: Interval, u_c: Any, lam: Any) -> Interval:
    """Enclosure of omega over an interval (omega is increasing on u >= 0)."""
    lo_res = omega_point_interval(u_iv.lo, u_c, lam).lo
    hi_res = omega_point_interval(u_iv.hi, u_c, lam).hi
    return Interval(lo_res, hi_res)


def omega_prime_point_interval(u: Any, u_c: Any, lam: Any) -> Interval:
    """Outward-rounded enclosure of omega'(u), u >= 0.

    omega'(u) = lam*exp(-lam*t)*(u/t) + (1 - exp(-lam*t))*u_c/t^2, t = u+u_c;
    at u = 0 (u_c > 0) this equals (1 - exp(-lam*u_c))/u_c.
    """
    ud = _dec(u)
    uc = _dec(u_c)
    ld = _dec(lam)
    if ld <= 0:
        raise CertificateInputError("lambda must be > 0")
    if uc < 0:
        raise CertificateInputError("u_c must be >= 0")
    if ud < 0:
        raise CertificateInputError("omega' requires u >= 0")
    if ud == 0:
        if uc == 0:
            raise OmegaUndefinedError("omega' undefined at u=0 when u_c=0")
        e0 = iv_exp(iv_mul(_pt(-ld), _pt(uc)))
        return iv_div(iv_sub(_pt(_ONE), e0), _pt(uc))
    t = iv_add(_pt(ud), _pt(uc))
    if t.lo <= 0:
        raise CertificateInputError("u + u_c must be > 0")
    e = iv_exp(iv_mul(_pt(-ld), t))
    g = iv_sub(_pt(_ONE), e)
    gd = iv_mul(_pt(ld), e)                       # lam*exp(-lam*t)
    term1 = iv_mul(gd, iv_div(_pt(ud), t))        # lam*exp(-lam*t)*u/t
    term2 = iv_div(iv_mul(g, _pt(uc)), iv_mul(t, t))
    return iv_add(term1, term2)


def omega_prime_interval(u_iv: Interval, u_c: Any, lam: Any) -> Interval:
    """Enclosure of omega' over an interval (omega' is strictly decreasing)."""
    lo_res = omega_prime_point_interval(u_iv.hi, u_c, lam).lo
    hi_res = omega_prime_point_interval(u_iv.lo, u_c, lam).hi
    return Interval(lo_res, hi_res)


class BuiltinOmegaOps:
    """Point-interval evaluators for the built-in omega (Lemma 1 concavity)."""

    is_builtin = True

    def __init__(self, u_c: Decimal, lam: Decimal):
        self.u_c = u_c
        self.lam = lam

    def omega_point(self, u: Decimal) -> Interval:
        return omega_point_interval(u, self.u_c, self.lam)

    def omega_prime_point(self, u: Decimal) -> Interval:
        return omega_prime_point_interval(u, self.u_c, self.lam)


def _concavity_precondition(omega_ops: Any, phi: Decimal) -> Tuple[bool, str]:
    """Advisory precondition guard for *injected* (non-built-in) omega ops.

    The built-in omega is strictly concave by Lemma 1 (analytic), so no grid
    check runs for it.  For an injected function the supergradient argument
    requires concavity; a numeric midpoint-convexity check on a fixed grid is
    used only to refuse obviously non-concave functions (status
    ``not_attempted``), never as a certificate.
    """
    if getattr(omega_ops, "is_builtin", False):
        return True, ""
    if phi <= 0:
        return True, ""
    grid = [_NEAR_CTX.divide(_NEAR_CTX.multiply(phi, Decimal(i)), Decimal(8)) for i in range(9)]
    for a, b in zip(grid, grid[1:]):
        if b <= 0:
            continue
        m = _NEAR_CTX.divide(_NEAR_CTX.add(a, b), _TWO)
        try:
            oa = omega_ops.omega_point(a)
            ob = omega_ops.omega_point(b)
            om = omega_ops.omega_point(m)
        except OmegaUndefinedError:
            return False, "injected omega undefined on the concavity sanity grid"
        chord = _CEIL_CTX.divide(_CEIL_CTX.add(oa.lo, ob.lo), _TWO)
        if om.hi < chord:
            return False, (
                "concavity precondition not met: injected omega(midpoint)="
                f"{float(om.hi):.6g} < chord={float(chord):.6g} at u={float(m):.6g} "
                "(advisory numeric check; Lemma 1 covers only the built-in omega)"
            )
    return True, ""


# ---------------------------------------------------------------------------
# Witness construction
# ---------------------------------------------------------------------------

def _mid_float(iv: Interval) -> float:
    return float(iv.mid())


def _ratio_float(pwl: Interval, omega: Interval) -> Optional[float]:
    om = omega.mid()
    if om <= 0:
        return None
    return float(_NEAR_CTX.divide(pwl.mid(), om))


def _make_witness(
    customer_id: Any,
    direction: str,
    u: Decimal,
    pwl: Interval,
    omega: Interval,
    limit: Interval,
    *,
    segment_index: Optional[int] = None,
    knot_index: Optional[int] = None,
    omega_prime: Optional[Interval] = None,
    slope_b: Optional[Interval] = None,
    detail: Optional[str] = None,
) -> Dict[str, Any]:
    witness: Dict[str, Any] = {
        "customer": customer_id,
        "direction": direction,
        "u": float(u),
        "pwl": _mid_float(pwl),
        "omega": _mid_float(omega),
        "limit": _mid_float(limit),
        "ratio": _ratio_float(pwl, omega),
    }
    if segment_index is not None:
        witness["segment_index"] = int(segment_index)
    if knot_index is not None:
        witness["knot_index"] = int(knot_index)
    if omega_prime is not None:
        witness["omega_prime"] = _mid_float(omega_prime)
    if slope_b is not None:
        witness["slope_b"] = _mid_float(slope_b)
    if detail is not None:
        witness["detail"] = detail
    return witness


# ---------------------------------------------------------------------------
# Per-customer verifier
# ---------------------------------------------------------------------------

def verify_customer_pwl(
    customer_id: Any,
    knots: Sequence[Any],
    slopes: Sequence[Any],
    widths: Optional[Sequence[Any]] = None,
    *,
    u_c: Any,
    lam: Any,
    epsilon: Any,
    phi: Any = None,
    omega_ops: Any = None,
    max_bisection_iterations: int = BISECTION_MAX_ITERATIONS,
    width_tolerance: Decimal = BISECTION_WIDTH_TOL,
    check_lower: bool = True,
) -> Dict[str, Any]:
    """Verify one customer's PWL V against omega on [0, c_L] (see module doc).

    ``check_lower=False`` runs only the continuity + upper-knot phase and
    reports status ``proved`` when the upper check passed (internal two-phase
    helper used by :func:`certify_tla` to find the worst upper witness across
    all customers before running lower segment checks).
    """
    if omega_ops is None:
        omega_ops = BuiltinOmegaOps(_dec(u_c), _dec(lam))
    else:
        # keep validated Decimal copies of u_c / lam for the built-in helpers
        _dec(u_c)
        _dec(lam)
    eps_iv = _epsilon_bounds(epsilon)
    one_plus_eps_iv = iv_add(_pt(_ONE), eps_iv)

    if not isinstance(knots, (list, tuple)) or len(knots) < 2:
        raise CertificateInputError("knots must be a list of at least two values")
    if not isinstance(slopes, (list, tuple)):
        raise CertificateInputError("slopes must be a list")
    c = [_dec(v) for v in knots]
    b = [_dec(v) for v in slopes]
    L = len(b)
    if len(c) != L + 1:
        raise CertificateInputError(
            f"expected {L + 1} knots for {L} slopes, got {len(c)}"
        )
    if c[0] != 0:
        raise CertificateInputError("first knot c_0 must be 0")
    if c[-1] <= 0:
        raise CertificateInputError("last knot c_L must be > 0")
    for k in range(1, L + 1):
        if c[k] < c[k - 1]:
            raise CertificateInputError(
                f"knots must be non-decreasing (c[{k - 1}]={c[k - 1]} > c[{k}]={c[k]})"
            )
    if phi is not None:
        phid = _dec(phi)
        if abs(phid - c[-1]) > Decimal("1e-9") * max(_ONE, abs(phid)):
            raise CertificateInputError(
                f"phi={phi!r} does not match the last knot c_L={c[-1]}"
            )
    if max_bisection_iterations < 1:
        raise CertificateInputError("max_bisection_iterations must be >= 1")

    base_result: Dict[str, Any] = {
        "customer": customer_id,
        "status": STATUS_NOT_ATTEMPTED,
        "reason": None,
        "witness": None,
        "method": METHOD_NOT_ATTEMPTED,
        "segments_checked": L,
        "knots_checked": 0,
        "used_minimiser": False,
        "max_ratio": None,
        "continuity_checked": False,
    }

    # Widths: declared a_k (must agree with knot differences within float
    # rounding) or derived exactly from the declared knots.
    gaps = [iv_sub(_pt(c[k + 1]), _pt(c[k])) for k in range(L)]
    if widths is not None:
        if not isinstance(widths, (list, tuple)) or len(widths) != L:
            raise CertificateInputError(f"widths must have {L} values")
        for k in range(L):
            w = _dec(widths[k])
            if w < 0:
                raise CertificateInputError(f"width a[{k}] must be >= 0")
            gap = _NEAR_CTX.subtract(c[k + 1], c[k])
            tol = CANDIDATE_WIDTH_REL_TOL * max(_ONE, abs(gap))
            if abs(w - gap) > tol:
                return {
                    **base_result,
                    "status": STATUS_REFUTED,
                    "method": METHOD_SUPERGRADIENT,
                    "continuity_checked": True,
                    "witness": {
                        "customer": customer_id,
                        "direction": "continuity",
                        "knot_index": k + 1,
                        "segment_index": k + 1,
                        "u": float(c[k + 1]),
                        "declared_width": float(w),
                        "knot_gap": float(gap),
                        "tolerance": float(tol),
                        "detail": (
                            f"declared width a_{k + 1}={float(w)!r} disagrees with "
                            f"knot gap {float(gap)!r} beyond float tolerance"
                        ),
                    },
                    "reason": "width/knot continuity mismatch",
                }

    # V at knots from the left (cumulative) and from the right (total minus suffix).
    v_left: List[Interval] = [_pt(_ZERO)]
    for k in range(L):
        v_left.append(iv_add(v_left[k], iv_mul(_pt(b[k]), gaps[k])))
    total = v_left[L]
    suffix = _pt(_ZERO)
    v_right: List[Interval] = [None] * (L + 1)  # type: ignore[list-item]
    v_right[L] = total
    for k in range(L - 1, -1, -1):
        suffix = iv_add(suffix, iv_mul(_pt(b[k]), gaps[k]))
        v_right[k] = iv_sub(total, suffix)
    for k in range(L + 1):
        left = v_left[k]
        right = v_right[k]
        if left.lo > right.hi or right.lo > left.hi:
            return {
                **base_result,
                "status": STATUS_REFUTED,
                "method": METHOD_SUPERGRADIENT,
                "continuity_checked": True,
                "witness": {
                    "customer": customer_id,
                    "direction": "continuity",
                    "knot_index": k,
                    "u": float(c[k]),
                    "pwl_left": [float(left.lo), float(left.hi)],
                    "pwl_right": [float(right.lo), float(right.hi)],
                    "detail": (
                        f"V(c_{k}) computed from the left and from the right "
                        "has disjoint outward-rounded enclosures"
                    ),
                },
                "reason": "continuity check failed at knot enclosures",
            }
    base_result["continuity_checked"] = True

    # Advisory concavity precondition for injected omega ops (never for builtin).
    conc_ok, conc_detail = _concavity_precondition(omega_ops, c[-1])
    if not conc_ok:
        return {**base_result, "reason": conc_detail}

    knots_checked = 0
    max_ratio: Optional[Decimal] = None

    def note_ratio(pwl: Interval, om: Interval) -> None:
        nonlocal max_ratio
        om_mid = om.mid()
        if om_mid <= 0:
            return
        r = _NEAR_CTX.divide(pwl.mid(), om_mid)
        if max_ratio is None or r > max_ratio:
            max_ratio = r

    # ------------------------------------------------------------------
    # 1. Upper knot check: V(c_k) <= (1+eps)*omega(c_k) for every knot.
    #    All knots are scanned; the decisive upper witness with the largest
    #    V/omega ratio (diagnostic) is reported.
    # ------------------------------------------------------------------
    inconclusive: List[str] = []
    worst_upper: Optional[Dict[str, Any]] = None
    worst_upper_key = -1.0
    for k in range(L + 1):
        u_k = c[k]
        vk = v_left[k]
        try:
            om = omega_ops.omega_point(u_k)
        except OmegaUndefinedError:
            return {
                **base_result,
                "knots_checked": knots_checked,
                "reason": "omega undefined at u=0 (u_c=0); upper check not attempted",
            }
        knots_checked += 1
        note_ratio(vk, om)
        lhs = iv_mul(one_plus_eps_iv, om)  # enclosure of (1+eps)*omega(c_k)
        # pass iff V_hi <= lhs_lo  <=>  lhs_lo - V_hi >= 0
        pass_gap = iv_sub(lhs, vk)
        if pass_gap.lo >= 0:
            continue
        # decisive upper violation iff V_lo > lhs_hi  <=>  V_lo - lhs_hi > 0
        viol_gap = iv_sub(vk, lhs)
        if viol_gap.lo > 0:
            seg_idx = k if k >= 1 else 1
            w = _make_witness(
                customer_id, "upper", u_k, vk, om, lhs,
                segment_index=min(seg_idx, L), knot_index=k,
            )
            key = w["ratio"] if w.get("ratio") is not None else -1.0
            if worst_upper is None or key > worst_upper_key:
                worst_upper = w
                worst_upper_key = key
            continue
        inconclusive.append(
            f"upper knot check inconclusive at knot {k} "
            f"(u={float(u_k):.6g})"
        )
    if worst_upper is not None:
        return {
            **base_result,
            "status": STATUS_REFUTED,
            "method": METHOD_SUPERGRADIENT,
            "knots_checked": knots_checked,
            "used_minimiser": False,
            "max_ratio": float(max_ratio) if max_ratio is not None else None,
            "witness": worst_upper,
            "reason": f"upper knot check violated at knot {worst_upper.get('knot_index')}",
        }
    if not check_lower:
        return {
            **base_result,
            "status": STATUS_NOT_ATTEMPTED if inconclusive else STATUS_PROVED,
            "method": METHOD_NOT_ATTEMPTED if inconclusive else METHOD_SUPERGRADIENT,
            "knots_checked": knots_checked,
            "used_minimiser": False,
            "max_ratio": float(max_ratio) if max_ratio is not None else None,
            "reason": "; ".join(inconclusive[:3]) if inconclusive else None,
            "upper_only": True,
        }

    # ------------------------------------------------------------------
    # 2. Lower segment check: (a1)+(a2) supergradient condition, with the
    #    exact segment-minimiser test as the complete fallback.
    # ------------------------------------------------------------------
    used_minimiser = False

    def v_segment(u: Decimal, k: int) -> Interval:
        """V(u) on segment k (1-based): V(c_{k-1}) + b_k*(u - c_{k-1})."""
        du = iv_sub(_pt(u), _pt(c[k - 1]))
        return iv_add(v_left[k - 1], iv_mul(_pt(b[k - 1]), du))

    def lower_witness(
        u: Decimal, k: int, pwl: Interval, om: Interval,
        omp: Optional[Interval] = None,
        knot_index: Optional[int] = None,
        reason: str = "",
    ) -> Dict[str, Any]:
        return {
            **base_result,
            "status": STATUS_REFUTED,
            "method": METHOD_MINIMISER if used_minimiser else METHOD_SUPERGRADIENT,
            "knots_checked": knots_checked,
            "used_minimiser": used_minimiser,
            "max_ratio": float(max_ratio) if max_ratio is not None else None,
            "witness": _make_witness(
                customer_id, "lower", u, pwl, om, om,
                segment_index=k, knot_index=knot_index,
                omega_prime=omp, slope_b=Interval(b[k - 1], b[k - 1]),
            ),
            "reason": reason,
        }

    for k in range(1, L + 1):
        c_left = c[k - 1]
        c_right = c[k]
        if c_left == c_right:
            continue  # zero-width segment: vacuous
        b_iv = Interval(b[k - 1], b[k - 1])
        try:
            om_left = omega_ops.omega_point(c_left)
            omp_left = omega_ops.omega_prime_point(c_left)
        except OmegaUndefinedError:
            return {
                **base_result,
                "knots_checked": knots_checked,
                "used_minimiser": used_minimiser,
                "max_ratio": float(max_ratio) if max_ratio is not None else None,
                "reason": "omega or omega' undefined at u=0 (u_c=0)",
            }
        g_left = iv_sub(v_left[k - 1], om_left)
        h_left = iv_sub(omp_left, b_iv)  # omega'(c_{k-1}) - b_k

        # (a1) base violated decisively at the left knot?
        if g_left.hi < 0:
            return lower_witness(
                c_left, k, v_left[k - 1], om_left, omp_left,
                knot_index=k - 1, reason=f"lower base condition violated at knot {k - 1}",
            )

        # (a2) slope condition: b_k >= omega'(c_{k-1}) certified (h_left.hi <= 0)
        if h_left.hi <= 0:
            if g_left.lo >= 0:
                continue  # supergradient certificate on this segment
            inconclusive.append(
                f"lower base check inconclusive at segment {k} left knot {k - 1} "
                f"(u={float(c_left):.6g})"
            )
            continue

        # (a2) fails or is inconclusive -> exact segment-minimiser test.
        used_minimiser = True
        try:
            om_right = omega_ops.omega_point(c_right)
            omp_right = omega_ops.omega_prime_point(c_right)
        except OmegaUndefinedError:
            return {
                **base_result,
                "knots_checked": knots_checked,
                "used_minimiser": used_minimiser,
                "max_ratio": float(max_ratio) if max_ratio is not None else None,
                "reason": "omega or omega' undefined at u=0 (u_c=0)",
            }
        g_right = iv_sub(v_left[k], om_right)
        h_right = iv_sub(omp_right, b_iv)  # omega'(c_k) - b_k

        # g' = b - omega' is strictly increasing; g' <= 0 on the whole segment
        # iff b <= omega'(c_k) (h_right >= 0) -> minimum at the right knot.
        if h_right.lo >= 0:
            if g_right.hi < 0:
                return lower_witness(
                    c_right, k, v_left[k], om_right, omp_right,
                    knot_index=k,
                    reason=f"lower bound violated at right knot {k} (min at c_k)",
                )
            if g_right.lo >= 0:
                continue
            inconclusive.append(
                f"minimiser test inconclusive at segment {k} right knot {k} "
                f"(u={float(c_right):.6g})"
            )
            continue

        # Certified interior minimum: h_left.lo > 0 and h_right.hi < 0.
        if h_left.lo > 0 and h_right.hi < 0:
            lo = c_left
            hi = c_right
            h_lo_iv = h_left
            h_hi_iv = h_right
            broke_early = False
            for _ in range(max_bisection_iterations):
                if _CEIL_CTX.subtract(hi, lo) <= width_tolerance:
                    break
                mid = _NEAR_CTX.divide(_NEAR_CTX.add(lo, hi), _TWO)
                if not (lo < mid < hi):
                    break
                try:
                    omp_mid = omega_ops.omega_prime_point(mid)
                except OmegaUndefinedError:
                    break
                h_mid = iv_sub(omp_mid, b_iv)
                if h_mid.lo >= 0:
                    lo = mid
                    h_lo_iv = h_mid
                elif h_mid.hi <= 0:
                    hi = mid
                    h_hi_iv = h_mid
                else:
                    broke_early = True
                    break
            w = _CEIL_CTX.subtract(hi, lo)
            try:
                om_lo = omega_ops.omega_point(lo)
                om_hi = omega_ops.omega_point(hi)
            except OmegaUndefinedError:
                inconclusive.append(f"omega undefined at segment {k} minimiser bracket")
                continue
            g_lo_pt = iv_sub(v_segment(lo, k), om_lo)
            g_hi_pt = iv_sub(v_segment(hi, k), om_hi)
            # Certified tangent lower bounds on g(u*) for u* in [lo, hi]:
            # g(u*) >= g(lo) - h(lo)*(u*-lo) >= g_lo.lo - max(0,h_lo.hi_iv)*w
            # g(u*) >= g(hi) + h(hi)*(hi-u*) >= g_hi.lo + min(0,h_hi.lo_iv)*w
            # (left: positive product rounded up then subtracted; right:
            # negative product rounded down via floor(-a) = -ceil(a)).
            lb1 = _tangent_lb_left(g_lo_pt.lo, h_lo_iv.hi, w)
            lb2 = _tangent_lb_right(g_hi_pt.lo, h_hi_iv.lo, w)
            lower_g = max(lb1, lb2)
            if lower_g >= 0:
                continue
            mid = _NEAR_CTX.divide(_NEAR_CTX.add(lo, hi), _TWO)
            candidates = [(mid, None), (lo, om_lo), (hi, om_hi)]
            for u_cand, om_pre in candidates:
                try:
                    om_c = om_pre if om_pre is not None else omega_ops.omega_point(u_cand)
                    omp_c = omega_ops.omega_prime_point(u_cand)
                except OmegaUndefinedError:
                    continue
                g_c = iv_sub(v_segment(u_cand, k), om_c)
                if g_c.hi < 0:
                    return lower_witness(
                        u_cand, k, v_segment(u_cand, k), om_c, omp_c,
                        reason=(
                            f"lower bound violated at segment {k} minimiser point "
                            f"(u={float(u_cand):.6g})"
                        ),
                    )
            inconclusive.append(
                f"minimiser test inconclusive on segment {k} "
                f"(bracket width {float(w):.3g}"
                + (", bisection sign ambiguity" if broke_early else "")
                + ")"
            )
            continue

        # Endpoint-ambiguous minimiser case: h(c_left) or h(c_right) interval
        # straddles 0, so the minimiser is pinned to an endpoint up to the
        # interval slack; use the tangent bounds from whichever endpoint
        # contains the root.
        w = gaps[k - 1].hi
        l_bounds: List[Decimal] = []
        if h_left.lo <= 0 <= h_left.hi:
            l_bounds.append(_tangent_lb_left(g_left.lo, h_left.hi, w))
        if h_right.lo <= 0 <= h_right.hi:
            l_bounds.append(_tangent_lb_right(g_right.lo, h_right.lo, w))
        if l_bounds and max(l_bounds) >= 0:
            continue
        # Endpoint / midpoint point-witness attempts.
        mid = _NEAR_CTX.divide(_NEAR_CTX.add(c_left, c_right), _TWO)
        try:
            om_mid = omega_ops.omega_point(mid)
            omp_mid = omega_ops.omega_prime_point(mid)
        except OmegaUndefinedError:
            om_mid = None
            omp_mid = None
        if g_right.hi < 0:
            return lower_witness(
                c_right, k, v_left[k], om_right, omp_right, knot_index=k,
                reason=f"lower bound violated at right knot {k}",
            )
        if om_mid is not None and omp_mid is not None:
            g_mid = iv_sub(v_segment(mid, k), om_mid)
            if g_mid.hi < 0:
                return lower_witness(
                    mid, k, v_segment(mid, k), om_mid, omp_mid,
                    reason=f"lower bound violated at segment {k} midpoint",
                )
        inconclusive.append(
            f"minimiser test inconclusive at segment {k} endpoint-ambiguous root "
            f"(u in [{float(c_left):.6g}, {float(c_right):.6g}])"
        )

    result = {
        **base_result,
        "knots_checked": knots_checked,
        "used_minimiser": used_minimiser,
        "max_ratio": float(max_ratio) if max_ratio is not None else None,
    }
    if inconclusive:
        result["status"] = STATUS_NOT_ATTEMPTED
        result["method"] = METHOD_NOT_ATTEMPTED
        result["reason"] = "; ".join(inconclusive[:3]) + (
            f" (+{len(inconclusive) - 3} more)" if len(inconclusive) > 3 else ""
        )
        return result
    result["status"] = STATUS_PROVED
    result["method"] = METHOD_MINIMISER if used_minimiser else METHOD_SUPERGRADIENT
    result["reason"] = None
    return result


# ---------------------------------------------------------------------------
# Aggregate certificate for a model + TLA segmentation
# ---------------------------------------------------------------------------

def certify_tla(
    model: Any,
    segments: Mapping[str, Any],
    epsilon: Any,
    *,
    variant: str = VARIANT_FAITHFUL,
    omega_ops: Any = None,
) -> Dict[str, Any]:
    """Build the ``cfldp.certificate.v1`` certificate for ``model``'s TLA PWL.

    ``segments`` is the dict returned by ``cfldp.tla_segments`` (internal
    ``c_dict`` / ``a_dict`` / ``b_dict`` / ``l_dict``).  ``omega_ops`` may be
    injected for tests only; the production path uses the built-in omega.
    """
    _epsilon_bounds(epsilon)  # validates epsilon in (0, 0.5]
    eps_float = float(epsilon)

    l_dict = segments["l_dict"]
    c_dict = segments["c_dict"]
    a_dict = segments["a_dict"]
    b_dict = segments["b_dict"]

    def customer_tables(i: Any) -> Tuple[List[Any], List[Any], List[Any]]:
        L = l_dict[i]
        knots = [c_dict[(i, k)] for k in range(1, L + 2)]
        slopes = [b_dict[(i, k)] for k in range(1, L + 1)]
        widths = [a_dict[(i, k)] for k in range(1, L + 1)]
        return knots, slopes, widths

    def build(
        status: str,
        method: str,
        witness: Optional[Dict[str, Any]],
        reasons: List[str],
        customers_n: int,
        knots_n: int,
        ratio: Optional[float],
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "schema": CERT_SCHEMA,
            "kind": KIND_TLA_PWL_VALIDITY,
            "variant": variant,
            "epsilon": eps_float,
            "status": status,
            "customers_checked": customers_n,
            "knots_checked": knots_n,
            "max_ratio_diagnostic": ratio,
            "witness": witness,
            "method": method,
            "assumptions": list(ASSUMPTIONS),
            "decimal_precision": DECIMAL_PRECISION,
            "bisection_max_iterations": BISECTION_MAX_ITERATIONS,
            "bisection_width_tolerance": float(BISECTION_WIDTH_TOL),
        }
        if reasons:
            out["reason"] = reasons[0] + (
                f" (+{len(reasons) - 1} more)" if len(reasons) > 1 else ""
            )
        return out

    # ------------------------------------------------------------------
    # Phase 1 (all customers): upper knot check only.  The decisive upper
    # witness with the largest V/omega ratio is reported (canonical faithful
    # -> customer 65, ratio ~1.2326 at eps=0.05); a continuity failure is a
    # refutation too.  Lower checks run only if no upper refutation exists.
    # ------------------------------------------------------------------
    customers_checked = 0
    knots_checked = 0
    max_ratio: Optional[float] = None
    worst_upper_witness: Optional[Dict[str, Any]] = None
    worst_upper_key = -1.0
    continuity_witness: Optional[Dict[str, Any]] = None
    for i in model.customer_ids:
        knots, slopes, widths = customer_tables(i)
        chk = verify_customer_pwl(
            i, knots, slopes, widths,
            u_c=model.u_c[i], lam=model.lam, epsilon=epsilon,
            phi=model.phi[i], omega_ops=omega_ops, check_lower=False,
        )
        customers_checked += 1
        knots_checked += int(chk["knots_checked"])
        if chk["max_ratio"] is not None and (
            max_ratio is None or chk["max_ratio"] > max_ratio
        ):
            max_ratio = float(chk["max_ratio"])
        if chk["status"] == STATUS_REFUTED:
            w = chk["witness"]
            if w.get("direction") == "continuity":
                if continuity_witness is None:
                    continuity_witness = w
            else:
                key = float(w["ratio"]) if w.get("ratio") is not None else -1.0
                if worst_upper_witness is None or key > worst_upper_key:
                    worst_upper_witness = w
                    worst_upper_key = key
    if worst_upper_witness is not None:
        return build(
            STATUS_REFUTED, METHOD_SUPERGRADIENT, worst_upper_witness, [],
            customers_checked, knots_checked, max_ratio,
        )
    if continuity_witness is not None:
        return build(
            STATUS_REFUTED, METHOD_SUPERGRADIENT, continuity_witness, [],
            customers_checked, knots_checked, max_ratio,
        )

    # ------------------------------------------------------------------
    # Phase 2: no decisive upper/continuity refutation; run the full check
    # (upper + lower segment condition / minimiser fallback per customer).
    # ------------------------------------------------------------------
    customers_checked = 0
    knots_checked = 0
    reasons: List[str] = []
    used_minimiser_any = False
    witness: Optional[Dict[str, Any]] = None
    status = STATUS_PROVED
    method = METHOD_SUPERGRADIENT
    for i in model.customer_ids:
        knots, slopes, widths = customer_tables(i)
        res = verify_customer_pwl(
            i, knots, slopes, widths,
            u_c=model.u_c[i], lam=model.lam, epsilon=epsilon,
            phi=model.phi[i], omega_ops=omega_ops,
        )
        customers_checked += 1
        knots_checked += int(res["knots_checked"])
        used_minimiser_any = used_minimiser_any or bool(res["used_minimiser"])
        if res["max_ratio"] is not None and (
            max_ratio is None or res["max_ratio"] > max_ratio
        ):
            max_ratio = float(res["max_ratio"])
        if res["status"] == STATUS_REFUTED:
            status = STATUS_REFUTED
            witness = res["witness"]
            method = res["method"]
            break
        if res["status"] == STATUS_NOT_ATTEMPTED:
            reasons.append(f"customer {i}: {res['reason']}")
    else:
        if reasons:
            status = STATUS_NOT_ATTEMPTED
            method = METHOD_NOT_ATTEMPTED
        else:
            status = STATUS_PROVED
            method = METHOD_MINIMISER if used_minimiser_any else METHOD_SUPERGRADIENT

    if status == STATUS_NOT_ATTEMPTED:
        method = METHOD_NOT_ATTEMPTED
    return build(status, method, witness, reasons, customers_checked, knots_checked, max_ratio)


# ---------------------------------------------------------------------------
# verify(): independent tamper detection for a solve result
# ---------------------------------------------------------------------------

def _close(a: Any, b: Any, rel: float = 1e-9, abs_tol: float = 1e-9) -> bool:
    if a is None or b is None:
        return a is None and b is None
    try:
        return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=abs_tol)
    except (TypeError, ValueError):
        return False


def _extract_selection(raw: Any) -> Tuple[Optional[List[Tuple[Any, Any]]], Optional[str]]:
    """Extract [(site, scenario), ...] from a selected list; None on malformed."""
    if raw is None:
        return [], None
    if not isinstance(raw, (list, tuple)):
        return None, "selected must be a list"
    pairs: List[Tuple[Any, Any]] = []
    for idx, entry in enumerate(raw):
        if isinstance(entry, Mapping):
            if "site" not in entry or "scenario" not in entry:
                return None, f"selected[{idx}] missing site/scenario"
            pairs.append((entry["site"], entry["scenario"]))
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            pairs.append((entry[0], entry[1]))
        else:
            return None, f"selected[{idx}] is not a (site, scenario) pair"
    return pairs, None


def _selection_checks(
    model: Any,
    raw_selected: Any,
    reported_budget: Any = None,
    reported_count: Any = None,
) -> Tuple[bool, List[str], Optional[List[Tuple[Any, Any]]], Optional[Dict[str, Any]]]:
    """Feasibility checks for a selection; returns (ok, issues, pairs, evaluation)."""
    issues: List[str] = []
    pairs, err = _extract_selection(raw_selected)
    if pairs is None:
        return False, [str(err)], None, None
    site_ids = set(model.site_ids)
    scen_ids = set(model.scenario_by_id)
    seen_sites = set()
    for idx, (j, r) in enumerate(pairs):
        if j not in site_ids:
            issues.append(f"selected[{idx}]: unknown site {j!r}")
        if r not in scen_ids:
            issues.append(f"selected[{idx}]: unknown scenario {r!r}")
        if j in seen_sites:
            issues.append(f"selected[{idx}]: site {j!r} selected twice")
        seen_sites.add(j)
    if isinstance(raw_selected, (list, tuple)):
        for idx, entry in enumerate(raw_selected):
            if isinstance(entry, Mapping) and entry.get("site") in site_ids:
                sc = model.scenario_by_id.get(entry.get("scenario"))
                if sc is not None:
                    if "cost" in entry and entry["cost"] != sc["cost"]:
                        issues.append(f"selected[{idx}]: reported cost {entry['cost']!r} != {sc['cost']!r}")
                    if "attractiveness" in entry and not _close(
                        entry["attractiveness"], sc["attractiveness"], rel=1e-12, abs_tol=1e-12
                    ):
                        issues.append(
                            f"selected[{idx}]: reported attractiveness "
                            f"{entry['attractiveness']!r} != {sc['attractiveness']!r}"
                        )
    if issues:
        return False, issues, pairs, None
    ev = C.evaluate_selection(model, pairs)
    if reported_budget is not None and int(reported_budget) != ev["budget_used"]:
        issues.append(f"reported budget_used {reported_budget!r} != recomputed {ev['budget_used']}")
    if reported_count is not None and int(reported_count) != ev["facility_count"]:
        issues.append(f"reported facility_count {reported_count!r} != recomputed {ev['facility_count']}")
    if ev["budget_used"] > model.budget:
        issues.append(f"selection cost {ev['budget_used']} exceeds budget {model.budget}")
    return not issues, issues, pairs, ev


def verify(
    instance: Mapping[str, Any],
    params: Mapping[str, Any],
    result: Any,
    *,
    recompute_certificate: bool = True,
) -> Dict[str, Any]:
    """Independently verify a solve result against instance + params.

    Returns ``{"ok": bool, "checks": [{"id", "ok", "detail"}], "recomputed":
    {...}}``.  Recomputes the true objective, legacy additive metric and
    selection feasibility from the instance and the reported selection, checks
    status/certification consistency, checks the exact block
    and metrics, and -- when a ``certificate`` block is present -- recomputes
    the TLA certificate from the instance + params and rejects any mismatch
    (objective, selection, status/certified, certificate status/witness).
    """
    checks: List[Dict[str, Any]] = []
    recomputed: Dict[str, Any] = {}

    def add(cid: str, ok: bool, detail: str = "") -> None:
        checks.append({"id": cid, "ok": bool(ok), "detail": detail})

    def finish() -> Dict[str, Any]:
        return {"ok": all(c["ok"] for c in checks), "checks": checks, "recomputed": recomputed}

    if not isinstance(result, Mapping):
        add("result_object", False, "result must be an object")
        return finish()
    add("result_ok_flag", result.get("ok") is True,
        "result.ok must be true for a verifiable solve response")

    p = dict(params or {})
    try:
        beta = float(p.get("beta", 1.0))
        lam = float(p.get("lambda", p.get("lam", 1.0)))
        theta = float(p.get("theta", 1.0))
        budget = int(p.get("budget", 5))
        epsilon = float(p.get("epsilon", 0.05))
        model = C.build_model(instance, beta, lam, theta, budget)
    except Exception as exc:  # invalid instance/params
        add("model_builds", False, f"{type(exc).__name__}: {exc}")
        return finish()
    add("model_builds", True, f"customers={len(model.customer_ids)} sites={len(model.site_ids)}")

    if "instance" in result and result["instance"] is not None:
        add("instance_echo", result["instance"] == instance,
            "result.instance must equal the verified instance")

    # ---- TLA block -------------------------------------------------------
    tla = result.get("tla")
    ev_tla: Optional[Dict[str, Any]] = None
    tla_pairs: Optional[List[Tuple[Any, Any]]] = None
    if not isinstance(tla, Mapping):
        add("tla_block", False, "result.tla must be an object")
    else:
        sel_ok, sel_issues, tla_pairs, ev_tla = _selection_checks(
            model, tla.get("selected"), tla.get("budget_used"), tla.get("facility_count")
        )
        add("tla_selection_feasible", sel_ok, "; ".join(sel_issues[:4]))
        if ev_tla is not None:
            recomputed["tla_true_objective"] = ev_tla["true_objective"]
            recomputed["tla_legacy_additive_metric"] = ev_tla["legacy_additive_metric"]
            add("tla_true_objective", _close(tla.get("true_objective"), ev_tla["true_objective"]),
                f"reported={tla.get('true_objective')!r} recomputed={ev_tla['true_objective']!r}")
            add("tla_legacy_additive_metric",
                _close(tla.get("legacy_additive_metric"), ev_tla["legacy_additive_metric"]),
                f"reported={tla.get('legacy_additive_metric')!r} "
                f"recomputed={ev_tla['legacy_additive_metric']!r}")
        status = tla.get("status")
        allowed_status = {
            "optimal", "time_or_iteration_limit", "infeasible", "unbounded",
            "error", "skipped", "limit", "invalid_solution",
        }
        add("tla_status_known", status in allowed_status, f"status={status!r}")
        if status == "optimal":
            milp_obj = tla.get("milp_objective")
            bound_ok = False
            detail = "missing milp_objective"
            if isinstance(milp_obj, (int, float)) and not isinstance(milp_obj, bool) and math.isfinite(milp_obj):
                if ev_tla is not None:
                    opt = ev_tla["true_objective"]
                    bound_ok = milp_obj >= opt - 1e-9 * max(1.0, abs(opt))
                    detail = f"milp_objective={milp_obj!r} true_objective={opt!r}"
                else:
                    detail = "selection infeasible; cannot cross-check optimal bound"
            add("tla_optimal_upper_bound", bound_ok, detail)
            if tla_pairs is not None and ev_tla is not None:
                add("tla_optimal_budget_ok", ev_tla["budget_used"] <= model.budget,
                    f"budget_used={ev_tla['budget_used']} budget={model.budget}")
        if status == "infeasible":
            add("tla_infeasible_no_selection", not (tla_pairs or []),
                "an infeasible TLA block must not carry a selection")

    # ---- exact block -----------------------------------------------------
    exact = result.get("exact")
    exact_obj: Optional[float] = None
    exact_pairs: Optional[List[Tuple[Any, Any]]] = None
    if exact is not None:
        if not isinstance(exact, Mapping):
            add("exact_block", False, "result.exact must be an object or null")
        else:
            estatus = exact.get("status")
            ecert = exact.get("certified", False)
            add("exact_status_known",
                estatus in {"optimal", "skipped", "limit", "time_or_iteration_limit",
                            "infeasible", "unbounded", "error"},
                f"status={estatus!r}")
            add("exact_certified_iff_optimal", bool(ecert) == (estatus == "optimal"),
                f"status={estatus!r} certified={ecert!r}")
            costs = [s["cost"] for s in model.scenario_table]
            expected_cfg = C.count_configurations(len(model.site_ids), model.budget, costs)
            recomputed["estimated_configurations"] = expected_cfg
            if "estimated_configurations" in exact:
                add("exact_estimated_configurations",
                    int(exact["estimated_configurations"]) == expected_cfg,
                    f"reported={exact.get('estimated_configurations')!r} recomputed={expected_cfg}")
            if estatus in {"optimal", "limit"} and exact.get("selected"):
                e_ok, e_issues, exact_pairs, ev_exact = _selection_checks(
                    model, exact.get("selected"), exact.get("budget_used"),
                    exact.get("facility_count"),
                )
                add("exact_selection_feasible", e_ok, "; ".join(e_issues[:4]))
                if ev_exact is not None:
                    exact_obj = float(exact.get("exact_objective")) if exact.get("exact_objective") is not None else None
                    recomputed["exact_objective"] = ev_exact["true_objective"]
                    add("exact_objective", _close(exact.get("exact_objective"), ev_exact["true_objective"]),
                        f"reported={exact.get('exact_objective')!r} "
                        f"recomputed={ev_exact['true_objective']!r}")
            if estatus == "optimal" and exact.get("exact_objective") is not None:
                if isinstance(tla, Mapping) and isinstance(tla.get("milp_objective"), (int, float)) \
                        and not isinstance(tla.get("milp_objective"), bool):
                    eo = float(exact["exact_objective"])
                    add("exact_le_milp_bound",
                        eo <= float(tla["milp_objective"]) + 1e-9 * max(1.0, abs(float(tla["milp_objective"]))),
                        f"exact={eo!r} milp={tla['milp_objective']!r}")

    # ---- metrics block ---------------------------------------------------
    metrics = result.get("metrics")
    if isinstance(metrics, Mapping) and ev_tla is not None:
        add("metrics_tla_true_objective",
            _close(metrics.get("tla_true_objective"), ev_tla["true_objective"]),
            f"reported={metrics.get('tla_true_objective')!r} recomputed={ev_tla['true_objective']!r}")
        add("metrics_tla_legacy_metric",
            _close(metrics.get("tla_legacy_additive_metric"), ev_tla["legacy_additive_metric"]),
            f"reported={metrics.get('tla_legacy_additive_metric')!r} "
            f"recomputed={ev_tla['legacy_additive_metric']!r}")
        if isinstance(tla, Mapping) and "milp_upper_bound" in metrics:
            add("metrics_milp_upper_bound", _close(metrics.get("milp_upper_bound"), tla.get("milp_objective")),
                f"reported={metrics.get('milp_upper_bound')!r} tla.milp_objective={tla.get('milp_objective')!r}")
        if isinstance(exact, Mapping) and exact.get("status") == "optimal" and exact.get("exact_objective") is not None:
            try:
                eo = float(exact["exact_objective"])
                if eo != 0:
                    add("metrics_relative_error_true",
                        _close(metrics.get("relative_error_true"), (eo - ev_tla["true_objective"]) / eo, rel=1e-7, abs_tol=1e-9),
                        f"reported={metrics.get('relative_error_true')!r}")
                    add("metrics_relative_error_legacy",
                        _close(metrics.get("relative_error_legacy_additive"),
                               (eo - ev_tla["legacy_additive_metric"]) / eo, rel=1e-7, abs_tol=1e-9),
                        f"reported={metrics.get('relative_error_legacy_additive')!r}")
                if "same_selection_as_exact" in metrics:
                    same = sorted(tuple(p) for p in (tla_pairs or [])) == sorted(tuple(p) for p in (exact_pairs or []))
                    add("metrics_same_selection_as_exact", bool(metrics.get("same_selection_as_exact")) == same,
                        f"reported={metrics.get('same_selection_as_exact')!r} recomputed={same}")
            except (TypeError, ValueError):
                add("metrics_exact_fields", False, "non-numeric exact_objective in metrics checks")
        elif isinstance(metrics, Mapping):
            add("metrics_no_exact_error_without_certificate",
                metrics.get("relative_error_true") is None and metrics.get("relative_error_legacy_additive") is None,
                "relative errors must be null when no certified exact optimum is present")

    # ---- certificate block ----------------------------------------------
    cert = result.get("certificate")
    if cert is not None:
        if not isinstance(cert, Mapping):
            add("certificate_block", False, "result.certificate must be an object or null")
        else:
            cstatus = cert.get("status")
            cmethod = cert.get("method")
            ckind = cert.get("kind")
            valid_methods = {METHOD_SUPERGRADIENT, METHOD_MINIMISER, METHOD_NOT_ATTEMPTED}
            shape_ok = (
                ckind == KIND_TLA_PWL_VALIDITY
                and cstatus in {STATUS_PROVED, STATUS_REFUTED, STATUS_NOT_ATTEMPTED}
                and cmethod in valid_methods
            )
            if not shape_ok:
                add("certificate_shape", False,
                    f"kind={ckind!r} status={cstatus!r} method={cmethod!r}")
            else:
                add("certificate_shape", True, f"status={cstatus} method={cmethod}")
            witness_ok = True
            wdetail = ""
            if cstatus == STATUS_PROVED:
                witness_ok = cert.get("witness") is None
                wdetail = "proved must carry no witness"
            elif cstatus == STATUS_REFUTED:
                w = cert.get("witness")
                witness_ok = isinstance(w, Mapping) and w.get("direction") in {
                    "lower", "upper", "continuity"}
                wdetail = "refuted must carry a witness with direction"
            add("certificate_status_witness_consistency", witness_ok, wdetail)

            eps_ok = False
            try:
                eps_ok = math.isclose(float(cert.get("epsilon")), epsilon, rel_tol=1e-12, abs_tol=1e-15)
            except (TypeError, ValueError):
                eps_ok = False
            add("certificate_epsilon_matches_params", eps_ok,
                f"certificate.epsilon={cert.get('epsilon')!r} params.epsilon={epsilon!r}")

            if recompute_certificate:
                try:
                    segs = C.tla_segments(model, epsilon)
                    fresh = certify_tla(model, segs, epsilon)
                    recomputed["certificate_status"] = fresh["status"]
                    recomputed["certificate_method"] = fresh["method"]
                    if fresh.get("witness") is not None:
                        recomputed["certificate_witness"] = fresh["witness"]
                    matches = (
                        cstatus == fresh["status"]
                        and cmethod == fresh["method"]
                        and ckind == fresh["kind"]
                    )
                    detail = f"claimed={cstatus}/{cmethod} recomputed={fresh['status']}/{fresh['method']}"
                    fw = fresh.get("witness")
                    cw = cert.get("witness")
                    if matches and fw is not None:
                        if not isinstance(cw, Mapping):
                            matches = False
                            detail += "; claimed witness missing"
                        else:
                            for key in ("customer", "direction", "segment_index", "knot_index"):
                                if fw.get(key) != cw.get(key):
                                    matches = False
                                    detail += f"; witness.{key} mismatch"
                            for key in ("u", "pwl", "omega", "limit", "ratio"):
                                if key in fw and not _close(cw.get(key), fw.get(key), rel=1e-9, abs_tol=1e-12):
                                    matches = False
                                    detail += f"; witness.{key} mismatch"
                    if matches and fw is None and cw is not None:
                        matches = False
                        detail += "; claimed witness present for a non-refuted certificate"
                    for key in ("customers_checked", "knots_checked"):
                        if key in cert and int(cert[key]) != int(fresh[key]):
                            matches = False
                            detail += f"; {key} mismatch"
                    add("certificate_matches_recomputation", matches,
                        f"evidence={detail[:600]}")
                except Exception as exc:  # certificate cannot be recomputed
                    add("certificate_matches_recomputation", False,
                        f"recomputation failed: {type(exc).__name__}: {exc}")

    return finish()
