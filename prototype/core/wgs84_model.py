"""WGS84 geographic CFLDP model (exact TLA normalisation).

Implements the spherical Haversine formulation and per-customer rescaling:

* Pairwise distances are Haversine kilometres (``geo.haversine_km``,
  ``R = 6371.0088`` km) and utilities are
  ``U_ijr = A_r * (d_ij_km / u + 1) ** (-beta)`` with the map-level distance
  scale ``u = distance_unit_km`` (default 1.0 km).
* ``phi_i = sum_j max_r U_ijr`` (the true per-customer TLA bracket, matching
  ``bench.build_model``), ``B_upper = sum_i w_i * omega_i(phi_i)`` and
  ``alpha = 1 / B_upper``.
* Stable evaluation: ``1 - exp(-x)`` is evaluated as
  ``-expm1(-x)`` and ``1 - u_C/(U + u_C)`` as ``U/(U + u_C)``.
* ``build_scaled(model)`` returns the exact per-customer change of variables
  ``U'_ijr = U_ijr / phi_i``, ``u'_C,i = u_C,i / phi_i``,
  ``lambda_i = lambda * phi_i``, ``phi' = 1``.  Then
  ``omega'_i(U'_i) = omega_i(U_i)`` identically and the mapping of selections
  to objectives is unchanged (same optimum).

Both classes duck-type every field that ``core.solve`` reads from ``ModelData``
(``customer_ids, site_ids, scenario_table, scenario_by_id, u_c, utility, phi,
weight, budget, instance, beta, theta, omega, omega_derivative``) plus the
scalar ``lam`` needed by the unscaled certified exact searcher's bound helper
(1 - exp(-lam * x) is only used as an admissible bound; the true objective is
always recomputed through ``omega``).

No I/O, no randomness, standard library only.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Tuple

from .bench import (
    CFLDModelError,
    scenario_tables,
    validate_parameters,
)
from .geo import (
    distance_unit_valid,
    haversine_km,
)

__all__ = [
    "WGS84Model",
    "ScaledWGS84Model",
    "build_unscaled",
    "build_scaled",
    "stable_omega",
    "stable_omega_derivative",
    "omega_derivative_fd",
]


def stable_omega(utility: float, u_c: float, lam: float) -> float:
    """``omega(u, u_c) = (1 - exp(-lam*(u+u_c))) * u/(u+u_c)``, stably.

    ``1 - exp(-x)`` is ``-expm1(-x)`` and ``1 - u_c/(u+u_c)`` is ``u/(u+u_c)``,
    so tiny ``lam*(u+u_c)`` stays positive instead of rounding to zero.
    """
    total = utility + u_c
    if total <= 0.0:
        # Only possible at u = u_c = 0 (a map with no competitor and zero
        # controlled utility).  The formula has the removable limit 0 there:
        # omega(0) = lim_{u->0+} (1 - exp(-lam*u)) * u/u = 0.
        if total < 0.0:
            raise CFLDModelError("omega requires non-negative utility and u_c")
        return 0.0
    g = -math.expm1(-lam * total)
    return g * (utility / total)


def stable_omega_derivative(utility: float, u_c: float, lam: float) -> float:
    """``d omega / d u`` in the stable form.

    ``omega(u) = g(u+u_c) * u/(u+u_c)`` with ``g(x) = 1 - exp(-lam*x)``:
    ``omega'(u) = g'(u+u_c) * u/(u+u_c) + g(u+u_c) * u_c/(u+u_c)^2``
    where ``g'(x) = lam * exp(-lam*x)``.
    """
    total = utility + u_c
    if total <= 0.0:
        # u = u_c = 0: omega(u) = 1 - exp(-lam*u) there, so omega'(0) = lam.
        if total < 0.0:
            raise CFLDModelError("omega' requires non-negative utility and u_c")
        return float(lam)
    g = -math.expm1(-lam * total)
    gp = lam * math.exp(-lam * total)
    return gp * (utility / total) + g * (u_c / (total * total))


def omega_derivative_fd(model: Any, utility: float, i: Any,
                        rel_step: float = 1e-6) -> float:
    """Central finite-difference derivative for numerical cross-checks."""
    total = utility + model.u_c[i]
    h = max(abs(total) * rel_step, 1e-300)
    return (model.omega(utility + h, i) - model.omega(utility - h, i)) / (2.0 * h)


class _WGS84Base:
    """Shared fields/methods of the unscaled and scaled WGS84 models."""

    scaled: bool = False

    def omega(self, u: float, i: Any) -> float:
        return stable_omega(u, self.u_c[i], self._lambda_of(i))

    def omega_derivative(self, u: float, i: Any) -> float:
        return stable_omega_derivative(u, self.u_c[i], self._lambda_of(i))

    def _lambda_of(self, i: Any) -> float:  # overridden by scaled model
        return self.lam


class WGS84Model(_WGS84Base):
    """Unscaled WGS84 model (true utilities; evaluation/reporting model)."""

    scaled = False

    def __init__(
        self,
        *,
        instance: Mapping[str, Any],
        beta: float,
        lam: float,
        theta: float,
        budget: int,
        distance_unit_km: float,
        scenario_table: list,
        scenario_by_id: Dict[int, Dict[str, Any]],
        u_c: Dict[Any, float],
        utility: Dict[Tuple[Any, Any, int], float],
        phi: Dict[Any, float],
        weight: Dict[Any, int],
        customer_ids: list,
        site_ids: list,
        distance_km: Dict[Tuple[Any, Any], float],
        b_upper: float,
    ) -> None:
        self.instance = instance
        self.beta = beta
        self.lam = lam
        self.theta = theta
        self.budget = budget
        self.distance_unit_km = distance_unit_km
        self.scenario_table = scenario_table
        self.scenario_by_id = scenario_by_id
        self.u_c = u_c
        self.utility = utility
        self.phi = phi
        self.weight = weight
        self.customer_ids = customer_ids
        self.site_ids = site_ids
        self.distance_km = distance_km
        self.b_upper = float(b_upper)
        #: unscaled model: no MILP objective rescaling (alpha = 1)
        self.objective_scale = 1.0

    @property
    def B_upper(self) -> float:
        return self.b_upper

    @property
    def alpha(self) -> float:
        return self.objective_scale


class ScaledWGS84Model(_WGS84Base):
    """Exactly normalised WGS84 model: ``phi'_i = 1``, ``lambda_i = lam*phi_i``."""

    scaled = True

    def __init__(self, unscaled: WGS84Model) -> None:
        self.unscaled = unscaled
        self.instance = unscaled.instance
        self.beta = unscaled.beta
        self.theta = unscaled.theta
        self.budget = unscaled.budget
        self.distance_unit_km = unscaled.distance_unit_km
        self.scenario_table = unscaled.scenario_table
        self.scenario_by_id = unscaled.scenario_by_id
        self.weight = unscaled.weight
        self.customer_ids = unscaled.customer_ids
        self.site_ids = unscaled.site_ids
        self.distance_km = unscaled.distance_km
        self.b_upper = unscaled.b_upper
        self.lambdas: Dict[Any, float] = {
            i: float(unscaled.lam) * unscaled.phi[i] for i in unscaled.customer_ids
        }
        self.u_c: Dict[Any, float] = {
            i: unscaled.u_c[i] / unscaled.phi[i] for i in unscaled.customer_ids
        }
        self.utility: Dict[Tuple[Any, Any, int], float] = {
            (i, j, r): u / unscaled.phi[i]
            for (i, j, r), u in unscaled.utility.items()
        }
        # Exact TLA bracket after normalisation: phi'_i = 1 by construction.
        self.phi: Dict[Any, float] = {i: 1.0 for i in unscaled.customer_ids}
        if not (math.isfinite(self.b_upper) and self.b_upper > 0.0):
            raise CFLDModelError(
                f"WGS84 B_upper={self.b_upper!r} must be positive and finite")
        #: global objective scale alpha = 1 / B_upper applied to MILP c_obj
        self.objective_scale = 1.0 / self.b_upper

    @property
    def B_upper(self) -> float:
        return self.b_upper

    @property
    def alpha(self) -> float:
        return self.objective_scale

    def _lambda_of(self, i: Any) -> float:
        return self.lambdas[i]


def build_unscaled(
    instance: Mapping[str, Any],
    beta: float,
    lam: float,
    theta: float,
    budget: int,
    distance_unit_km: float = 1.0,
) -> WGS84Model:
    """Build the unscaled WGS84 model from a validated model instance.

    ``instance`` must carry ``customers`` with ``latitude``/``longitude`` and
    ``weight``, ``controlled_sites`` and ``competitor_facilities`` with
    ``latitude``/``longitude`` (and ``attractiveness`` for competitors) and
    ``scenarios``.  Raises :class:`CFLDModelError` on invalid parameters,
    missing coordinates, non-positive/non-finite ``phi`` or non-positive /
    non-finite ``B_upper``.
    """
    # ``validate_parameters`` also checks epsilon; the model layer does not own
    # epsilon (it belongs to TLA), so pass a valid in-range placeholder.
    validate_parameters(beta, lam, theta, budget, 0.05)
    if not distance_unit_valid(distance_unit_km):
        raise CFLDModelError(
            "distance_unit_km must be a finite number in [0.01, 1000] with at most 3 decimals")
    u_km = float(distance_unit_km)
    if instance.get("schema") != "cfldp.instance.v1":
        raise CFLDModelError(f"unsupported instance schema: {instance.get('schema')!r}")
    customers = instance.get("customers") or []
    competitors = instance.get("competitor_facilities") or []
    sites = instance.get("controlled_sites") or []
    if not customers or not sites:
        raise CFLDModelError("WGS84 model needs at least one customer and one controlled site")

    coords: Dict[Any, Tuple[float, float]] = {}
    for group in (customers, sites, competitors):
        for entity in group:
            if "latitude" not in entity or "longitude" not in entity:
                raise CFLDModelError(
                    f"entity {entity.get('id')!r} is missing latitude/longitude "
                    "(legacy 0-100 x/y maps are not accepted by the WGS84 model)")
            lat = float(entity["latitude"])
            lon = float(entity["longitude"])
            if not (math.isfinite(lat) and math.isfinite(lon)):
                raise CFLDModelError(f"entity {entity.get('id')!r} has non-finite coordinates")
            coords[entity["id"]] = (lat, lon)

    customer_ids = [c["id"] for c in customers]
    site_ids = [s["id"] for s in sites]
    weight = {c["id"]: c["weight"] for c in customers}

    scenario_table = scenario_tables(instance["scenarios"], theta)
    scenario_by_id = {s["id"]: s for s in scenario_table}
    max_attr = max(s["attractiveness"] for s in scenario_table)

    distance_km: Dict[Tuple[Any, Any], float] = {}
    for i in customer_ids:
        lat_i, lon_i = coords[i]
        for j in list(site_ids) + [c["id"] for c in competitors]:
            if (i, j) not in distance_km:
                lat_j, lon_j = coords[j]
                distance_km[(i, j)] = haversine_km(lat_i, lon_i, lat_j, lon_j)

    def decay(d_km: float) -> float:
        # U = A * (d_km / u + 1) ** (-beta)
        return (d_km / u_km + 1.0) ** (-beta)

    u_c: Dict[Any, float] = {}
    for i in customer_ids:
        total = 0.0
        for comp in competitors:
            total += comp["attractiveness"] * decay(distance_km[(i, comp["id"])])
        u_c[i] = total

    utility: Dict[Tuple[Any, Any, int], float] = {}
    phi: Dict[Any, float] = {}
    for i in customer_ids:
        phi_i = 0.0
        for s in sites:
            j = s["id"]
            base = decay(distance_km[(i, j)])
            for sc in scenario_table:
                utility[(i, j, sc["id"])] = sc["attractiveness"] * base
            phi_i += max_attr * base
        if not (math.isfinite(phi_i) and phi_i > 0.0):
            raise CFLDModelError(
                f"customer {i!r}: WGS84 phi={phi_i!r} must be positive and finite")
        phi[i] = phi_i

    b_upper = 0.0
    for i in customer_ids:
        om = stable_omega(phi[i], u_c[i], lam)
        if not (math.isfinite(om) and om > 0.0):
            raise CFLDModelError(
                f"customer {i!r}: WGS84 omega(phi)={om!r} must be positive and finite "
                "(B_upper is not positive/finite)")
        b_upper += weight[i] * om
    if not (math.isfinite(b_upper) and b_upper > 0.0):
        raise CFLDModelError(f"WGS84 B_upper={b_upper!r} must be positive and finite")

    return WGS84Model(
        instance=instance, beta=float(beta), lam=float(lam), theta=float(theta),
        budget=int(budget), distance_unit_km=u_km,
        scenario_table=scenario_table, scenario_by_id=scenario_by_id,
        u_c=u_c, utility=utility, phi=phi, weight=weight,
        customer_ids=customer_ids, site_ids=site_ids,
        distance_km=distance_km, b_upper=b_upper,
    )


def build_scaled(model: Any) -> ScaledWGS84Model:
    """Return the exactly normalised model for a :class:`WGS84Model`."""
    if isinstance(model, ScaledWGS84Model):
        return model
    if not isinstance(model, WGS84Model):
        raise TypeError("build_scaled expects a WGS84Model from build_unscaled")
    return ScaledWGS84Model(model)
