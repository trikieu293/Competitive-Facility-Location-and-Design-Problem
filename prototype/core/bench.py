"""M1 ``cfldp.bench`` — CFLDP instance generator, schemas and model formulas.

Physically split from the former monolithic ``core/cfldp.py`` per the
module contract (section 1: M1 ``cfldp.bench``).  This module is the single
authoritative source of "what is an instance" and of the research model
formulas: schema strings, the deterministic research-parity instance
generator, scenario tables, the utility/omega helpers, ``validate_parameters``,
``ModelData`` and ``build_model``.

The code is moved verbatim from the baseline ``core/cfldp.py`` lines 20-326
(only the module docstring/header changed).  M2 (``core.solve``) imports these
names from here; ``core.cfldp`` re-exports both modules for backward
compatibility with existing imports and tests.
"""

from __future__ import annotations

import itertools
import math
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple



SCHEMA_INSTANCE = "cfldp.instance.v1"
SCHEMA_SOLUTION = "cfldp.solution.v1"
SCHEMA_METRICS = "cfldp.metrics.v1"

BISECTION_TOL = 1.0e-8
MAX_TLA_SEGMENTS_PER_CUSTOMER = 5000


class CFLDModelError(ValueError):
    """Raised for invalid parameters or degenerate numerical behaviour."""


# ---------------------------------------------------------------------------
# Instance generation (Python random parity with main.py lines 10-73)
# ---------------------------------------------------------------------------

def generate_instance(
    n_customer: int,
    seed: int,
    map_size: int = 100,
    attractiveness_attributes: int = 2,
    levels_per_attribute: int = 2,
) -> Dict[str, Any]:
    """Reproduce the research instance generator exactly.

    The RNG call order matches main.py::tla / main.py::exact:

    1. ``random.seed(seed)``
    2. ``N = range(1, n_customer + 1)``
    3. ``P = random.sample(N, n_customer // 3)``
    4. ``C = random.sample(P, len(P) // 3)``
    5. ``S = [j for j in P if j not in C]``
    6. For each node in N: two ``randint(1, map_size - 1)`` calls, re-drawn
       while the coordinate pair duplicates an earlier node.
    7. ``w[i] = randint(1, 5)`` for each i in N.
    8. ``c_attractiveness[c] = randint(3, 5)`` for each c in C.

    Distances and scenario tables use no RNG.
    """
    if not isinstance(n_customer, int) or isinstance(n_customer, bool):
        raise CFLDModelError("n_customer must be an integer")
    if n_customer < 9:
        # P = n // 3 >= 3 is required for C = P // 3 >= 1; with C empty the
        # research omega'(0, i) divides by u_c(i) = 0 (main.py lines 116-117).
        raise CFLDModelError("n_customer must be >= 9 so that at least one competitor exists")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise CFLDModelError("seed must be an integer")
    if map_size < 3:
        raise CFLDModelError("map_size must be >= 3 (two distinct integer coordinates needed)")

    random.seed(seed)
    n = n_customer
    nodes = list(range(1, n + 1))
    n_potential = n // 3
    n_existing = n_potential // 3
    potential = random.sample(nodes, n_potential)
    competitors_ids = random.sample(potential, n_existing)
    competitor_set = set(competitors_ids)
    controlled_ids = [j for j in potential if j not in competitor_set]

    locations: Dict[int, Tuple[int, int]] = {}
    seen = set()
    for i in nodes:
        x = random.randint(1, map_size - 1)
        y = random.randint(1, map_size - 1)
        while (x, y) in seen:
            x = random.randint(1, map_size - 1)
            y = random.randint(1, map_size - 1)
        seen.add((x, y))
        locations[i] = (x, y)

    weights = {i: random.randint(1, 5) for i in nodes}
    competitor_attractiveness = {c: random.randint(3, 5) for c in competitors_ids}

    # Scenario table: levels in {0, ..., levels_per_attribute - 1} for each
    # attribute, ordered by itertools.product exactly as in the research code.
    attributes = {
        k: list(range(levels_per_attribute))
        for k in range(1, attractiveness_attributes + 1)
    }
    scenarios: List[Dict[str, Any]] = []
    for idx, item in enumerate(itertools.product(*attributes.values()), start=1):
        scenarios.append({"id": idx, "levels": list(item)})

    controlled_set = set(controlled_ids)
    customers = []
    for i in nodes:
        x, y = locations[i]
        if i in competitor_set:
            role = "competitor"
        elif i in controlled_set:
            role = "controlled_candidate"
        else:
            role = "customer_only"
        customers.append({
            "id": i, "x": x, "y": y, "weight": weights[i], "role": role,
        })

    return {
        "schema": SCHEMA_INSTANCE,
        "provenance": {
            "generator": "python_random_parity",
            "source": "reimplementation of main.py lines 10-73 (seed, sample, randint order preserved)",
            "seed": seed,
            "python_random_note": (
                "Regenerate only with Python's random module (Mersenne Twister, "
                "random.sample selection order, randint = _randbelow). Other "
                "languages' PRNGs will not reproduce these instances."
            ),
        },
        "params": {
            "n_customer": n,
            "seed": seed,
            "map_size": map_size,
            "attractiveness_attributes": attractiveness_attributes,
            "levels_per_attribute": levels_per_attribute,
            "potential_location": n_potential,
            "existing_competitive_facilities": n_existing,
            "available_locations": n_potential - n_existing,
        },
        "customers": customers,
        "potential_site_ids": list(potential),
        "competitor_facilities": [
            {"id": c, "x": locations[c][0], "y": locations[c][1],
             "attractiveness": competitor_attractiveness[c]}
            for c in competitors_ids
        ],
        "controlled_sites": [
            {"id": j, "x": locations[j][0], "y": locations[j][1], "label": f"S{j}"}
            for j in controlled_ids
        ],
        "scenarios": scenarios,
        "distance_rule": {
            "same_node": 0.1,
            "other": "round(euclidean, 2)",
            "utility": "attractiveness(r) * (distance + 1)^(-beta)",
        },
    }


# ---------------------------------------------------------------------------
# Model formulas (shared by all solvers)
# ---------------------------------------------------------------------------

def scenario_tables(scenario_defs: Sequence[Dict[str, Any]], theta: float) -> List[Dict[str, Any]]:
    """Return scenario cost/attractiveness tables.

    cost = 1 + sum(levels)                       (main.py get_cost, line 82-83)
    attractiveness = prod((1 + level) ** theta)  (main.py get_attractiveness, 76-81)
    """
    out = []
    for s in scenario_defs:
        levels = s["levels"]
        cost = 1 + sum(levels)
        attr = 1.0
        for lv in levels:
            attr *= (1.0 + lv) ** theta
        out.append({
            "id": s["id"], "levels": list(levels), "cost": cost,
            "attractiveness": attr,
        })
    return out


def get_g(utility: float, lam: float) -> float:
    if utility == 0:
        return 0.0
    return 1.0 - math.exp(-lam * utility)


def get_g_derivative(utility: float, lam: float) -> float:
    if utility == 0:
        return 0.0
    return lam * math.exp(-lam * utility)


def get_omega(utility: float, u_c: float, lam: float) -> float:
    """omega(u, i) = g(u + u_c) * (1 - u_c / (u + u_c)), main.py line 113-114."""
    total = utility + u_c
    if total == 0:
        raise CFLDModelError("omega undefined when u_c = 0 and u = 0 (needs n_customer >= 9)")
    return get_g(total, lam) * (1.0 - u_c / total)


def get_omega_derivative(utility: float, u_c: float, lam: float) -> float:
    total = utility + u_c
    if total == 0:
        raise CFLDModelError("omega' undefined when u_c = 0 and u = 0 (needs n_customer >= 9)")
    return (
        get_g_derivative(total, lam) * (1.0 - u_c / total)
        + get_g(total, lam) * (u_c / (total * total))
    )


@dataclass
class ModelData:
    """Pre-computed quantities for one instance + parameter setting."""
    instance: Dict[str, Any]
    beta: float
    lam: float
    theta: float
    budget: int
    scenario_table: List[Dict[str, Any]]
    scenario_by_id: Dict[int, Dict[str, Any]]
    u_c: Dict[int, float]
    utility: Dict[Tuple[int, int, int], float]  # (customer, site, scenario) -> u
    phi: Dict[int, float]                        # upper bound on controlled utility
    weight: Dict[int, int]
    customer_ids: List[int]
    site_ids: List[int]

    def omega(self, u: float, i: int) -> float:
        return get_omega(u, self.u_c[i], self.lam)

    def omega_derivative(self, u: float, i: int) -> float:
        return get_omega_derivative(u, self.u_c[i], self.lam)


def validate_parameters(beta: float, lam: float, theta: float, budget: int, epsilon: float) -> None:
    for name, val, lo, hi in (
        ("beta", beta, 0.0, 5.0),
        ("lambda", lam, 0.0, 10.0),
        ("theta", theta, 0.0, 5.0),
    ):
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
            raise CFLDModelError(f"{name} must be a finite number")
        if not (lo < val <= hi):
            raise CFLDModelError(f"{name} must satisfy {lo} < {name} <= {hi} (got {val})")
    if not isinstance(budget, int) or isinstance(budget, bool) or not (1 <= budget <= 12):
        raise CFLDModelError("budget must be an integer in [1, 12]")
    if not isinstance(epsilon, (int, float)) or isinstance(epsilon, bool) or not math.isfinite(epsilon) or not (0.0 < epsilon <= 0.5):
        raise CFLDModelError("epsilon must satisfy 0 < epsilon <= 0.5")


def build_model(instance: Dict[str, Any], beta: float, lam: float, theta: float, budget: int) -> ModelData:
    """Compute distances, u_c, u_{ijr} and phi_i exactly as main.py does."""
    if instance.get("schema") != SCHEMA_INSTANCE:
        raise CFLDModelError(f"unsupported instance schema: {instance.get('schema')!r}")
    customers = instance["customers"]
    customer_ids = [c["id"] for c in customers]
    competitors = instance["competitor_facilities"]
    sites = instance["controlled_sites"]
    # coordinate lookup built from ALL entity groups
    # (customers + controlled sites + competitor facilities) so that custom
    # disjoint maps (site/competitor ids that are not customer rows) resolve.
    coords: Dict[Any, Tuple[Any, Any]] = {}
    for group in (customers, sites, competitors):
        for entity in group:
            coords[entity["id"]] = (entity["x"], entity["y"])
    weight = {c["id"]: c["weight"] for c in customers}

    # distance 0.1 when endpoint coordinates coincide on the
    # 2-dp grid, else round(euclidean, 2).  Replaces the old id-equality rule
    # (`i == j`); for the generated canonical instances every node has a
    # distinct coordinate, so this is value-preserving there.
    def dist(i: int, j: int) -> float:
        x1, y1 = coords[i]
        x2, y2 = coords[j]
        if (round(x1, 2), round(y1, 2)) == (round(x2, 2), round(y2, 2)):
            return 0.1
        return round(math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2), 2)

    scenario_table = scenario_tables(instance["scenarios"], theta)
    scenario_by_id = {s["id"]: s for s in scenario_table}
    site_ids = [s["id"] for s in sites]
    max_scenario = max(scenario_by_id)
    max_attr = scenario_by_id[max_scenario]["attractiveness"]

    def dist_pow_term(i: int, j: int) -> float:
        return (dist(i, j) + 1.0) ** (-beta)

    u_c: Dict[int, float] = {}
    for i in customer_ids:
        u_c[i] = sum(c["attractiveness"] * dist_pow_term(i, c["id"]) for c in competitors)

    utility: Dict[Tuple[int, int, int], float] = {}
    for i in customer_ids:
        for s in sites:
            j = s["id"]
            base = dist_pow_term(i, j)
            for sc in scenario_table:
                utility[(i, j, sc["id"])] = sc["attractiveness"] * base

    phi: Dict[int, float] = {}
    for i in customer_ids:
        # phi[i] = sum_j max_r utility[(i, j, r)] (per-site,
        # per-scenario maximum; no dependence on scenario id order).
        phi[i] = sum(max(utility[(i, j, sc["id"])] for sc in scenario_table)
                     for j in site_ids)

    return ModelData(
        instance=instance, beta=beta, lam=lam, theta=theta, budget=budget,
        scenario_table=scenario_table, scenario_by_id=scenario_by_id,
        u_c=u_c, utility=utility, phi=phi, weight=weight,
        customer_ids=customer_ids, site_ids=site_ids,
    )
