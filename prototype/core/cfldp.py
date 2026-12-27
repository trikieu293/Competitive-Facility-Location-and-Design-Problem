"""Compatibility shim for the split CFLDP core modules (M1 + M2).

``core.cfldp`` used to be one monolithic module.  The codebase physically split it into
M1 (``core.bench``) and M2 (``core.solve``).  This shim re-exports every public
name of both modules so pre-existing imports (``from core import cfldp as C``,
``from core.cfldp import ...``) keep working unchanged.
"""

from __future__ import annotations

from . import bench as _bench
from . import solve as _solve
from .bench import (
    BISECTION_TOL, CFLDModelError, MAX_TLA_SEGMENTS_PER_CUSTOMER, ModelData,
    SCHEMA_INSTANCE, SCHEMA_METRICS, SCHEMA_SOLUTION, build_model,
    generate_instance, get_g, get_g_derivative, get_omega, get_omega_derivative,
    scenario_tables, validate_parameters,
)
from .solve import (
    EXACT_PRUNE_REL_MARGIN, BruteForceReferenceSearcher, ExactBoundData,
    ExactLimits, ExactSearchResult, ExactSearcherPort, HiGHSMilpAdapter,
    MilpOptions, MilpProblem, MilpResult, MilpSolverPort,
    PruningDfsExactSearcher, ScriptedMilpAdapter, _scipy_version,
    build_exact_bound_data, build_tla_milp_problem, count_configurations,
    equivalent_scenario_representatives, evaluate_selection, pwl_value,
    segments_to_json, solve_exact_exhaustive, solve_tla_milp,
    tla_milp_available, tla_segments,
)

_MODULES = (_bench, _solve)


def __getattr__(name: str):
    """Fallback: remaining module-level attributes of M1/M2 (e.g. imported stdlib names)."""
    for module in _MODULES:
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
