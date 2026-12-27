# Architecture Glossary

Canonical domain and module vocabulary for the Competitive Facility Location and Design Problem (`cfldp`) research and verification companion.

- **`SolverModel`**: Runtime-checkable `typing.Protocol` in `prototype/core/solve.py` satisfied by both canonical `ModelData` (`0–100` planar Euclidean) and `WGS84Model` (latitude/longitude Haversine with `distance_unit_km`), decoupling exact search, TLA MILP solving, and bound computation from coordinate representations.
- **`SolveBudgets`**: Immutable budget configuration controlling MILP wall-clock limits, exact-search wall-clock and configuration limits, gap tolerances, and optional exact enumeration.
- **`SolveOutcome`**: Structured return value containing selected facilities, TLA and exact statuses, limit reasons in canonical `LIMIT_REASON_ORDER`, and metrics derived from `METRIC_DEFINITIONS`.
- **`MilpSolverPort`**: Solver adapter seam in `prototype/core/solve.py` separating orchestration from the MILP engine; production uses `HiGHSMilpAdapter`, and deterministic failure/status tests inject `ScriptedMilpAdapter`.
- **`ExactSearcherPort`**: Exact-search adapter seam in `prototype/core/solve.py` implemented by `PruningDfsExactSearcher` (production branch-and-bound) and `BruteForceReferenceSearcher` (reference oracle for invariant and bound checks).
- **`WGS84Model`**: Geographic extension in `prototype/core/wgs84_model.py` using spherical Haversine distances (`R = 6371.0088 km`), scale factor `distance_unit_km`, and per-customer rescaling (`U' = U / phi_i`, `lambda_i = lambda * phi_i`, `phi'_i = 1`).
- **`Interval Certificate Verifier`**: Outward-rounded 60-digit `Decimal` verifier in `prototype/core/certificate.py` checking segment-level supergradient lower bounds and knot upper bounds of the TLA piecewise-linear envelope.
- **`MNL Comparison Arm`**: Small-instance Multinomial Logit comparator (`prototype/core/mnl.py`, `mnl_small`) evaluated separately from the canonical concave market-expansion objective `omega(u)`.
- **`Canonical 0–100 Instance`**: Frozen reference benchmark family (`0–100` Euclidean coordinates, canonical `N=80, seed=100, budget=5, epsilon=0.05` exact optimum `29.024730973595`) used for regression, verification, and reproducibility checks.
