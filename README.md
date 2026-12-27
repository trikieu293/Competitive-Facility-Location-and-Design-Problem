# Competitive Facility Location and Design Problem (CFLDP)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Research and computational companion for the **Competitive Facility Location and Design Problem (CFLDP)** under concave market expansion and discrete design scenarios, authored by **Kieu Minh Tri** (**University of Passau**).

This repository contains the mathematical models, open-source optimization and verification code, reproducible benchmark data, frozen 2024 baseline scripts, and the unified technical document. The interactive geographic web application is hosted separately at **[https://cfldp.kmtri.com/](https://cfldp.kmtri.com/)**.

- **Technical Report (PDF):** [`docs/CFLDP_Technical_Document.pdf`](docs/CFLDP_Technical_Document.pdf) — mathematical formulation, Tangent-Line Approximation (TLA) linearization, 2024 baseline experiments and errata, formal interval verification, Multinomial Logit (MNL) comparison, and the Passau WGS84 case study.
- **2024 Master Seminar Paper (PDF):** [`docs/KieuMinhTri_2024_CFLDP_Seminar_Public.pdf`](docs/KieuMinhTri_2024_CFLDP_Seminar_Public.pdf) — public redacted edition of the original University of Passau Master Seminar paper (July 2024).
- **Interactive Web Companion:** [https://cfldp.kmtri.com/](https://cfldp.kmtri.com/)

---

## Core Contributions

1. **Frozen 2024 Baseline Preservation:** Retains the original Master Seminar Python scripts (`main.py`, `TLA.py`, `exact.py`, `temp_model_for_fixing.py`, `CFLDP (old).py`) and historical Gurobi experiment CSV outputs (`result_9.csv`, `result_15.csv`), protected by SHA-256 verification and cross-platform line-ending pinning (`.gitattributes`).
2. **Open-Source Solver & Exact Enumeration Core (`prototype/core/`):** Replaces proprietary solver dependence with SciPy/HiGHS for the TLA mixed-integer linear program (MILP), paired with branch-and-bound exhaustive enumeration (`PruningDfsExactSearcher`) and a brute-force reference oracle (`BruteForceReferenceSearcher`) behind explicit adapter ports.
3. **Formal Interval Certificate Verifier (`prototype/core/certificate.py`):** Uses 60-digit outward-rounded `Decimal` interval arithmetic to test segment-level supergradient lower bounds and knot upper bounds on the piecewise-linear TLA envelope.
4. **Multinomial Logit Comparison Arm (`prototype/core/mnl.py`):** Implements an exact small-instance MNL comparator (`mnl_small`) kept strictly separate from the canonical concave market-expansion objective `ω(u)`.
5. **Geographic Extension & Case Study (`prototype/core/wgs84_model.py`, `prototype/data/passau_case_study.json`):** Extends the formulation to spherical WGS84 Haversine distances (`R = 6371.0088 km`), deterministic weighted spherical k-means aggregation (at most 40 non-empty centroids, weights conserved), and an OpenStreetMap-grounded Asian restaurant location study near the University of Passau.

---

## Canonical Benchmark Result (`0–100` Euclidean Grid)

Instance: **`N = 80, seed = 100, β = 1, λ = 1, θ = 1, budget = 5, ε = 5%`** (synthetic `0–100` grid; frozen canonical reference).

| Metric | Value | Scope & Notes |
|---|---|---|
| Exact optimum (verified by complete enumeration of all 56,428 budget-feasible configurations) | **29.0247** (`29.024730973595`) | Canonical `N = 80, seed = 100` instance only |
| Optimal selected design | `(79, 1), (65, 1), (54, 4)` | Budget used `5 / 5`; `3` facilities opened |
| TLA bound check at Customer 65 | ratio `1.2326` vs limit `1.05` | Refuted by 60-digit outward-rounded interval checker |
| PWL / ω ratio at selected utility | `1.1091` | Customer 65, canonical case |
| TLA segments (N=80, ε=5%) | 579 | Faithful port of the 2024 segmentation routine |
| Legacy additive relative error | **−4.517 %** | `(exact − legacy additive metric) / exact` |

---

## Passau WGS84 Case Study (OpenStreetMap Snapshot)

Built offline via `prototype/tools/extract_passau_case.py` under **ODbL 1.0** (`© OpenStreetMap contributors`) and stored at `prototype/data/passau_case_study.json`. Coordinates and venue identifiers come verbatim from OpenStreetMap; demand weights (`3–10`), competitor attractiveness scores (`2.5–5.0`), and three-attribute format costs/levels are **illustrative modeling proxies**, not measured sales or footfall.

- **Walkable lunchtime corridor (≤ 1.80 km from `48.5665° N, 13.4513° E`):** 87 POIs (17 university buildings + 70 offices/hospitals, total weight `W = 384`), aggregated into at most 40 non-empty spherical centroids (`40` for this snapshot).
- **Candidate sites (6):** `s1` Viet Spice (Innstr./Campus, `node/12839558397`), `s2` Innstr./Nikolakloster, `s3` Spitalhof/Klinikum, `s4` Neue Mitte/ZOB, `s5` Bahnhofstr./Hbf, `s6` Altstadt/Landratsamt.
- **Competitors (20):** 12 Asian restaurants/bistros + 8 nearby lunch/Mensa/Imbiss substitutes.
- **Calibration:** `β = 2.0`, `λ = 0.15`, `θ = 0.5`, `distance_unit_km = 0.25`, `ε = 0.05`, default `B = 8`; minimum scenario cost `5` enforces at most one opened restaurant for every `B ∈ {5, 6, 7, 8, 9}`.

| Case | Raw → Cl | Budget | Selection | Raw Obj | Clustered TLA Obj | Agg. Diff at Sel | Cluster ms | Solve ms |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Passau corridor | 87 → 40 | 5 | `s2` (Format 1) | 16.157 | 17.068 | +5.64 % | 206.7 | 36.3 |
| Passau corridor | 87 → 40 | 6 | `s2` (Format 2) | 19.547 | 20.591 | +5.34 % | 206.5 | 42.0 |
| Passau corridor | 87 → 40 | 7 | `s2` (Format 3) | 23.590 | 24.768 | +4.99 % | 195.2 | 45.0 |
| Passau corridor | 87 → 40 | **8** | **`s2` (Format 4)** | **26.909** | **28.181** | +4.72 % | 198.6 | 48.1 |
| Passau corridor | 87 → 40 | 9 | `s2` (Format 5) | 30.646 | 32.004 | +4.43 % | 201.4 | 59.0 |
| Passau corridor | 87 → 40 | 10 | `s2` (Format 6) | 34.837 | 36.274 | +4.12 % | 200.5 | 58.0 |
| Passau corridor | 87 → 40 | 12 | `s1` (F1) + `s4` (F3) | 38.266 | 39.293 | +3.15 % | 198.2 | 116.5 |
| Passau wide | 99 → 40 | 8 | `s4` (Format 4) | 27.030 | 27.112 | +0.31 % | 237.9 | 45.2 |
| Stress N=300 | 300 → 40 | 6 | `s3` (F4) + `s8` (F4) | 164.564 | 164.538 | −0.02 % | 864.0 | 72.1 |

For the primary Passau corridor (`B = 5..10, 12`), *Raw Obj* is the exhaustive exact raw optimum; for Passau wide and Stress N=300, *Raw Obj* evaluates the clustered TLA selection on raw demand. At `B = 12`, opening two smaller venues (`s1` Viet Spice + `s4` Neue Mitte/ZOB) overtakes one flagship (`s2` Format 6).

---

## 60-Second CLI Quickstart (Python 3.12+)

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m unittest discover -s prototype/tests -v
python prototype/tools/benchmark.py
python prototype/tools/wgs84_benchmark.py
python prototype/tools/claims_audit.py --pdf docs/CFLDP_Technical_Document.pdf
```

Optional data regeneration scripts:
- `python prototype/tools/build_data.py` — rebuilds `prototype/data/research_runs.json`, `precomputed_demo.json`, and canonical `0–100` instances.
- `python prototype/tools/extract_passau_case.py` — re-fetches the OpenStreetMap Overpass snapshot into `prototype/data/passau_case_study.json`.
- `python prototype/tools/cluster_reference.py --self-check` — verifies deterministic planar and spherical weighted k-means invariants.

---

## Documented Errata & Solver Separation

- **2024 potential-site notation:** The 2024 seminar text wrote `⌈|N|/3⌉`, whereas `main.py` implements `⌊N/3⌋`.
- **Legacy additive metric vs. true objective:** `main.py::result` sums per-facility capture terms independently (`∑_j w_i ω_i(u_{ijr})`), whereas the true objective evaluates `ω_i` at the summed utility (`∑_i w_i ω_i(∑_j u_{ijr} x_{jr})`). Historical `Relative Error` columns in `result_9.csv` and `result_15.csv` are retained verbatim and explicitly distinguished from true optimality gaps.
- **2024 Gurobi CSVs vs. open-source HiGHS runs:** Static historical outputs (`result_9.csv`, `result_15.csv`, `research_runs.json`) come from 2024 Gurobi experiments; all live scripts in `prototype/` execute open-source SciPy/HiGHS and exhaustive enumeration.
- **Exact MINLP & TLA ordering flags:** `exact.py:154` leaves `NonConvex=2` commented out; `main.py` and `TLA.py` leave ordering constraints `y_{il} ≥ y_{i,l+1}` commented out.
- **Optional `Results.xlsx`:** Excluded from version control; `prototype/core/pipeline.py` guards the 7 tracked frozen 2024 files unconditionally and verifies `Results.xlsx` whenever present locally.

---

## Repository Map

- [`docs/CFLDP_Technical_Document.pdf`](docs/CFLDP_Technical_Document.pdf) — unified technical report (model, solvers, errata, interval verifier, MNL comparator, Passau case study)
- [`docs/KieuMinhTri_2024_CFLDP_Seminar_Public.pdf`](docs/KieuMinhTri_2024_CFLDP_Seminar_Public.pdf) — original 2024 Master Seminar paper (public redacted edition)
- [`GLOSSARY.md`](GLOSSARY.md) — module and domain vocabulary
- `prototype/core/` — `bench.py`, `solve.py`, `cfldp.py`, `certificate.py`, `mnl.py`, `geo.py`, `wgs84_model.py`, `pipeline.py`
- `prototype/tools/` — `benchmark.py`, `wgs84_benchmark.py`, `build_data.py`, `cluster_reference.py`, `extract_passau_case.py`, `claims_audit.py`
- `prototype/data/` — `instances/*.json`, `research_runs.json`, `precomputed_demo.json`, `passau_case_study.json`, [`LICENSE-DATA.md`](prototype/data/LICENSE-DATA.md)
- `prototype/tests/` — offline Python unit and property-based verification suites
- `main.py`, `TLA.py`, `exact.py`, `temp_model_for_fixing.py`, `CFLDP (old).py`, `result_9.csv`, `result_15.csv` — frozen 2024 baseline scripts and historical CSV results

---

## Author & Licences

- **Author:** Kieu Minh Tri, University of Passau
- **Code:** **MIT License** ([`LICENSE`](LICENSE), © 2026 Kieu Minh Tri)
- **Research CSVs & Canonical Benchmarks:** **CC BY 4.0** ([`prototype/data/LICENSE-DATA.md`](prototype/data/LICENSE-DATA.md))
- **Passau Geographic POIs:** **ODbL 1.0** (`© OpenStreetMap contributors`)
