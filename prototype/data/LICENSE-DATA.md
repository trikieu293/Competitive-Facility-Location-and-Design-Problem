# Data Licenses & Attribution

This directory contains data artifacts under distinct licenses and provenance:

## 1. Historical 2024 Research Data — CC BY 4.0
- Files: `../../result_9.csv`, `../../result_15.csv`, `research_runs.json`
- License: **Creative Commons Attribution 4.0 International (CC BY 4.0)** — <https://creativecommons.org/licenses/by/4.0/>
- Author: Kieu Minh Tri (University of Passau, 2024 Master Seminar experiments, Gurobi solver runs).
- Notes: Copied verbatim with numeric coercion only in `research_runs.json`. The `Relative Error` columns reflect the legacy additive metric in `main.py::result` and are preserved unchanged for reproducibility. `result_15.csv` uses an inferred budget of 15 and retains its original 2024 timing values.

## 2. Passau Case Study OpenStreetMap Snapshot — ODbL 1.0
- Files: `passau_case_study.json`
- Data Source: **OpenStreetMap** via the public Overpass API — **Open Database License (ODbL 1.0)** — <https://www.openstreetmap.org/copyright>
- Attribution: `© OpenStreetMap contributors`
- Scope: Geographic coordinates and element IDs for University of Passau buildings, local companies/offices/hospitals, candidate venue `Viet Spice` (`node/12839558397`), and 20 competitor restaurants/bistros/fast-food venues come verbatim from OpenStreetMap.
- Model Proxies: Demand weights (`3–10`), competitor attractiveness scores (`2.5–5.0`), and three-attribute scenario levels/costs are **illustrative modeling proxies**, not measured footfall, revenue, or headcount.

## 3. Canonical Synthetic Benchmarks — CC BY 4.0
- Files: `instances/cfldp_n{30,80,120}_s{100,101}.json`, `precomputed_demo.json`
- License: **CC BY 4.0**
- Notes: Deterministically generated synthetic `0–100` Euclidean instances (`research_rng_v1`) and open-source SciPy/HiGHS + exhaustive-enumeration outputs (`NOT Gurobi research data`).
