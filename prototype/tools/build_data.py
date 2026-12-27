"""Build prototype data files (research bundles, canonical instances, demo runs).

Usage (from repository root):
    python prototype/tools/build_data.py

Everything written here is derived either from the existing research CSV files
(clearly labelled as Gurobi research results) or computed live by
prototype/core/cfldp.py with open-source SciPy/HiGHS + exhaustive enumeration
(clearly labelled as prototype-computed).  No numbers are hand-written.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROTO = ROOT / "prototype"
sys.path.insert(0, str(PROTO))

from core.cfldp import (  # noqa: E402
    build_model, generate_instance, segments_to_json, solve_exact_exhaustive,
    solve_tla_milp, tla_segments, tla_milp_available,
)

DATA = PROTO / "data"
NUMERIC_FIELDS = [
    "N", "Seed", "Lambda", "Beta", "Theta", "Relative Error 5%", "TLA.Time 5%",
    "IP.Time 5%", "Total.TLA.Time 5%", "Relative Error 1%", "TLA.Time 1%",
    "IP.Time 1%", "Total.TLA.Time 1%", "Exact.Time", "Num.Facilities",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_csv(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            row = {}
            for key in NUMERIC_FIELDS:
                if key in raw and raw[key] != "":
                    val = float(raw[key])
                    row[key] = int(val) if key in ("N", "Seed", "Num.Facilities") and val.is_integer() else val
            rows.append(row)
    return rows


def summarise(rows: list[dict]) -> dict:
    ns = sorted({r["N"] for r in rows})
    per_n = []
    for n in ns:
        sub = [r for r in rows if r["N"] == n]
        def mean(key):
            return sum(float(r[key]) for r in sub) / len(sub)
        def maxv(key):
            return max(float(r[key]) for r in sub)
        def minv(key):
            return min(float(r[key]) for r in sub)
        per_n.append({
            "N": n, "count": len(sub),
            "mean_rel5": mean("Relative Error 5%"),
            "mean_rel1": mean("Relative Error 1%"),
            "max_rel5": maxv("Relative Error 5%"),
            "max_rel1": maxv("Relative Error 1%"),
            "min_rel5": minv("Relative Error 5%"),
            "min_rel1": minv("Relative Error 1%"),
            "neg_rel5": sum(1 for r in sub if r["Relative Error 5%"] < 0),
            "neg_rel1": sum(1 for r in sub if r["Relative Error 1%"] < 0),
            "exceed_rel5": sum(1 for r in sub if r["Relative Error 5%"] > 0.05 + 1e-12),
            "exceed_rel1": sum(1 for r in sub if r["Relative Error 1%"] > 0.01 + 1e-12),
            "mean_tla5": mean("TLA.Time 5%"),
            "mean_tla1": mean("TLA.Time 1%"),
            "mean_ip5": mean("IP.Time 5%"),
            "mean_ip1": mean("IP.Time 1%"),
            "mean_exact": mean("Exact.Time"),
            "min_tla5": minv("TLA.Time 5%"),
            "max_tla5": maxv("TLA.Time 5%"),
            "min_exact": minv("Exact.Time"),
            "max_exact": maxv("Exact.Time"),
        })
    return {"per_n": per_n, "n_values": ns, "seeds": sorted({r["Seed"] for r in rows})}


def build_research() -> None:
    datasets = []
    specs = [
        ("result_9", "result_9.csv", 9, "verified",
         "Rows use 3 facilities with cost 3 each (3 x 3 = 9). main.py uses budget 9 for the 2024 baseline experiment."),
        ("result_15", "result_15.csv", 15, "inferred",
         "Rows use 5 facilities with cost 3 each (5 x 3 = 15); exact times are far larger than result_9. No committed file contains budget 15, so the generating script was not committed. The current TLA.py/exact.py use budget 5, which would not force 5 facilities."),
    ]
    for ds_id, fname, budget, confidence, note in specs:
        path = ROOT / fname
        rows = parse_csv(path)
        datasets.append({
            "id": ds_id, "file": fname, "sha256": sha256(path),
            "row_count": len(rows),
            "inferred_budget": budget, "budget_confidence": confidence,
            "budget_evidence": note,
            "columns": list(rows[0].keys()),
            "num_facilities_observed": sorted({r["Num.Facilities"] for r in rows}),
            "summary": summarise(rows),
            "rows": rows,
        })
    out = {
        "schema": "cfldp.research_runs.v1",
        "provenance": {
            "source": "Existing repository CSV files (Gurobi research runs, 2024)",
            "note": "Rows are copied verbatim (numeric coercion only). Relative Error columns use the legacy additive metric in main.py::result (lines 471-486); do not treat them as true objective gaps.",
        },
        "datasets": datasets,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / "research_runs.json").open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


def build_canonical_instances() -> None:
    inst_dir = DATA / "instances"
    inst_dir.mkdir(parents=True, exist_ok=True)
    for n, seed in [(80, 100), (30, 100), (30, 101), (120, 100)]:
        inst = generate_instance(n, seed)
        inst["provenance"]["exported_by"] = "prototype/tools/build_data.py"
        with (inst_dir / f"cfldp_n{n}_s{seed}.json").open("w", encoding="utf-8", newline="\r\n") as fh:
            json.dump(inst, fh, indent=1)


def run_case(n: int, seed: int, budget: int, eps_list: list[float], run_exact: bool) -> dict:
    inst = generate_instance(n, seed)
    model = build_model(inst, 1.0, 1.0, 1.0, budget=budget)
    case = {
        "n_customer": n, "seed": seed, "beta": 1.0, "lambda": 1.0, "theta": 1.0,
        "budget": budget, "runs": [],
    }
    exact = None
    if run_exact:
        exact = solve_exact_exhaustive(model, max_configurations=1_000_000, time_limit=20.0)
        case["exact"] = {
            "status": exact["status"], "message": exact["message"],
            "estimated_configurations": exact.get("estimated_configurations"),
            "nodes_visited": exact.get("nodes_visited"),
            "time_ms": exact.get("time_ms"),
            "certified": exact.get("certified", False),
            "exact_objective": exact.get("exact_objective"),
            "selected": exact.get("selected", []),
            "solver": "prototype exhaustive enumeration (open source, certified for small instances)",
        }
    for eps in eps_list:
        tla_t0 = time.perf_counter()
        segs = tla_segments(model, eps)
        tla_ms = (time.perf_counter() - tla_t0) * 1000.0
        res = solve_tla_milp(model, segs, eps, time_limit=20.0)
        ev = res.get("evaluation") or {}
        entry = {
            "epsilon": eps,
            "solver": "SciPy milp / HiGHS (open source)",
            "solver_version": res.get("solver_version"),
            "status": res["status"],
            "message": res.get("message"),
            "mip_gap": res.get("mip_gap"),
            "tla_time_ms": round(tla_ms, 2),
            "milp_time_ms": round(res.get("milp_solve_time_ms", 0.0), 2),
            "selected": res["selected"],
            "milp_objective": res.get("milp_objective"),
            "true_objective": ev.get("true_objective"),
            "legacy_additive_metric": ev.get("legacy_additive_metric"),
            "budget_used": ev.get("budget_used"),
            "facility_count": ev.get("facility_count"),
            "metrics": {},
        }
        if exact and exact.get("certified") and exact.get("exact_objective"):
            ex = exact["exact_objective"]
            entry["metrics"] = {
                "exact_objective": ex,
                "relative_error_true": (ex - ev["true_objective"]) / ex,
                "relative_error_legacy_additive": (ex - ev["legacy_additive_metric"]) / ex,
                "milp_bound_overestimate": (res["milp_objective"] - ev["true_objective"]) / ev["true_objective"],
            }
        case["runs"].append(entry)
    return case


def build_precomputed_demo() -> None:
    if not tla_milp_available():
        print("SciPy MILP unavailable; skipping precomputed demo (live solver will show an error).")
        return
    cases = []
    for (n, seed, budget, eps_list, run_exact) in [
        (80, 100, 5, [0.05, 0.01], True),
        (80, 100, 9, [0.05, 0.01], False),
        (80, 100, 15, [0.05], False),
        (30, 100, 5, [0.05, 0.01], True),
        (30, 100, 9, [0.05, 0.01], True),
    ]:
        print(f"Precomputing N={n} seed={seed} budget={budget} eps={eps_list} exact={run_exact} ...")
        cases.append(run_case(n, seed, budget, eps_list, run_exact))
    out = {
        "schema": "cfldp.precomputed_demo.v1",
        "provenance": {
            "label": "Prototype-computed demo (NOT Gurobi research data)",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "solver": "prototype/core/cfldp.py: TLA segmentation port + SciPy HiGHS MILP; exact by exhaustive enumeration",
            "note": "Research Gurobi numbers live in data/research_runs.json. These demo cases are reproducible with tools/build_data.py and do not depend on a Gurobi licence.",
        },
        "cases": cases,
    }
    with (DATA / "precomputed_demo.json").open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    build_research()
    build_canonical_instances()
    build_precomputed_demo()
    print("Wrote data/research_runs.json, data/instances/*.json, data/precomputed_demo.json")
