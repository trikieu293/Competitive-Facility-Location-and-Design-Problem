#!/usr/bin/env python3
"""Deterministic WGS84 real-map & spherical-clustering benchmark CLI.

Measures:
  1. Passau Asian Restaurant corridor preset (budget sweep B=5..10 + B=12
     1-vs-2 restaurant crossover; raw vs clustered true objective, spherical
     weighted k-means time, TLA MILP time, exact branch-and-bound time).
  2. Passau Wider Corridor preset (99 -> <=40 clusters, B=8).
  3. Max-envelope synthetic Passau stress case (300 raw -> <=40 clusters,
     10 sites, 10 competitors, 4 scenarios, B=6, fixed seed 261226) checked
     against the 4.5 s solver time budget.

Offline and standalone (stdlib + SciPy/HiGHS via ``prototype/core``). Does not
touch the canonical 0-100 baseline, 2024 CSVs, or docs.

Usage (from repository root):
    python prototype/tools/wgs84_benchmark.py [--json PATH]
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROTO = Path(__file__).resolve().parent.parent
TOOLS = Path(__file__).resolve().parent
if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from core import geo as G  # noqa: E402
from core import solve as S  # noqa: E402
from core import wgs84_model as W  # noqa: E402
import cluster_reference as CR  # noqa: E402

SCHEMA = "cfldp.wgs84_benchmark.v1"
PASSAU_SNAPSHOT = PROTO / "data" / "passau_case_study.json"
SERVER_DEADLINE_S = 4.5


def _load_snapshot() -> Dict[str, Any]:
    return json.loads(PASSAU_SNAPSHOT.read_text(encoding="utf-8"))


def _solve_instance(
    raw_customers: List[Dict[str, Any]],
    sites: List[Dict[str, Any]],
    competitors: List[Dict[str, Any]],
    scenarios: List[Dict[str, Any]],
    params: Dict[str, Any],
    *,
    budget: int,
    run_exact: bool = True,
    time_limit_s: float = SERVER_DEADLINE_S,
) -> Dict[str, Any]:
    raw_clean = [
        {"id": c["id"], "latitude": c["latitude"], "longitude": c["longitude"], "weight": c["weight"]}
        for c in raw_customers
    ]
    t_cl0 = time.perf_counter()
    cl = CR.cluster_customers_wgs84(raw_clean, cap=40)
    cl_ms = (time.perf_counter() - t_cl0) * 1000.0
    raw_w = sum(c["weight"] for c in raw_clean)
    cl_w = sum(c["weight"] for c in cl["clusters"])

    raw_inst = {
        "schema": "cfldp.instance.v1",
        "customers": raw_clean,
        "controlled_sites": sites,
        "competitor_facilities": competitors,
        "scenarios": scenarios,
    }
    cl_inst = {
        "schema": "cfldp.instance.v1",
        "customers": cl["clusters"],
        "controlled_sites": sites,
        "competitor_facilities": competitors,
        "scenarios": scenarios,
    }

    m_raw = W.build_unscaled(
        raw_inst, params["beta"], params["lambda"], params["theta"], budget, params["distance_unit_km"]
    )
    m_cl = W.build_unscaled(
        cl_inst, params["beta"], params["lambda"], params["theta"], budget, params["distance_unit_km"]
    )
    sc_cl = W.build_scaled(m_cl)

    t_seg0 = time.perf_counter()
    segs = S.tla_segments(sc_cl, params["epsilon"])
    tla_seg_ms = (time.perf_counter() - t_seg0) * 1000.0

    tla = S.solve_tla_milp(sc_cl, segs, params["epsilon"], time_limit=time_limit_s)
    tla_sel = [[x["site"], x["scenario"]] for x in tla["selected"]]
    ev_tla_cl = S.evaluate_selection(m_cl, [(a, b) for a, b in tla_sel])
    ev_tla_raw = S.evaluate_selection(m_raw, [(a, b) for a, b in tla_sel])
    agg_diff_pct = (
        100.0 * (ev_tla_cl["true_objective"] - ev_tla_raw["true_objective"]) / ev_tla_raw["true_objective"]
        if ev_tla_raw["true_objective"] > 0.0 else 0.0
    )

    row: Dict[str, Any] = {
        "budget": budget,
        "raw_n": len(raw_clean),
        "clustered_n": len(cl["clusters"]),
        "raw_weight_sum": raw_w,
        "clustered_weight_sum": cl_w,
        "weight_conserved": raw_w == cl_w,
        "cluster_time_ms": round(cl_ms, 2),
        "tla_seg_time_ms": round(tla_seg_ms, 2),
        "tla_milp_time_ms": round(float(tla.get("milp_solve_time_ms", 0.0)), 2),
        "tla_status": tla.get("status"),
        "tla_selected": tla_sel,
        "facility_count": len(tla_sel),
        "tla_objective_clustered": round(ev_tla_cl["true_objective"], 6),
        "tla_objective_raw_at_sel": round(ev_tla_raw["true_objective"], 6),
        "agg_diff_pct_at_sel": round(agg_diff_pct, 4),
        "legacy_additive_raw_at_sel": round(ev_tla_raw["legacy_additive_metric"], 6),
    }

    exact_ms = 0.0
    if run_exact:
        ex_cl = S.solve_exact_exhaustive(m_cl, max_configurations=250_000, time_limit=time_limit_s)
        ex_sel = [[x["site"], x["scenario"]] for x in ex_cl.get("selected", [])]
        exact_ms = float(ex_cl.get("time_ms") or 0.0)
        row["exact_status"] = ex_cl.get("status")
        row["exact_time_ms"] = round(exact_ms, 2)
        row["exact_configurations"] = ex_cl.get("estimated_configurations")
        row["exact_selected_clustered"] = ex_sel
        row["exact_objective_clustered"] = (
            round(float(ex_cl["exact_objective"]), 6) if ex_cl.get("exact_objective") is not None else None
        )
        row["tla_matches_exact_clustered"] = sorted(map(tuple, tla_sel)) == sorted(map(tuple, ex_sel))

    row["server_solve_total_ms"] = round(tla_seg_ms + float(tla.get("milp_solve_time_ms", 0.0)) + exact_ms, 2)
    row["under_server_deadline"] = row["server_solve_total_ms"] < (SERVER_DEADLINE_S * 1000.0)
    return row


def run_benchmarks(seed: int = 261226) -> Dict[str, Any]:
    snap = _load_snapshot()
    sites = [{k: s[k] for k in ("id", "label", "latitude", "longitude")} for s in snap["controlled_sites"]]
    comps = [{k: c[k] for k in ("id", "label", "latitude", "longitude", "attractiveness")} for c in snap["competitor_facilities"]]
    scens = snap["scenarios"]
    params = snap["params"]

    # 1. Passau P-1 budget sweep (5..10 + 12 crossover)
    p1_sweep = []
    for B in (5, 6, 7, 8, 9, 10, 12):
        r = _solve_instance(snap["p1_starter"]["customers"], sites, comps, scens, params, budget=B, run_exact=True)
        # Also evaluate exact raw objective for the crossover story (1 vs 2 stores).
        raw_inst = {
            "schema": "cfldp.instance.v1",
            "customers": [{k: c[k] for k in ("id", "latitude", "longitude", "weight")} for c in snap["p1_starter"]["customers"]],
            "controlled_sites": sites,
            "competitor_facilities": comps,
            "scenarios": scens,
        }
        m_raw = W.build_unscaled(raw_inst, params["beta"], params["lambda"], params["theta"], B, params["distance_unit_km"])
        ex_raw = S.solve_exact_exhaustive(m_raw, max_configurations=250_000, time_limit=SERVER_DEADLINE_S)
        r["exact_objective_raw"] = round(float(ex_raw["exact_objective"]), 6)
        r["exact_selected_raw"] = [[x["site"], x["scenario"]] for x in ex_raw.get("selected", [])]
        r["facility_count_raw"] = len(r["exact_selected_raw"])
        p1_sweep.append(r)

    g_vals = []
    raw_inst_p1 = {
        "schema": "cfldp.instance.v1",
        "customers": [{k: c[k] for k in ("id", "latitude", "longitude", "weight")} for c in snap["p1_starter"]["customers"]],
        "controlled_sites": sites,
        "competitor_facilities": comps,
        "scenarios": scens,
    }
    m_p1 = W.build_unscaled(raw_inst_p1, params["beta"], params["lambda"], params["theta"], params["budget"], params["distance_unit_km"])
    g_vals = sorted(1.0 - math.exp(-params["lambda"] * u) for u in m_p1.u_c.values())

    # 2. Passau P-2 wider corridor (99 -> <=40 clusters, B=8)
    p2_row = _solve_instance(snap["p2_wide"]["customers"], sites, comps, scens, params, budget=8, run_exact=True)

    # 3. Synthetic max-envelope Passau stress (300 -> <=40 clusters, 10 sites, 10 comp, 4 scen, B=6)
    rng = random.Random(seed)
    cust300 = [
        {"id": f"c{i}", "latitude": G.q6(48.555 + rng.random() * 0.035),
         "longitude": G.q6(13.425 + rng.random() * 0.065), "weight": rng.randint(1, 5)}
        for i in range(1, 301)
    ]
    sites300 = [
        {"id": f"s{j}", "label": f"S{j}", "latitude": G.q6(48.558 + rng.random() * 0.028),
         "longitude": G.q6(13.430 + rng.random() * 0.055)}
        for j in range(1, 11)
    ]
    comps300 = [
        {"id": f"k{c}", "latitude": G.q6(48.560 + rng.random() * 0.025),
         "longitude": G.q6(13.432 + rng.random() * 0.050), "attractiveness": float(rng.randint(2, 5))}
        for c in range(1, 11)
    ]
    scens300 = [
        {"id": 1, "levels": [0, 0]},
        {"id": 2, "levels": [1, 0]},
        {"id": 3, "levels": [0, 1]},
        {"id": 4, "levels": [1, 1]},
    ]
    stress_params = {"beta": 1.0, "lambda": 1.0, "theta": 1.0, "budget": 6, "epsilon": 0.05, "distance_unit_km": 1.0}
    stress_row = _solve_instance(cust300, sites300, comps300, scens300, stress_params, budget=6, run_exact=True)

    return {
        "schema": SCHEMA,
        "python": platform.python_version(),
        "seed": seed,
        "server_deadline_s": SERVER_DEADLINE_S,
        "passau_p1_params": params,
        "passau_p1_g_uc_summary": {
            "min": round(g_vals[0], 4),
            "median": round(g_vals[len(g_vals) // 2], 4),
            "max": round(g_vals[-1], 4),
        },
        "passau_p1_budget_sweep": p1_sweep,
        "passau_p2_wide": p2_row,
        "synthetic_n300_stress": stress_row,
    }


def _print_table(report: Dict[str, Any]) -> None:
    g = report["passau_p1_g_uc_summary"]
    print(f"WGS84 Benchmark ({report['schema']}, Python {report['python']}, seed={report['seed']})")
    print(f"Passau P-1 active expansion g(u_c): min={g['min']} median={g['median']} max={g['max']}")
    print("CASE                RAW->CL   B   CL_MS  TLA_MS  EX_MS   CL_OBJ    RAW_OBJ   DIFF%  SELECTED (RAW)")
    print("-" * 100)
    for r in report["passau_p1_budget_sweep"]:
        tla_ms = r["tla_seg_time_ms"] + r["tla_milp_time_ms"]
        print(
            f"Passau P-1          {r['raw_n']:3}->{r['clustered_n']:2}  {r['budget']:2}  "
            f"{r['cluster_time_ms']:6.1f}  {tla_ms:6.1f}  {r.get('exact_time_ms', 0):5.1f}  "
            f"{r['tla_objective_clustered']:8.3f}  {r['exact_objective_raw']:8.3f}  "
            f"{r['agg_diff_pct_at_sel']:+6.2f}  {r['exact_selected_raw']}"
        )
    p2 = report["passau_p2_wide"]
    print(
        f"Passau P-2 (wide)   {p2['raw_n']:3}->{p2['clustered_n']:2}  {p2['budget']:2}  "
        f"{p2['cluster_time_ms']:6.1f}  {p2['tla_seg_time_ms'] + p2['tla_milp_time_ms']:6.1f}  "
        f"{p2.get('exact_time_ms', 0):5.1f}  {p2['tla_objective_clustered']:8.3f}  "
        f"{p2['tla_objective_raw_at_sel']:8.3f}  {p2['agg_diff_pct_at_sel']:+6.2f}  {p2['tla_selected']}"
    )
    st = report["synthetic_n300_stress"]
    print(
        f"Stress N=300        {st['raw_n']:3}->{st['clustered_n']:2}  {st['budget']:2}  "
        f"{st['cluster_time_ms']:6.1f}  {st['tla_seg_time_ms'] + st['tla_milp_time_ms']:6.1f}  "
        f"{st.get('exact_time_ms', 0):5.1f}  {st['tla_objective_clustered']:8.3f}  "
        f"{st['tla_objective_raw_at_sel']:8.3f}  {st['agg_diff_pct_at_sel']:+6.2f}  {st['tla_selected']}"
    )


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="WGS84 real-map & spherical clustering benchmark.")
    ap.add_argument("--seed", type=int, default=261226)
    ap.add_argument("--json", dest="json_path", default=None, help="Optional JSON output path ('-' for stdout)")
    args = ap.parse_args(argv)

    report = run_benchmarks(seed=args.seed)
    if args.json_path == "-":
        print(json.dumps(report, indent=2))
        return 0
    _print_table(report)
    if args.json_path:
        out = Path(args.json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"JSON written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
