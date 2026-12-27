#!/usr/bin/env python3
"""True-objective benchmark for the CFLDP prototype exact solver (task 9).

Standalone: standard library + ``prototype/core/cfldp.py`` only.  It does not
read or write the 2024 research CSVs (``result_9.csv``, ``result_15.csv``) or
``Results.xlsx``, and it does not modify documentation.  Results are printed
as a table on stdout and can optionally be written as JSON with ``--json
PATH`` (``--json -`` prints the JSON instead of the table).

Examples (run from the nested repository root):

    python prototype/tools/benchmark.py --help
    python prototype/tools/benchmark.py --n 60 --seed 100 --budget 9 \
        --exact-cap 2500000 --time-limit 10
    python prototype/tools/benchmark.py --case 9:100:5 --case 30:100:5 \
        --case 80:100:5 --exact-cap 2500000 --time-limit 10
    python prototype/tools/benchmark.py --n 60 --seed 100 --budget 9 \
        --exact-cap 2500000 --time-limit 600 --reference

``--reference`` additionally runs a plain exhaustive DFS over every
budget-feasible assignment with every scenario label and no bound pruning
(the pre-bound algorithm, kept here only as an independent benchmark
baseline) and reports whether it agrees with the bound-enabled result.

Reported columns per case: ``status``, ``certified``, ``exact_objective``
(when optimal), ``nodes_visited``, ``pruned_nodes``, ``bound_checks``,
``leaves_evaluated``, ``time_ms`` and ``optimal_and_under_time_limit``
(``status == "optimal"`` and ``time_ms < time_limit * 1000``).
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parent
_PROTOTYPE_DIR = _TOOLS_DIR.parent
if str(_PROTOTYPE_DIR) not in sys.path:
    sys.path.insert(0, str(_PROTOTYPE_DIR))

from core import cfldp as C  # noqa: E402


def _parse_case(text: str):
    parts = text.replace(",", ":").split(":")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"invalid case {text!r}; expected N:SEED:BUDGET (e.g. 60:100:9)")
    try:
        n, seed, budget = (int(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid case {text!r}: {exc}") from exc
    return (n, seed, budget)


def reference_exhaustive(model, time_limit: float = 900.0):
    """Plain exhaustive DFS: every scenario label, no bound pruning, no dedupe.

    This mirrors the pre-task-9 ``solve_exact_exhaustive`` DFS (same objective
    formula and traversal order) and is used only as an independent benchmark
    baseline for ``--reference``.
    """
    t0 = time.perf_counter()
    scenario_ids = [s["id"] for s in model.scenario_table]
    customer_ids = model.customer_ids
    weights = model.weight
    u_c = model.u_c
    lam = model.lam
    util_vec = {
        (j, r): [model.utility[(i, j, r)] for i in customer_ids]
        for j in model.site_ids for r in scenario_ids
    }
    n_cust = len(customer_ids)
    n_sites = len(model.site_ids)
    current = [0.0] * n_cust
    best_obj = -1.0
    best_choice = []
    nodes = 0
    complete = True
    choice = []

    def objective(cur):
        total = 0.0
        for k in range(n_cust):
            i = customer_ids[k]
            uc = u_c[i]
            u = cur[k] + uc
            if u != 0:
                total += weights[i] * (1.0 - math.exp(-lam * u)) * (1.0 - uc / u)
        return total

    def dfs(idx: int, remaining: int) -> None:
        nonlocal best_obj, best_choice, nodes, complete
        if not complete:
            return
        nodes += 1
        if nodes % 2048 == 0 and (time.perf_counter() - t0) > time_limit:
            complete = False
            return
        if idx == n_sites:
            val = objective(current)
            if val > best_obj:
                best_obj = val
                best_choice = list(choice)
            return
        j = model.site_ids[idx]
        dfs(idx + 1, remaining)          # site j not opened
        if not complete:
            return
        for r in scenario_ids:
            cost = model.scenario_by_id[r]["cost"]
            if cost > remaining:
                continue
            vec = util_vec[(j, r)]
            for k in range(n_cust):
                current[k] += vec[k]
            choice.append((j, r))
            dfs(idx + 1, remaining - cost)
            choice.pop()
            for k in range(n_cust):
                current[k] -= vec[k]
            if not complete:
                return

    dfs(0, model.budget)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "status": "optimal" if complete else "limit",
        "certified": bool(complete),
        "exact_objective": best_obj if best_choice else None,
        "selected": [[j, r] for (j, r) in best_choice],
        "nodes_visited": nodes,
        "time_ms": elapsed_ms,
        "estimated_configurations": C.count_configurations(
            n_sites, model.budget, [s["cost"] for s in model.scenario_table]),
    }


def run_case(n: int, seed: int, budget: int, args) -> dict:
    model = C.build_model(
        C.generate_instance(n, seed), args.beta, args.lam, args.theta, budget=budget)
    wall0 = time.perf_counter()
    res = C.solve_exact_exhaustive(
        model, max_configurations=args.exact_cap, time_limit=args.time_limit)
    wall_ms = (time.perf_counter() - wall0) * 1000.0
    time_ms = res.get("time_ms")
    under = bool(time_ms is not None and time_ms < args.time_limit * 1000.0)
    row = {
        "n": n, "seed": seed, "budget": budget,
        "beta": args.beta, "lam": args.lam, "theta": args.theta,
        "exact_cap": args.exact_cap,
        "time_limit_s": args.time_limit,
        "status": res.get("status"),
        "certified": bool(res.get("certified", False)),
        "exact_objective": res.get("exact_objective"),
        "estimated_configurations": res.get("estimated_configurations"),
        "nodes_visited": res.get("nodes_visited"),
        "pruned_nodes": res.get("pruned_nodes"),
        "bound_checks": res.get("bound_checks"),
        "leaves_evaluated": res.get("leaves_evaluated"),
        "scenario_representatives": res.get("scenario_representatives"),
        "time_ms": time_ms,
        "wall_ms": round(wall_ms, 3),
        "status_optimal": res.get("status") == "optimal",
        "time_ms_under_limit": under,
        "optimal_and_under_time_limit": bool(res.get("status") == "optimal" and under),
        "selected": [[s["site"], s["scenario"]] for s in res.get("selected", [])],
        "message": res.get("message"),
        "solver_version": res.get("solver_version"),
    }
    if args.reference:
        ref_lim = args.reference_time_limit if args.reference_time_limit is not None else 900.0
        ref = reference_exhaustive(model, time_limit=ref_lim)
        row["reference"] = ref
        if ref["status"] == "optimal" and row["status"] == "optimal":
            row["reference_abs_objective_delta"] = abs(
                ref["exact_objective"] - row["exact_objective"])
            row["reference_matches"] = bool(
                row["reference_abs_objective_delta"] <= 1e-9
                and sorted(map(tuple, row["selected"]))
                == sorted(tuple(s) for s in ref["selected"]))
    return row


def format_table(rows) -> str:
    header = ("CASE", "STATUS", "CERT", "EXACT_OBJECTIVE", "NODES", "PRUNED",
              "BOUND_CHK", "LEAVES", "TIME_MS", "OPT_<TL", "SELECTED")
    body = []
    for r in rows:
        body.append((
            f"N={r['n']} seed={r['seed']} B={r['budget']}",
            str(r["status"]),
            str(r["certified"]),
            "None" if r["exact_objective"] is None else f"{r['exact_objective']:.12f}",
            str(r["nodes_visited"]),
            str(r["pruned_nodes"]),
            str(r["bound_checks"]),
            str(r["leaves_evaluated"]),
            "n/a" if r["time_ms"] is None else f"{r['time_ms']:.1f}",
            str(r["optimal_and_under_time_limit"]),
            " ".join(f"({j},{rr})" for j, rr in r["selected"]) or "-",
        ))
    widths = [len(h) for h in header]
    for row in body:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    lines = ["  ".join(h.ljust(widths[i]) for i, h in enumerate(header)).rstrip(),
             "  ".join("-" * widths[i] for i in range(len(header)))]
    for row in body:
        lines.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip())
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="benchmark.py",
        description=(
            "True-objective benchmark of the CFLDP prototype exact solver "
            "(exhaustive DFS with an admissible upper bound). Standalone: does not "
            "read or write result_9.csv / result_15.csv / Results.xlsx or docs."
        ),
        epilog=(
            "Example: python prototype/tools/benchmark.py --n 60 --seed 100 --budget 9 "
            "--exact-cap 2500000 --time-limit 10"
        ),
    )
    p.add_argument("--n", type=int, default=None, help="number of customers (use with --seed and --budget)")
    p.add_argument("--seed", type=int, default=None, help="instance seed (use with --n and --budget)")
    p.add_argument("--budget", type=int, default=None, help="budget (use with --n and --seed)")
    p.add_argument("--case", action="append", type=_parse_case, default=[], metavar="N:SEED:BUDGET",
                   help="benchmark case; repeatable (alternative to --n/--seed/--budget)")
    p.add_argument("--beta", type=float, default=1.0, help="distance decay beta (default 1.0)")
    p.add_argument("--lam", "--lambda", dest="lam", type=float, default=1.0,
                   help="lambda of g(u) = 1 - exp(-lambda u) (default 1.0)")
    p.add_argument("--theta", type=float, default=1.0, help="attractiveness scaling theta (default 1.0)")
    p.add_argument("--exact-cap", type=int, default=250_000,
                   help="max_configurations passed to solve_exact_exhaustive (default 250000)")
    p.add_argument("--time-limit", type=float, default=10.0,
                   help="time_limit seconds passed to solve_exact_exhaustive (default 10.0)")
    p.add_argument("--reference", action="store_true",
                   help="also run the no-bound, no-symmetry reference exhaustive DFS and compare")
    p.add_argument("--reference-time-limit", type=float, default=900.0,
                   help="time limit (s) for the --reference run (default 900)")
    p.add_argument("--json", dest="json_path", default=None, metavar="PATH",
                   help="write JSON results to PATH; '-' prints the JSON to stdout instead of the table")
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cases = list(args.case)
    single = (args.n, args.seed, args.budget)
    if any(v is not None for v in single):
        if any(v is None for v in single):
            parser.error("--n, --seed and --budget must be given together (or use --case N:SEED:BUDGET)")
        cases.append(single)
    if not cases:
        parser.error("no case requested: pass --n/--seed/--budget or --case N:SEED:BUDGET")
    if args.time_limit <= 0:
        parser.error("--time-limit must be positive")

    rows = [run_case(n, seed, budget, args) for (n, seed, budget) in cases]
    payload = {
        "schema": "cfldp.benchmark.v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "script": "prototype/tools/benchmark.py",
        "core": "prototype/core/cfldp.py",
        "params": {
            "beta": args.beta, "lam": args.lam, "theta": args.theta,
            "exact_cap": args.exact_cap, "time_limit": args.time_limit,
            "reference": bool(args.reference),
            "reference_time_limit": args.reference_time_limit if args.reference else None,
        },
        "cases": rows,
    }

    if args.json_path == "-":
        print(json.dumps(payload, indent=2))
        return 0

    print("CFLDP prototype true-objective benchmark (exhaustive DFS with admissible upper bound)")
    print(f"parameters: beta={args.beta} lambda={args.lam} theta={args.theta} "
          f"exact_cap={args.exact_cap} time_limit={args.time_limit}s")
    print(format_table(rows))
    for r in rows:
        tag = f"N={r['n']} seed={r['seed']} B={r['budget']}"
        if r["optimal_and_under_time_limit"]:
            print(f"VERDICT {tag}: status=optimal certified=True time_ms={r['time_ms']:.1f} "
                  f"< {r['time_limit_s'] * 1000:.0f} ms -> certified within the time limit")
        else:
            print(f"VERDICT {tag}: NOT certified within the time limit "
                  f"(status={r['status']} time_ms={r['time_ms'] if r['time_ms'] is None else round(r['time_ms'], 1)} "
                  f"limit_ms={r['time_limit_s'] * 1000:.0f})")
        if args.reference and "reference" in r:
            ref = r["reference"]
            print(f"REFERENCE {tag} (no bound, no symmetry, all scenario labels): "
                  f"status={ref['status']} exact_objective={ref['exact_objective']!r} "
                  f"nodes={ref['nodes_visited']} time_ms={ref['time_ms']:.1f}")
            if "reference_matches" in r:
                print(f"REFERENCE-MATCH {tag}: {r['reference_matches']} "
                      f"(abs objective delta {r['reference_abs_objective_delta']:.3e})")
    if args.json_path:
        out = Path(args.json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"JSON written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
