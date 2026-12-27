"""Tests: M2 physical split + internal solver ports.

Covers the internal solver adapter seams:
* M1 ``core.bench`` / M2 ``core.solve`` split with ``core.cfldp`` as compat shim;
* ``MilpSolverPort``: ``build_tla_milp_problem`` value object, ``HiGHSMilpAdapter``
  (same numerical problem / same optimum as the legacy path) and
  ``ScriptedMilpAdapter`` (deterministic status / gap / time-limit / incumbent
  contract tests, never fabricating an "optimal" label);
* ``ExactSearcherPort``: ``PruningDfsExactSearcher`` and
  ``BruteForceReferenceSearcher`` agree on the optimum; cap -> skipped and
  time-limit -> limit are honest (``certified: False``); legacy dict key sets
  unchanged.

Run from the repository root:
    python -m unittest prototype.tests.test_n21_ports -v
"""

from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "prototype"))

from core import bench, cfldp as C, solve  # noqa: E402

OPTIMAL_KEYS = {
    "status", "message", "estimated_configurations", "nodes_visited",
    "pruned_nodes", "bound_checks", "leaves_evaluated",
    "scenario_representatives", "time_ms", "selected", "exact_objective",
    "evaluation", "certified", "solver_version",
}
SKIPPED_KEYS = {"status", "message", "estimated_configurations", "selected", "exact_objective"}
LIMIT_KEYS = {
    "status", "message", "estimated_configurations", "nodes_visited",
    "pruned_nodes", "bound_checks", "leaves_evaluated",
    "scenario_representatives", "time_ms", "selected", "exact_objective",
    "certified",
}


def model_of(n: int = 12, seed: int = 100, budget: int = 5):
    return bench.build_model(bench.generate_instance(n, seed), 1.0, 1.0, 1.0, budget)


def _same_selection(a, b) -> bool:
    return sorted((s["site"], s["scenario"]) for s in a) == sorted((s["site"], s["scenario"]) for s in b)


class TestM2ModuleSplit(unittest.TestCase):
    def test_m1_m2_modules_and_compat_shim(self):
        # M1 owns the generator / formulas / model; M2 owns the solvers.
        for name in ("generate_instance", "scenario_tables", "get_g", "get_g_derivative",
                     "get_omega", "get_omega_derivative", "ModelData",
                     "validate_parameters", "build_model", "CFLDModelError"):
            self.assertTrue(hasattr(bench, name), f"bench missing {name}")
        for name in ("tla_segments", "pwl_value", "segments_to_json", "evaluate_selection",
                     "tla_milp_available", "solve_tla_milp", "count_configurations",
                     "equivalent_scenario_representatives", "build_exact_bound_data",
                     "solve_exact_exhaustive", "MilpSolverPort", "HiGHSMilpAdapter",
                     "ScriptedMilpAdapter", "ExactSearcherPort",
                     "PruningDfsExactSearcher", "BruteForceReferenceSearcher"):
            self.assertTrue(hasattr(solve, name), f"solve missing {name}")
        # Solver names are NOT defined in M1 (physical split, not a re-export).
        for name in ("tla_segments", "solve_tla_milp", "solve_exact_exhaustive",
                     "evaluate_selection", "build_exact_bound_data"):
            self.assertFalse(hasattr(bench, name), f"bench unexpectedly defines {name}")
        # The compatibility shim re-exports the same objects.
        self.assertIs(C.build_model, bench.build_model)
        self.assertIs(C.ModelData, bench.ModelData)
        self.assertIs(C.tla_segments, solve.tla_segments)
        self.assertIs(C.solve_tla_milp, solve.solve_tla_milp)
        self.assertIs(C.solve_exact_exhaustive, solve.solve_exact_exhaustive)
        self.assertIs(C.HiGHSMilpAdapter, solve.HiGHSMilpAdapter)
        self.assertEqual(C.solve_exact_exhaustive.__module__, "core.solve")
        self.assertEqual(bench.build_model.__module__, "core.bench")

    def test_public_signatures_preserved(self):
        self.assertEqual(list(inspect.signature(solve.solve_tla_milp).parameters)[:4],
                         ["model", "segments", "epsilon", "time_limit"])
        self.assertEqual(list(inspect.signature(solve.solve_exact_exhaustive).parameters)[:3],
                         ["model", "max_configurations", "time_limit"])
        self.assertEqual(list(inspect.signature(solve.evaluate_selection).parameters),
                         ["model", "selected"])
        self.assertEqual(list(inspect.signature(solve.tla_segments).parameters),
                         ["model", "epsilon"])

    def test_shim_import_styles(self):
        ns: dict = {}
        exec("from core.cfldp import build_model, solve_tla_milp, ModelData", ns)
        self.assertIs(ns["build_model"], bench.build_model)
        self.assertIs(ns["solve_tla_milp"], solve.solve_tla_milp)
        self.assertIs(ns["ModelData"], bench.ModelData)


class TestMilpSolverPort(unittest.TestCase):
    def test_default_solver_is_highs_adapter(self):
        self.assertEqual(solve.DEFAULT_MILP_SOLVER, solve.HiGHSMilpAdapter)
        self.assertEqual(solve.DEFAULT_EXACT_SEARCHER, solve.PruningDfsExactSearcher)
        self.assertIsInstance(solve.HiGHSMilpAdapter(), solve.MilpSolverPort)
        self.assertIsInstance(solve.ScriptedMilpAdapter([]), solve.MilpSolverPort)

    def test_build_tla_milp_problem_shape_and_values(self):
        model = model_of()
        segs = solve.tla_segments(model, 0.05)
        p = solve.build_tla_milp_problem(model, segs)
        n_sites, n_scen = len(model.site_ids), len(model.scenario_table)
        n_cust = len(model.customer_ids)
        self.assertIsInstance(p, solve.MilpProblem)
        self.assertIsInstance(p.c_obj, list)
        self.assertEqual(p.n_x, n_sites * n_scen)
        self.assertEqual(p.n_y, sum(segs["l_dict"][i] for i in model.customer_ids))
        self.assertEqual(p.n_vars, p.n_x + p.n_y)
        self.assertEqual(p.n_constraints, n_cust + n_sites + 1)
        self.assertEqual(len(p.c_obj), p.n_vars)
        self.assertEqual(len(p.integrality), p.n_vars)
        self.assertEqual(p.integrality[:p.n_x], [1.0] * p.n_x)
        self.assertEqual(p.integrality[p.n_x:], [0.0] * p.n_y)
        self.assertEqual(p.lb, [0.0] * p.n_vars)
        self.assertEqual(p.ub, [1.0] * p.n_vars)
        self.assertEqual(len(p.rows), len(p.cols))
        self.assertEqual(len(p.rows), len(p.vals))
        self.assertTrue(all(0 <= r < p.n_constraints for r in p.rows))
        self.assertTrue(all(0 <= c < p.n_vars for c in p.cols))
        self.assertEqual(len(p.con_lb), p.n_constraints)
        self.assertEqual(len(p.con_ub), p.n_constraints)
        # objective on y: -w_i * a_il * b_il
        for idx, (i, l) in enumerate(p.y_index):
            self.assertEqual(p.c_obj[p.n_x + idx],
                             -model.weight[i] * segs["a_dict"][(i, l)] * segs["b_dict"][(i, l)])
        # one-design-per-site rows then the budget row (last)
        self.assertEqual(p.con_ub[-1], float(model.budget))
        self.assertEqual(p.con_lb[-1], float("-inf"))

    def test_scripted_adapter_status_taxonomy_no_incumbent(self):
        model = model_of()
        segs = solve.tla_segments(model, 0.05)
        for status in ("time_or_iteration_limit", "infeasible", "unbounded", "error"):
            with self.subTest(status=status):
                adapter = solve.ScriptedMilpAdapter([
                    {"status": status, "message": f"mock {status}", "x": None,
                     "solver_version": "mock-1"}])
                out = solve.solve_tla_milp(model, segs, 0.05, time_limit=1.25,
                                           milp_solver=adapter)
                self.assertEqual(out["status"], status)
                self.assertEqual(out["message"], f"mock {status}")
                self.assertEqual(out["selected"], [])
                self.assertIsNone(out["milp_objective"])
                self.assertNotIn("evaluation", out)
                self.assertEqual(out["solver_version"], "mock-1")
                self.assertIsInstance(out["tla_build_time_ms"], float)
                self.assertIsInstance(out["milp_solve_time_ms"], float)
                # option propagation: the injected time limit reaches the port
                self.assertEqual(len(adapter.calls), 1)
                _problem, options = adapter.calls[0]
                self.assertEqual(options.time_limit, 1.25)
                self.assertEqual(options.mip_rel_gap, 1e-9)

    def test_scripted_adapter_time_limited_incumbent_is_evaluated_not_optimal(self):
        model = model_of()
        segs = solve.tla_segments(model, 0.05)
        problem = solve.build_tla_milp_problem(model, segs)
        j, r = problem.x_index[0]
        x = [0.0] * problem.n_vars
        x[0] = 1.0
        adapter = solve.ScriptedMilpAdapter([
            solve.MilpResult(status="time_or_iteration_limit", message="mock incumbent",
                             fun=None, x=x, mip_gap=0.25, mip_node_count=7,
                             solver_version="mock")])
        out = solve.solve_tla_milp(model, segs, 0.05, time_limit=0.5, milp_solver=adapter)
        self.assertEqual(out["status"], "time_or_iteration_limit")  # never relabelled optimal
        self.assertEqual(len(out["selected"]), 1)
        self.assertEqual((out["selected"][0]["site"], out["selected"][0]["scenario"]), (j, r))
        self.assertEqual(out["mip_gap"], 0.25)
        self.assertEqual(out["mip_node_count"], 7)
        ev = out["evaluation"]
        self.assertEqual(ev["facility_count"], 1)
        self.assertEqual(ev["budget_used"], model.scenario_by_id[r]["cost"])
        for row in ev["per_customer"]:
            self.assertIn("pwl_value", row)
        self.assertAlmostEqual(
            out["selected_pwl_total"],
            sum(model.weight[row["customer"]] * row["pwl_value"] for row in ev["per_customer"]),
            delta=1e-12)
        self.assertIsNone(out["milp_objective"])  # fun=None -> no fabricated bound

    def test_scripted_adapter_invalid_and_overbudget_incumbents(self):
        model = model_of(budget=1)
        segs = solve.tla_segments(model, 0.05)
        problem = solve.build_tla_milp_problem(model, segs)
        # over-budget single selection: first scenario costs more than budget=1
        j, r = next((j, r) for (j, r) in problem.x_index
                    if model.scenario_by_id[r]["cost"] > 1)
        x = [0.0] * problem.n_vars
        x[problem.x_index.index((j, r))] = 1.0
        out = solve.solve_tla_milp(model, segs, 0.05,
                                   milp_solver=solve.ScriptedMilpAdapter([
                                       {"status": "optimal", "message": "mock", "x": x}]))
        self.assertEqual(out["status"], "invalid_solution")

        # duplicate site: two scenario labels for the same site
        model2 = model_of()
        segs2 = solve.tla_segments(model2, 0.05)
        p2 = solve.build_tla_milp_problem(model2, segs2)
        same_site = [idx for idx, (jj, _r) in enumerate(p2.x_index)
                     if jj == model2.site_ids[0]]
        self.assertGreaterEqual(len(same_site), 2)
        x2 = [0.0] * p2.n_vars
        for idx in same_site[:2]:
            x2[idx] = 1.0
        out2 = solve.solve_tla_milp(model2, segs2, 0.05,
                                    milp_solver=solve.ScriptedMilpAdapter([
                                        {"status": "optimal", "message": "mock", "x": x2}]))
        self.assertEqual(out2["status"], "invalid_solution")

    def test_scripted_adapter_exhaustion_raises(self):
        model = model_of()
        segs = solve.tla_segments(model, 0.05)
        adapter = solve.ScriptedMilpAdapter([])
        with self.assertRaises(RuntimeError):
            solve.solve_tla_milp(model, segs, 0.05, milp_solver=adapter)

    @unittest.skipUnless(solve.tla_milp_available(), "SciPy/HiGHS not installed")
    def test_highs_adapter_matches_direct_port_call(self):
        model = model_of()
        segs = solve.tla_segments(model, 0.05)
        out = solve.solve_tla_milp(model, segs, 0.05, time_limit=10.0)
        self.assertEqual(out["status"], "optimal")
        self.assertTrue(out["selected"])
        self.assertEqual(out["solver_version"], solve._scipy_version())
        self.assertIn("mip_gap", out)
        self.assertIn("mip_node_count", out)
        # upper-bound property: PWL objective >= true objective of the selection
        self.assertGreaterEqual(out["milp_objective"],
                                out["evaluation"]["true_objective"] - 1e-9 * abs(out["milp_objective"]))
        self.assertAlmostEqual(out["milp_objective"], out["selected_pwl_total"], delta=1e-6)
        # direct port call on the same problem value gives the same optimum
        problem = solve.build_tla_milp_problem(model, segs)
        result = solve.HiGHSMilpAdapter().solve(problem, solve.MilpOptions(time_limit=10.0))
        self.assertEqual(result.status, "optimal")
        self.assertEqual(result.solver_version, solve._scipy_version())
        self.assertAlmostEqual(result.fun, -out["milp_objective"], delta=1e-9 * abs(out["milp_objective"]))
        self.assertIsNotNone(result.x)
        self.assertEqual(len(result.x), problem.n_vars)
        # the selection derived from result.x is the same as solve_tla_milp's
        sel = [(j, r) for idx, (j, r) in enumerate(problem.x_index) if result.x[idx] > 0.5]
        self.assertEqual(sorted(sel), sorted((s["site"], s["scenario"]) for s in out["selected"]))


class TestExactSearcherPort(unittest.TestCase):
    def test_pruning_port_direct_result(self):
        model = model_of()
        self.assertIsInstance(solve.PruningDfsExactSearcher(), solve.ExactSearcherPort)
        res = solve.PruningDfsExactSearcher().search(
            model, solve.ExactLimits(max_configurations=250_000, time_limit=10.0))
        self.assertIsInstance(res, solve.ExactSearchResult)
        self.assertEqual(res.status, "optimal")
        self.assertTrue(res.certified)
        self.assertEqual(res.scenario_representatives,
                         solve.equivalent_scenario_representatives(model))
        self.assertEqual(res.bound_checks, res.nodes_visited)
        self.assertGreaterEqual(res.leaves_evaluated, 1)
        self.assertLessEqual(res.pruned_nodes, res.nodes_visited)
        self.assertIsNotNone(res.evaluation)
        self.assertEqual(res.solver_version, "prototype-exhaustive-enumeration")
        # objective recomputed by evaluate_selection agrees with the leaf value
        self.assertAlmostEqual(res.exact_objective, res.evaluation["true_objective"],
                               delta=1e-9 * abs(res.exact_objective))

    def test_pruning_and_bruteforce_agree_on_optimum(self):
        model = model_of(n=12, seed=100, budget=5)
        a = solve.solve_exact_exhaustive(model, max_configurations=250_000, time_limit=30.0)
        b = solve.solve_exact_exhaustive(model, max_configurations=250_000, time_limit=30.0,
                                         exact_searcher=solve.BruteForceReferenceSearcher())
        self.assertEqual(a["status"], "optimal")
        self.assertEqual(b["status"], "optimal")
        self.assertTrue(a["certified"])
        self.assertTrue(b["certified"])
        self.assertAlmostEqual(a["exact_objective"], b["exact_objective"],
                               delta=1e-12 * abs(a["exact_objective"]))
        self.assertTrue(_same_selection(a["selected"], b["selected"]))
        self.assertEqual(a["estimated_configurations"], b["estimated_configurations"])
        self.assertEqual(b["solver_version"], "prototype-brute-force-reference")
        # brute force enumerates every scenario label (no scenario dedupe)
        self.assertEqual(b["scenario_representatives"],
                         [s["id"] for s in model.scenario_table])
        # the pruning DFS prunes at least something on this instance
        self.assertGreater(a["pruned_nodes"], 0)
        # cross-check against the independent MILP upper bound
        segs = solve.tla_segments(model, 0.05)
        milp = solve.solve_tla_milp(model, segs, 0.05, time_limit=10.0)
        if milp["status"] == "optimal":
            self.assertLessEqual(a["exact_objective"],
                                 milp["milp_objective"] + 1e-7 * abs(milp["milp_objective"]))

    def test_cap_skip_is_honest(self):
        model = model_of()
        est = solve.count_configurations(len(model.site_ids), model.budget,
                                         [s["cost"] for s in model.scenario_table])
        cap = max(1, est - 1)
        for searcher in (None, solve.BruteForceReferenceSearcher()):
            out = solve.solve_exact_exhaustive(model, max_configurations=cap, time_limit=10.0,
                                               exact_searcher=searcher)
            self.assertEqual(out["status"], "skipped")
            self.assertEqual(set(out), SKIPPED_KEYS)  # baseline key set (no 'certified')
            self.assertEqual(out["selected"], [])
            self.assertIsNone(out["exact_objective"])
            self.assertEqual(out["estimated_configurations"], est)
        direct = solve.PruningDfsExactSearcher().search(
            model, solve.ExactLimits(max_configurations=cap, time_limit=10.0))
        self.assertEqual(direct.status, "skipped")
        self.assertFalse(direct.certified)

    def test_time_limit_is_honest(self):
        # A negative time limit aborts at the first 2048-node clock check
        # deterministically.  Pruning DFS: N=60/seed=100/budget=9 (2,331,542
        # configurations, 260k-node search) needs the raised cap and cannot
        # finish in 2048 nodes.  Brute force: N=30/budget=9 (20,575 configs).
        model_prune = model_of(n=60, seed=100, budget=9)
        out = solve.solve_exact_exhaustive(model_prune, max_configurations=2_500_000,
                                           time_limit=-1.0)
        self.assertEqual(out["status"], "limit")
        self.assertEqual(set(out), LIMIT_KEYS)
        self.assertFalse(out["certified"])
        self.assertEqual(out["nodes_visited"], 2048)
        self.assertEqual(out["estimated_configurations"], 2331542)
        model_bf = model_of(n=30, seed=100, budget=9)
        out_bf = solve.solve_exact_exhaustive(model_bf, max_configurations=250_000,
                                              time_limit=-1.0,
                                              exact_searcher=solve.BruteForceReferenceSearcher())
        self.assertEqual(out_bf["status"], "limit")
        self.assertEqual(set(out_bf), LIMIT_KEYS)
        self.assertFalse(out_bf["certified"])
        self.assertEqual(out_bf["nodes_visited"], 2048)
        self.assertEqual(out_bf["estimated_configurations"], 20575)

    def test_optimal_key_set_unchanged(self):
        model = model_of()
        out = solve.solve_exact_exhaustive(model, max_configurations=250_000, time_limit=10.0)
        self.assertEqual(out["status"], "optimal")
        self.assertEqual(set(out), OPTIMAL_KEYS)
        self.assertIs(out["certified"], True)
        self.assertEqual(out["solver_version"], "prototype-exhaustive-enumeration")


if __name__ == "__main__":
    unittest.main()
