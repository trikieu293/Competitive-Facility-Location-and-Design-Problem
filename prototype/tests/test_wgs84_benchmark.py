"""Tests for prototype/tools/wgs84_benchmark.py and Passau OSM case study invariants."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "prototype" / "tools"))

import wgs84_benchmark as WB  # noqa: E402


class TestWGS84Benchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = WB.run_benchmarks(seed=261226)

    def test_schema_and_active_expansion_regime(self):
        self.assertEqual(self.report["schema"], "cfldp.wgs84_benchmark.v1")
        g = self.report["passau_p1_g_uc_summary"]
        self.assertGreaterEqual(g["median"], 0.35)
        self.assertLessEqual(g["median"], 0.80)
        self.assertLess(g["max"], 0.95)

    def test_passau_single_restaurant_invariant_and_crossover(self):
        rows = {r["budget"]: r for r in self.report["passau_p1_budget_sweep"]}
        self.assertEqual(set(rows), {5, 6, 7, 8, 9, 10, 12})
        for b in (5, 6, 7, 8, 9):
            self.assertEqual(rows[b]["facility_count"], 1, f"B={b} must open at most 1 restaurant")
            self.assertEqual(rows[b]["facility_count_raw"], 1, f"raw B={b} must open at most 1 restaurant")
            self.assertTrue(rows[b]["weight_conserved"])
            self.assertTrue(rows[b]["tla_matches_exact_clustered"])
            self.assertTrue(rows[b]["under_server_deadline"])
        # At B=12, optimal raw design switches from 1 flagship to 2 restaurants.
        self.assertEqual(rows[12]["facility_count_raw"], 2)
        self.assertGreater(rows[12]["exact_objective_raw"], rows[10]["exact_objective_raw"])

    def test_passau_p2_and_n300_stress_under_deadline(self):
        p2 = self.report["passau_p2_wide"]
        st = self.report["synthetic_n300_stress"]
        for label, row in (("P-2", p2), ("N=300", st)):
            with self.subTest(case=label):
                self.assertTrue(row["weight_conserved"])
                self.assertLessEqual(row["clustered_n"], 40)
                self.assertTrue(row["under_server_deadline"], row)
                self.assertEqual(row["tla_status"], "optimal")


if __name__ == "__main__":
    unittest.main()
