"""Foundation tests for the freeze guard and core suite golden parity.

Run from the repository root:

    python -m unittest prototype.tests.test_foundation -v
    # or: python -m unittest discover -s prototype/tests -v

Pins: CPython 3.12.x is the canonical interpreter for the bundled instance
hashes and the golden suite anchors.  Nothing here writes inside the
repository: the "build" runs into a temporary directory and every write goes
through ``pipeline.guard_output_path``.
"""

from __future__ import annotations

import json
import platform
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "prototype"))

from core import cfldp as C  # noqa: E402
from core import pipeline as P  # noqa: E402

#: Content pin of the cfldp-bench-core@1.0.0 suite registry (cases + metadata).
EXPECTED_SUITE_SHA256 = "c336b3ab91b39d2dabd455bff2cd9ea11bf6bb905c93c932ef78ac76b1aa844c"

#: The eight frozen 2024 originals (plan section 5.4).
EXPECTED_PROTECTED = {
    "main.py", "TLA.py", "exact.py", "temp_model_for_fixing.py",
    "CFLDP (old).py", "result_9.csv", "result_15.csv", "Results.xlsx",
}

#: (n, seed, budget, kind, expected_configurations, benchmark-only cap)
EXPECTED_CASES = {
    "canonical-n80-s100-b5-eps005": (80, 100, 5, "exact", 56_428, None),
    "n30-s100-b9-eps005": (30, 100, 9, "exact", 20_575, None),
    "n60-s100-b9-eps005": (60, 100, 9, "exact", 2_331_542, 2_500_000),
    "n100-s100-b5-eps005": (100, 100, 5, "exact", 129_603, None),
    "n9-s100-b5-eps005": (9, 100, 5, "exact", 24, None),
    "certificate-n80-s100-b5-eps005": (80, 100, 5, "tla", 56_428, None),
    "certificate-n80-s100-b5-eps001": (80, 100, 5, "tla", 56_428, None),
}

_SUITE_RESULT = None


def suite_result():
    """Run the full core suite once per test process (golden parity check)."""
    global _SUITE_RESULT
    if _SUITE_RESULT is None:
        _SUITE_RESULT = P.run_core_suite()
    return _SUITE_RESULT


# ---------------------------------------------------------------------------
# Freeze guard
# ---------------------------------------------------------------------------
class TestFreezeGuard(unittest.TestCase):
    def test_protected_paths_are_the_eight_originals(self):
        self.assertEqual(len(P.PROTECTED_PATHS), 8)
        self.assertEqual(set(P.PROTECTED_PATHS), EXPECTED_PROTECTED)
        self.assertEqual(set(P.PROTECTED_SHA256), EXPECTED_PROTECTED)
        self.assertEqual(len(P.protected_paths()), 8)

    def test_every_protected_path_is_rejected_before_writing(self):
        for name in P.PROTECTED_PATHS:
            target = P.PROJECT_ROOT / name
            with self.subTest(name=name):
                with self.assertRaises(P.ProtectedPathError):
                    P.guard_output_path(target)
                with self.assertRaises(P.ProtectedPathError):
                    P.guard_output_path(target / "nested.out")

    def test_research_root_and_unlisted_writes_are_rejected(self):
        for target in (
            P.PROJECT_ROOT,
            P.PROJECT_ROOT / "README.md",
            P.PROJECT_ROOT / "evil_output.json",
            P.PROJECT_ROOT / "prototype" / "core" / "cfldp.py",
            P.PROJECT_ROOT / "prototype" / "web" / "app.js",
        ):
            with self.subTest(target=str(target)):
                with self.assertRaises(P.ProtectedPathError):
                    P.guard_output_path(target)

    def test_explicit_output_roots_and_external_dirs_are_allowed(self):
        for rel in ("prototype/data/instances/x.json", "benchmarks/v1/x.json", "artifacts/x.json"):
            expected = (P.PROJECT_ROOT / rel).resolve()
            self.assertEqual(P.guard_output_path(P.PROJECT_ROOT / rel), expected)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.json"
            self.assertEqual(P.guard_output_path(out), out.resolve())

    def test_build_cannot_write_to_the_research_root(self):
        with self.assertRaises(P.ProtectedPathError):
            P.build_canonical_instances(P.PROJECT_ROOT)
        with self.assertRaises(P.ProtectedPathError):
            P.build_canonical_instances(P.PROJECT_ROOT / "prototype" / "core")

    def test_protected_hashes_unchanged_across_a_build(self):
        before = P.protected_hashes()
        required = set(P.PROTECTED_PATHS) - P.OPTIONAL_PROTECTED_PATHS
        self.assertTrue(required.issubset(before))
        self.assertEqual(before, {k: P.PROTECTED_SHA256[k] for k in before})
        self.assertEqual(before, P.assert_protected_unchanged())
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            written = P.build_canonical_instances(tmpdir)   # the "build"
            suite_path = P.write_suite_json(tmpdir / "cfldp-bench-core.json")
            loaded = P.load_suite(suite_path)
            self.assertEqual(loaded["suite_sha256"], EXPECTED_SUITE_SHA256)
        after = P.protected_hashes()
        self.assertEqual(before, after, "frozen originals changed across build")
        self.assertEqual(after, {k: P.PROTECTED_SHA256[k] for k in after})
        self.assertEqual(set(written), set(P.BUNDLED_INSTANCE_SHA256))

    def test_protected_hashes_allows_absent_optional_results_xlsx(self):
        required = set(P.PROTECTED_PATHS) - P.OPTIONAL_PROTECTED_PATHS
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            for name in required:
                (tmpdir / name).write_bytes((P.PROJECT_ROOT / name).read_bytes())
            got = P.assert_protected_unchanged(root=tmpdir)
            self.assertEqual(set(got), required)
            self.assertNotIn("Results.xlsx", got)
            # Missing a required tracked file must still fail closed.
            (tmpdir / "result_9.csv").unlink()
            with self.assertRaises(P.ProtectedHashError):
                P.assert_protected_unchanged(root=tmpdir)

    def test_suite_and_instance_writers_refuse_protected_paths(self):
        with self.assertRaises(P.ProtectedPathError):
            P.write_suite_json(P.PROJECT_ROOT / "suite.json")
        with self.assertRaises(P.ProtectedPathError):
            P.write_suite_json(P.PROJECT_ROOT / "main.py")
        with self.assertRaises(P.ProtectedPathError):
            P.guard_output_path(P.PROJECT_ROOT / "result_9.csv" / "x")


# ---------------------------------------------------------------------------
# Bundled canonical instance hashes + generated-instance golden hashes
# ---------------------------------------------------------------------------
class TestCanonicalInstanceHashes(unittest.TestCase):
    def test_four_bundled_instance_files_match_recorded_hashes(self):
        hashes = P.assert_canonical_instances_unchanged()
        self.assertEqual(len(hashes), 4)
        self.assertEqual(hashes, P.BUNDLED_INSTANCE_SHA256)
        for name in P.BUNDLED_INSTANCE_SHA256:
            self.assertEqual(len(hashes[name]), 64)

    def test_generated_instances_match_golden_content_hashes(self):
        self.assertGreaterEqual(len(P.GOLDEN_INSTANCE_SHA256), 5)
        for key, expected in P.GOLDEN_INSTANCE_SHA256.items():
            n, seed = (int(part) for part in key.split(":"))
            inst = C.generate_instance(n, seed)
            self.assertEqual(P.canonical_json_sha256(inst), expected, key)

    def test_build_reproduces_the_bundled_files_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            written = P.build_canonical_instances(Path(tmp))
        self.assertEqual(written, P.BUNDLED_INSTANCE_SHA256)

    def test_python_version_is_recorded(self):
        suite = P.core_suite()
        self.assertEqual(suite["python_version"], platform.python_version())
        self.assertEqual(suite["generator_version"], P.GENERATOR_VERSION)


# ---------------------------------------------------------------------------
# Suite registry, validation, loader, runner, golden parity
# ---------------------------------------------------------------------------
class TestCoreSuiteRegistry(unittest.TestCase):
    def test_suite_identity_and_content_sha(self):
        suite = P.core_suite()
        self.assertEqual(suite["schema"], "cfldp.benchmark_suite.v1")
        self.assertEqual(suite["suite_id"], "cfldp-bench-core")
        self.assertEqual(suite["suite_version"], "1.0.0")
        self.assertEqual(suite["suite_ref"], "cfldp-bench-core@1.0.0")
        self.assertGreaterEqual(len(suite["cases"]), 6)
        self.assertEqual(suite["suite_sha256"], EXPECTED_SUITE_SHA256)
        self.assertEqual(P.suite_sha256(suite), EXPECTED_SUITE_SHA256)
        ids = [c["case_id"] for c in suite["cases"]]
        self.assertEqual(len(ids), len(set(ids)))

    def test_cases_cover_the_plan(self):
        cases = {c["case_id"]: c for c in P.SUITE_CASES}
        self.assertEqual(set(cases), set(EXPECTED_CASES))
        for cid, (n, seed, budget, kind, cfg, cap) in EXPECTED_CASES.items():
            case = cases[cid]
            self.assertEqual(case["suite_ref"], P.SUITE_REF)
            self.assertEqual(case["instance_spec"], {"n_customer": n, "seed": seed})
            self.assertEqual(case["params"]["budget"], budget)
            self.assertEqual(case["instance_sha256"], P.GOLDEN_INSTANCE_SHA256[f"{n}:{seed}"])
            self.assertEqual(len(case["arms"]), 1)
            arm = case["arms"][0]
            self.assertEqual(arm["kind"], kind)
            self.assertEqual(arm["expected_configurations"], cfg)
            if cap is not None:
                self.assertEqual(arm["exact_max_configurations"], cap)
        self.assertEqual(cases["certificate-n80-s100-b5-eps005"]["arms"][0]["epsilon"], 0.05)
        self.assertEqual(cases["certificate-n80-s100-b5-eps001"]["arms"][0]["epsilon"], 0.01)
        self.assertIn("benchmark_only", cases["n60-s100-b9-eps005"]["tags"])
        self.assertIn("boundary", cases["n9-s100-b5-eps005"]["tags"])

    def test_configuration_counts_match_golden(self):
        for cid, (n, seed, budget, _kind, cfg, _cap) in EXPECTED_CASES.items():
            with self.subTest(case=cid):
                inst = C.generate_instance(n, seed)
                model = C.build_model(inst, 1.0, 1.0, 1.0, budget)
                costs = [s["cost"] for s in model.scenario_table]
                self.assertEqual(C.count_configurations(len(model.site_ids), budget, costs), cfg)

    def test_validate_suite_accepts_and_rejects(self):
        suite = P.core_suite()
        P.validate_suite(suite)

        bad_sha = json.loads(json.dumps(suite))
        bad_sha["suite_sha256"] = "0" * 64
        with self.assertRaises(P.SuiteValidationError):
            P.validate_suite(bad_sha)

        dup = json.loads(json.dumps(suite))
        dup["cases"][1]["case_id"] = dup["cases"][0]["case_id"]
        dup["suite_sha256"] = P.suite_sha256(dup)
        with self.assertRaises(P.SuiteValidationError):
            P.validate_suite(dup)

        both = json.loads(json.dumps(suite))
        both["cases"][0]["instance_path"] = "prototype/data/instances/cfldp_n80_s100.json"
        both["suite_sha256"] = P.suite_sha256(both)
        with self.assertRaises(P.SuiteValidationError):
            P.validate_suite(both)

        neither = json.loads(json.dumps(suite))
        del neither["cases"][0]["instance_spec"]
        neither["suite_sha256"] = P.suite_sha256(neither)
        with self.assertRaises(P.SuiteValidationError):
            P.validate_suite(neither)

        short = json.loads(json.dumps(suite))
        short["cases"] = short["cases"][:5]
        short["suite_sha256"] = P.suite_sha256(short)
        with self.assertRaises(P.SuiteValidationError):
            P.validate_suite(short)

    def test_suite_write_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = P.write_suite_json(Path(tmp) / "cfldp-bench-core.json")
            loaded = P.load_suite(path)
        self.assertEqual(loaded["suite_sha256"], EXPECTED_SUITE_SHA256)
        self.assertEqual(loaded["cases"], [dict(c) for c in P.SUITE_CASES])
        # identical content written twice is byte-identical (deterministic)
        with tempfile.TemporaryDirectory() as tmp:
            a = P.write_suite_json(Path(tmp) / "a.json")
            b = P.write_suite_json(Path(tmp) / "b.json")
            self.assertEqual(a.read_bytes(), b.read_bytes())

    def test_suite_runner_matches_golden_anchors(self):
        result = suite_result()
        self.assertEqual(result["suite_ref"], P.SUITE_REF)
        self.assertEqual(result["suite_sha256"], EXPECTED_SUITE_SHA256)
        cases = {c["case_id"]: c for c in result["cases"]}
        self.assertEqual(set(cases), set(P.GOLDEN_SUITE_ANCHORS))
        for cid, anchor in P.GOLDEN_SUITE_ANCHORS.items():
            with self.subTest(case=cid):
                case = cases[cid]
                self.assertTrue(case["instance_sha256_matches"])
                n = case["instance_spec"]["n_customer"]
                seed = case["instance_spec"]["seed"]
                self.assertEqual(case["instance_sha256"], P.GOLDEN_INSTANCE_SHA256[f"{n}:{seed}"])
                arm = case["arms"][0]
                self.assertEqual(arm["status"], anchor["status"])
                self.assertTrue(arm["certified"])
                self.assertAlmostEqual(arm["objective"], anchor["objective"], places=9)
                self.assertEqual(arm["selected"], anchor["selected"])
                self.assertEqual(arm["expected_configurations"], case["configurations"])
                if "true_objective" in anchor:
                    self.assertAlmostEqual(arm["true_objective"], anchor["true_objective"], places=9)
                if "segments_sha256" in anchor:
                    self.assertEqual(arm["segments_sha256"], anchor["segments_sha256"])

    def test_parity_view_and_compare_parity(self):
        result = suite_result()
        tampered = json.loads(json.dumps(result))
        for case in tampered["cases"]:
            case["elapsed_ms"] = float(case.get("elapsed_ms", 0.0)) + 123.0
            for arm in case["arms"]:
                arm["elapsed_ms"] = float(arm.get("elapsed_ms", 0.0)) + 123.0
        tampered["ran_at_utc"] = "1999-01-01T00:00:00Z"
        tampered["core_file"] = "somewhere/else.py"
        self.assertEqual(P.compare_parity(result, tampered), [])
        tampered["cases"][0]["arms"][0]["objective"] += 1e-6
        diffs = P.compare_parity(result, tampered)
        self.assertEqual(len(diffs), 1)
        self.assertIn("objective", diffs[0]["path"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
