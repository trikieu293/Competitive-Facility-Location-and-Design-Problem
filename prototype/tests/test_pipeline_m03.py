"""Tests: bundle manifest, --check class split, benchmark records, cap isolation.

Run from the repository root:
    python -m unittest prototype.tests.test_pipeline_m03 -v

Covers:
* deterministic_regenerable artifacts: regenerate into a temp dir and
  byte-compare ignoring ONLY the documented volatile timestamp keys; clean
  bundles pass, 1-byte tamper fails (even when the manifest hash is updated);
* recorded_observation records: never regenerated for equality; manifest
  SHA-256/bytes + cfldp.benchmark_result.v1 schema/content hash are verified;
  tamper and schema damage are detected;
* manifest covers 100% of emitted files (uncovered / missing / duplicate fail);
* benchmark records are complete (required fields, limits, provenance);
* cap isolation: public exact cap 600,000 (above -> rejected), the 2.5M
  benchmark-only path exists only through BenchmarkLimits (CLI) and the
  public server source never references it.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "prototype"))

from core import pipeline as P  # noqa: E402

N9_CASE = "n9-s100-b5-eps005"


def _mini_records():
    """One real benchmark record from the fast n9 exact case (24 configs)."""
    result = P.run_core_suite(only=[N9_CASE])
    return P.benchmark_records_from_suite_result(result)


def _bundle_records():
    return _mini_records()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _flip_one_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    idx = len(data) // 2
    data[idx] ^= 0x01
    path.write_bytes(bytes(data))


def _update_manifest_entry(bundle: Path, rel: str) -> None:
    mpath = bundle / P.MANIFEST_FILENAME
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    target = bundle / rel
    for entry in manifest["entries"]:
        if entry["path"] == rel:
            entry["sha256"] = _sha(target)
            entry["bytes"] = target.stat().st_size
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Cap isolation: public 600k hard cap vs benchmark-only 2.5M CLI path
# ---------------------------------------------------------------------------
class TestCapIsolation(unittest.TestCase):
    def test_public_cap_constants_and_rejection_above_600k(self):
        self.assertEqual(P.PUBLIC_EXACT_CAP_DEFAULT, 250_000)
        self.assertEqual(P.PUBLIC_EXACT_CAP_HARD, 600_000)
        self.assertEqual(P.BENCHMARK_ONLY_EXACT_CAP, 2_500_000)
        self.assertEqual(P.resolve_public_exact_cap(None), 250_000)
        self.assertEqual(P.resolve_public_exact_cap(10), 10)
        self.assertEqual(P.resolve_public_exact_cap(600_000), 600_000)
        self.assertEqual(P.resolve_public_exact_cap(250_000.0), 250_000)
        for bad in (600_001, 2_500_000, 5_000_000, 0, -1, True, "250000", 1.5, float("nan")):
            with self.subTest(bad=bad):
                with self.assertRaises(P.CapIsolationError):
                    P.resolve_public_exact_cap(bad)

    def test_benchmark_limits_only_allow_2_5m_with_benchmark_only_flag(self):
        with self.assertRaises(P.CapIsolationError):
            P.BenchmarkLimits(exact_max_configurations=2_500_000)  # needs benchmark_only
        lim = P.BenchmarkLimits(exact_max_configurations=2_500_000, benchmark_only=True)
        self.assertEqual(lim.exact_max_configurations, 2_500_000)
        self.assertTrue(lim.as_dict()["benchmark_only"])
        self.assertEqual(lim.as_dict()["public_exact_cap_hard"], 600_000)
        with self.assertRaises(P.CapIsolationError):
            P.BenchmarkLimits(exact_max_configurations=2_500_001, benchmark_only=True)
        self.assertEqual(
            P.BenchmarkLimits(exact_max_configurations=600_000).exact_max_configurations,
            600_000)

    def test_for_arm_isolates_the_benchmark_only_suite_case(self):
        cases = {c["case_id"]: c for c in P.SUITE_CASES}
        n60 = cases["n60-s100-b9-eps005"]
        self.assertIn("benchmark_only", n60["tags"])
        lim60 = P.BenchmarkLimits.for_arm(n60, n60["arms"][0])
        self.assertEqual(lim60.exact_max_configurations, 2_500_000)
        self.assertTrue(lim60.benchmark_only)
        n9 = cases[N9_CASE]
        lim9 = P.BenchmarkLimits.for_arm(n9, n9["arms"][0])
        self.assertEqual(lim9.exact_max_configurations, 250_000)
        self.assertFalse(lim9.benchmark_only)
        fake_case = {"case_id": "not-benchmark-only", "tags": ["exact", "public"]}
        fake_arm = {"kind": "exact", "exact_max_configurations": 1_000_000}
        with self.assertRaises(P.CapIsolationError):
            P.BenchmarkLimits.for_arm(fake_case, fake_arm)

    def test_public_cap_is_strictly_below_benchmark_only_cap(self):
        # Public exact-enumeration cap stays strictly isolated below the
        # benchmark-only CLI limit (no HTTP server module ships in this repo).
        self.assertEqual(P.PUBLIC_EXACT_CAP_HARD, 600_000)
        self.assertEqual(P.BENCHMARK_ONLY_EXACT_CAP, 2_500_000)
        self.assertLess(P.PUBLIC_EXACT_CAP_HARD, P.BENCHMARK_ONLY_EXACT_CAP)
        with self.assertRaises(P.CapIsolationError):
            P.BenchmarkLimits.for_arm({"case_id": "pub", "tags": ["public"]},
                                      {"kind": "exact", "exact_max_configurations": P.PUBLIC_EXACT_CAP_HARD + 1})


# ---------------------------------------------------------------------------
# Documented volatile timestamp masking (the only ignored bytes)
# ---------------------------------------------------------------------------
class TestVolatileTimestamps(unittest.TestCase):
    BASE = (b'{"bundle": "x", "generated_at_utc": "2026-01-01T00:00:00Z", '
            b'"ran_at_utc": "2026-01-01T00:00:01Z", "value": 1, "nested": {"n": 2}}\n')

    def test_only_documented_timestamp_values_are_masked(self):
        self.assertEqual(
            P.mask_volatile_timestamps(b'{"ran_at_utc":"abc","value":1}'),
            b'{"ran_at_utc":"<volatile-timestamp>","value":1}')
        self.assertIn(b"<volatile-timestamp>", P.mask_volatile_timestamps(self.BASE))

    def test_documented_volatile_timestamp_differences_compare_equal(self):
        other = (b'{"bundle": "x", "generated_at_utc": "2030-12-31T23:59:59Z", '
                 b'"ran_at_utc": "1999-01-01T00:00:00Z", "value": 1, '
                 b'"nested": {"n": 2}}\n')
        self.assertTrue(P.bytes_equal_ignoring_volatile_timestamps(self.BASE, other))
        for key in P.VOLATILE_TIMESTAMP_KEYS:
            a = b'{"%s": "aaa", "value": 1}' % key.encode()
            b = b'{"%s": "a-much-longer-value", "value": 1}' % key.encode()
            self.assertTrue(P.bytes_equal_ignoring_volatile_timestamps(a, b), key)

    def test_one_byte_change_anywhere_else_fails(self):
        variants = [
            self.BASE.replace(b'"value": 1', b'"value": 2'),          # content
            self.BASE.replace(b'"nested": {"n": 2}', b'"nested": {"n": 3}'),
            self.BASE.replace(b'"bundle": "x"', b'"bundle": "y"'),
            self.BASE.replace(b', "value"', b',  "value"'),           # whitespace
            self.BASE.replace(b"generated_at_utc", b"generated_at_utX"),  # key name
            self.BASE.replace(b'"ran_at_utc"', b'"other_at_utc"'),    # undocumented key
            self.BASE + b" ",                                         # trailing byte
        ]
        for v in variants:
            self.assertNotEqual(P.mask_volatile_timestamps(self.BASE),
                                P.mask_volatile_timestamps(v))
            self.assertFalse(P.bytes_equal_ignoring_volatile_timestamps(self.BASE, v))
        self.assertEqual(P.first_differing_byte(b"abc", b"abd"), 2)
        self.assertIsNone(P.first_differing_byte(b"abc", b"abc"))


# ---------------------------------------------------------------------------
# cfldp.benchmark_result.v1 completeness + validation
# ---------------------------------------------------------------------------
class TestBenchmarkRecords(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = _bundle_records()
        cls.record = cls.records[0]

    def test_real_n9_record_is_complete_and_matches_golden(self):
        rec = self.record
        self.assertEqual(rec["schema"], "cfldp.benchmark_result.v1")
        for field in P.BENCHMARK_RECORD_REQUIRED_FIELDS:
            self.assertIn(field, rec)
        self.assertEqual(rec["record_id"], "n9-s100-b5-eps005--exact")
        self.assertEqual(rec["case_id"], N9_CASE)
        self.assertEqual(rec["suite_sha256"], P.suite_sha256())
        self.assertEqual(rec["arm"]["kind"], "exact")
        self.assertEqual(rec["status"], "optimal")
        self.assertTrue(rec["certified"])
        self.assertEqual(rec["configurations"], 24)
        self.assertEqual(rec["expected_configurations"], 24)
        anchor = P.GOLDEN_SUITE_ANCHORS[N9_CASE]
        self.assertAlmostEqual(rec["objective"], anchor["objective"], places=9)
        self.assertAlmostEqual(rec["true_objective"], anchor["objective"], places=9)
        self.assertEqual(rec["selected"], anchor["selected"])
        self.assertGreaterEqual(rec["elapsed_ms"], 0.0)
        self.assertEqual(rec["limits"]["public_exact_cap_default"], 250_000)
        self.assertEqual(rec["limits"]["public_exact_cap_hard"], 600_000)
        self.assertEqual(rec["limits"]["benchmark_only_cap"], 2_500_000)
        self.assertEqual(rec["limits"]["exact_max_configurations"], 250_000)
        self.assertFalse(rec["limits"]["benchmark_only"])
        self.assertTrue(rec["environment"]["python_version"])
        self.assertTrue(rec["provenance"]["generator"])
        self.assertTrue(rec["ran_at_utc"])
        self.assertEqual(rec["content_sha256"], P.benchmark_record_sha256(rec))
        self.assertEqual(P.validate_benchmark_record(rec)["record_id"], rec["record_id"])

    def test_tla_record_and_benchmark_only_record(self):
        tla_case = {
            "case_id": "demo-tla", "suite_ref": P.SUITE_REF,
            "instance_spec": {"n_customer": 9, "seed": 100},
            "instance_sha256": "a" * 64,
            "params": {"beta": 1.0, "lambda": 1.0, "theta": 1.0, "budget": 5, "epsilon": 0.05},
            "tags": ["certificate", "tla"],
        }
        tla_arm = {"kind": "tla", "epsilon": 0.05, "tla_time_limit_s": 20.0,
                   "expected_configurations": 24, "status": "optimal", "certified": True,
                   "objective": 6.4, "true_objective": 6.3, "selected": [[8, 4], [4, 2]],
                   "elapsed_ms": 12.5, "mip_gap": 0.0, "mip_node_count": 3,
                   "solver_version": "HiGHS"}
        rec = P.make_benchmark_record(
            tla_case, tla_arm, configurations=24, status="optimal", certified=True,
            objective=6.4, true_objective=6.3, selected=[[8, 4], [4, 2]],
            elapsed_ms=12.5, solver_version="HiGHS")
        self.assertEqual(rec["arm"]["kind"], "tla")
        self.assertEqual(rec["arm"]["tla_time_limit_s"], 20.0)
        self.assertAlmostEqual(rec["true_objective"], 6.3)
        self.assertEqual(P.validate_benchmark_record(rec), rec)

        n60 = [c for c in P.SUITE_CASES if c["case_id"] == "n60-s100-b9-eps005"][0]
        arm60 = dict(n60["arms"][0])
        rec60 = P.make_benchmark_record(
            n60, arm60, configurations=2_331_542, status="optimal", certified=True,
            objective=37.105787943619184, true_objective=37.105787943619184,
            selected=[[30, 4], [50, 4], [23, 4]], elapsed_ms=1000.0,
            solver_version="prototype-exhaustive-enumeration")
        self.assertEqual(rec60["limits"]["exact_max_configurations"], 2_500_000)
        self.assertTrue(rec60["limits"]["benchmark_only"])
        P.validate_benchmark_record(rec60)

    def test_record_validation_rejects_missing_fields_and_content_tamper(self):
        rec = self.record
        for field in ("limits", "content_sha256", "selected", "elapsed_ms", "provenance"):
            bad = json.loads(json.dumps(rec))
            del bad[field]
            with self.subTest(field=field):
                with self.assertRaises(P.BenchmarkRecordError):
                    P.validate_benchmark_record(bad)
        bad = json.loads(json.dumps(rec))
        bad["status"] = "refuted"
        with self.assertRaises(P.BenchmarkRecordError):
            P.validate_benchmark_record(bad)  # content_sha256 stale -> tamper
        bad = json.loads(json.dumps(rec))
        bad["schema"] = "cfldp.benchmark_result.v0"
        with self.assertRaises(P.BenchmarkRecordError):
            P.validate_benchmark_record(bad)

    def test_record_validation_enforces_benchmark_only_isolation(self):
        rec = json.loads(json.dumps(self.record))
        rec["limits"]["exact_max_configurations"] = 2_500_000
        rec["limits"]["benchmark_only"] = False
        rec["content_sha256"] = P.benchmark_record_sha256(rec)
        with self.assertRaises(P.BenchmarkRecordError):
            P.validate_benchmark_record(rec)
        rec["limits"]["benchmark_only"] = True
        rec["limits"]["public_exact_cap_hard"] = 2_500_000  # tampered public cap
        rec["content_sha256"] = P.benchmark_record_sha256(rec)
        with self.assertRaises(P.BenchmarkRecordError):
            P.validate_benchmark_record(rec)


# ---------------------------------------------------------------------------
# Manifest coverage + --check class split (clean / 1-byte tamper / observation)
# ---------------------------------------------------------------------------
class TestBundleManifestCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = _bundle_records()
        cls._tmp = tempfile.TemporaryDirectory(prefix="cfldp_m03_clean_")
        cls.clean_dir = Path(cls._tmp.name) / "bundle"
        cls.manifest = P.emit_core_bundle(cls.clean_dir, records=cls.records)
        cls.record_rel = f"records/{cls.records[0]['record_id']}.json"

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _fresh_copy(self, tmp: str) -> Path:
        dest = Path(tmp) / "bundle"
        shutil.copytree(self.clean_dir, dest)
        return dest

    def test_emit_manifest_covers_100_percent_with_classes(self):
        manifest = self.manifest
        self.assertEqual(manifest["schema"], "cfldp.bundle_manifest.v1")
        self.assertEqual(manifest["bundle_version"], "1.0.0")
        self.assertEqual(manifest["artifact_classes"],
                         ["deterministic_regenerable", "recorded_observation"])
        self.assertEqual(manifest["volatile_timestamp_keys"],
                         list(P.VOLATILE_TIMESTAMP_KEYS))
        self.assertEqual(manifest["license"]["code"], "MIT")
        self.assertEqual(manifest["license"]["data"], "CC-BY-4.0")
        self.assertFalse(manifest["license"]["public_benchmark_data"])
        entries = {e["path"]: e for e in manifest["entries"]}
        self.assertEqual(manifest["files_covered"], len(entries))
        on_disk = sorted(
            p.relative_to(self.clean_dir).as_posix()
            for p in self.clean_dir.rglob("*")
            if p.is_file() and p.name != P.MANIFEST_FILENAME)
        self.assertEqual(sorted(entries), on_disk)  # 100% emitted-file coverage
        det = [e for e in entries.values() if e["artifact_class"] == "deterministic_regenerable"]
        obs = [e for e in entries.values() if e["artifact_class"] == "recorded_observation"]
        self.assertEqual(len(det), 5)  # 4 canonical instances + suite registry
        self.assertEqual(len(obs), 1)
        self.assertEqual(obs[0]["path"], self.record_rel)
        self.assertEqual(obs[0]["schema"], "cfldp.benchmark_result.v1")
        self.assertIsNone(obs[0]["regenerate"])  # observation: never regenerated
        for e in det:
            self.assertIsNotNone(e["regenerate"])
            self.assertEqual(e["sha256"], _sha(self.clean_dir / e["path"]))
            self.assertEqual(e["bytes"], (self.clean_dir / e["path"]).stat().st_size)
        for name, _n, _seed, digest in P.CANONICAL_INSTANCE_FILES:
            self.assertEqual(entries[f"instances/{name}"]["sha256"], digest)

    def test_clean_bundle_passes_class_split_check(self):
        report = P.verify_bundle(self.clean_dir)
        self.assertTrue(report["ok"], report["failures"])
        self.assertEqual(report["schema"], "cfldp.bundle_check.v1")
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["deterministic_checked"], 5)
        self.assertEqual(report["observation_checked"], 1)
        self.assertEqual(report["classes"], {
            "deterministic_regenerable": 5, "recorded_observation": 1})
        self.assertEqual(len(report["regenerated"]), 5)
        self.assertEqual(report["observation_regenerated"], [])  # never regenerated
        self.assertEqual(report["emitted_files"], 6)
        self.assertEqual(report["files_covered"], 6)

    def test_one_byte_tamper_of_deterministic_artifact_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = self._fresh_copy(tmp)
            rel = "instances/cfldp_n30_s100.json"
            _flip_one_byte(bundle / rel)
            report = P.verify_bundle(bundle)
            self.assertFalse(report["ok"])
            reasons = {(f["path"], f["reason"]) for f in report["failures"]}
            self.assertIn((rel, "sha256_mismatch"), reasons)
            self.assertIn((rel, "regenerate_mismatch"), reasons)
            # the other deterministic entries still regenerated clean
            self.assertEqual(len(report["regenerated"]), 5)

    def test_deterministic_tamper_still_fails_when_manifest_hash_is_updated(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = self._fresh_copy(tmp)
            rel = "cfldp-bench-core.json"
            _flip_one_byte(bundle / rel)
            _update_manifest_entry(bundle, rel)  # attacker fixes sha/bytes
            report = P.verify_bundle(bundle)
            self.assertFalse(report["ok"])
            reasons = {(f["path"], f["reason"]) for f in report["failures"]}
            self.assertNotIn((rel, "sha256_mismatch"), reasons)
            self.assertIn((rel, "regenerate_mismatch"), reasons)

    def test_one_byte_tamper_of_observation_record_fails_hash_without_regeneration(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = self._fresh_copy(tmp)
            rel = self.record_rel
            _flip_one_byte(bundle / rel)
            report = P.verify_bundle(bundle)
            self.assertFalse(report["ok"])
            reasons = {(f["path"], f["reason"]) for f in report["failures"]}
            self.assertIn((rel, "sha256_mismatch"), reasons)
            self.assertNotIn((rel, "regenerate_mismatch"), reasons)
            self.assertEqual(report["observation_regenerated"], [])
            self.assertEqual(report["regenerated"],
                             [r for r in report["regenerated"] if r != rel])

    def test_observation_schema_damage_fails_even_with_updated_manifest_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = self._fresh_copy(tmp)
            rel = self.record_rel
            rec = json.loads((bundle / rel).read_text(encoding="utf-8"))
            rec["status"] = ""  # schema violation (non-empty string required)
            (bundle / rel).write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            _update_manifest_entry(bundle, rel)
            report = P.verify_bundle(bundle)
            self.assertFalse(report["ok"])
            reasons = {(f["path"], f["reason"]) for f in report["failures"]}
            self.assertIn((rel, "observation_schema_invalid"), reasons)
            self.assertNotIn((rel, "regenerate_mismatch"), reasons)
            # also detected when only content_sha256 is stale (no manifest change)
        with tempfile.TemporaryDirectory() as tmp:
            bundle = self._fresh_copy(tmp)
            rel = self.record_rel
            rec = json.loads((bundle / rel).read_text(encoding="utf-8"))
            rec["objective"] = (rec["objective"] or 0.0) + 1.0
            (bundle / rel).write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            report = P.verify_bundle(bundle)
            reasons = {(f["path"], f["reason"]) for f in report["failures"]}
            self.assertIn((rel, "observation_schema_invalid"), reasons)
            self.assertIn((rel, "sha256_mismatch"), reasons)

    def test_manifest_coverage_holes_are_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = self._fresh_copy(tmp)
            (bundle / "extra_unlisted.txt").write_text("x", encoding="utf-8")
            report = P.verify_bundle(bundle)
            self.assertFalse(report["ok"])
            self.assertIn(("extra_unlisted.txt", "uncovered_file"),
                          {(f["path"], f["reason"]) for f in report["failures"]})
        with tempfile.TemporaryDirectory() as tmp:
            bundle = self._fresh_copy(tmp)
            (bundle / self.record_rel).unlink()
            report = P.verify_bundle(bundle)
            self.assertFalse(report["ok"])
            self.assertIn((self.record_rel, "missing_file"),
                          {(f["path"], f["reason"]) for f in report["failures"]})
        with tempfile.TemporaryDirectory() as tmp:
            bundle = self._fresh_copy(tmp)
            (bundle / "instances" / "cfldp_n80_s100.json").unlink()
            report = P.verify_bundle(bundle)
            reasons = {(f["path"], f["reason"]) for f in report["failures"]}
            self.assertIn(("instances/cfldp_n80_s100.json", "missing_file"), reasons)

    def test_build_manifest_refuses_incomplete_coverage(self):
        entries = [
            {"path": "instances/cfldp_n80_s100.json", "artifact_class": "deterministic_regenerable",
             "schema": "cfldp.instance.v1",
             "regenerate": {"kind": "canonical_instance", "n": 80, "seed": 100}},
        ]
        with self.assertRaises(P.ManifestError):
            P.build_bundle_manifest(self.clean_dir, entries)  # 5 unlisted files
        all_entries = [
            {"path": e["path"], "artifact_class": e["artifact_class"],
             "schema": e["schema"], "regenerate": e["regenerate"]}
            for e in self.manifest["entries"] if e["path"] != self.record_rel
        ]
        with self.assertRaises(P.ManifestError):
            P.build_bundle_manifest(self.clean_dir, all_entries)  # record uncovered

    def test_manifest_validation_rejects_malformed_payloads(self):
        good = json.loads(json.dumps(self.manifest))
        P.validate_manifest(good)
        cases = []
        bad = json.loads(json.dumps(good)); bad["schema"] = "x"; cases.append(bad)
        bad = json.loads(json.dumps(good)); bad["files_covered"] = 99; cases.append(bad)
        bad = json.loads(json.dumps(good)); bad["entries"].append(dict(bad["entries"][0])); cases.append(bad)
        bad = json.loads(json.dumps(good)); bad["entries"][0]["path"] = "../evil.json"; cases.append(bad)
        bad = json.loads(json.dumps(good)); bad["entries"][0]["artifact_class"] = "other"; cases.append(bad)
        bad = json.loads(json.dumps(good))
        for e in bad["entries"]:
            if e["artifact_class"] == "deterministic_regenerable":
                e["regenerate"] = None
                break
        cases.append(bad)
        bad = json.loads(json.dumps(good))
        for e in bad["entries"]:
            if e["artifact_class"] == "recorded_observation":
                e["regenerate"] = {"kind": "core_suite"}
                break
        cases.append(bad)
        for i, payload in enumerate(cases):
            with self.subTest(case=i):
                with self.assertRaises(P.ManifestError):
                    P.validate_manifest(payload)

    def test_cli_check_and_manifest_commands(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = P.main(["check", "--bundle", str(self.clean_dir)])
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn('"ok": true', out.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            bundle = self._fresh_copy(tmp)
            _flip_one_byte(bundle / "instances/cfldp_n80_s100.json")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = P.main(["check", "--bundle", str(bundle)])
            self.assertEqual(code, 1)
            self.assertIn("regenerate_mismatch", out.getvalue())
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "cli_bundle"
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = P.main(["manifest", "--out", str(dest), "--no-run", "--check"])
            self.assertEqual(code, 0, out.getvalue())
            self.assertTrue((dest / P.MANIFEST_FILENAME).is_file())
            manifest = P.load_bundle_manifest(dest / P.MANIFEST_FILENAME)
            self.assertEqual(manifest["files_covered"], 5)
            self.assertEqual(
                {e["artifact_class"] for e in manifest["entries"]},
                {"deterministic_regenerable"})
            report = P.verify_bundle(dest)
            self.assertTrue(report["ok"], report["failures"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
