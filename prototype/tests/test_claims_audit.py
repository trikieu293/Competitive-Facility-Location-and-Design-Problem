# -*- coding: utf-8 -*-
"""Tests and negative mutation checks for prototype/tools/claims_audit.py (v3.0.0)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "prototype" / "tools" / "claims_audit.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("cfldp_claims_audit_tool", TOOL_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CA = _load_tool()


class TestClaimsAuditV3(unittest.TestCase):
    def test_00_metadata_and_targets(self):
        self.assertEqual(CA.TOOL_VERSION, "3.0.0")
        self.assertEqual(CA.SCHEMA, "cfldp.claims_audit.v3")
        self.assertEqual(
            CA.DEFAULT_TARGETS,
            ("README.md", "GLOSSARY.md", "LICENSE", "prototype/data/LICENSE-DATA.md"),
        )
        self.assertEqual(CA.ALLOWLISTED_COMPANION_URL, "https://cfldp.kmtri.com/")

    def test_01_clean_repo_targets_pass(self):
        report = CA.audit_repo(REPO_ROOT, CA.DEFAULT_TARGETS)
        self.assertEqual(report["missing"], [])
        self.assertEqual(report["violations"], [], msg=json.dumps(report["violations"][:8], indent=1))
        self.assertTrue(report["ok"])

    def test_02_canonical_numeric_tolerances(self):
        def rules(text):
            return {v["rule"] for v in CA.audit_text(text, filename="GLOSSARY.md")}

        for clean in (
            "The verified exact optimum 29.0247 applies to this canonical instance.",
            "exact optimum 29.024730973595 (displayed 29.0247).",
            "all 56,428 budget-feasible configurations",
            "ratio 1.2326 vs limit 1.05",
            "PWL / ω ratio = 1.1091 at the selected utility",
            "Legacy additive relative error: −4.517%",
            "Interactive web companion: https://cfldp.kmtri.com/",
        ):
            with self.subTest(clean=clean):
                self.assertEqual(rules(clean), set())

        for bad, rule in (
            ("exact optimum 29.0248 is claimed", "N-exact-optimum"),
            ("all 56,429 budget-feasible configurations", "N-configurations"),
            ("ratio 1.3000 vs limit 1.05", "N-tla-ratio-limit"),
            ("Legacy additive relative error: −4.500%", "N-legacy-additive-error"),
            ("PWL / ω ratio = 1.2000", "N-pwl-ratio-selected"),
            ("TLA segments (N=80, ε=5%) | 580", "N-tla-segments"),
        ):
            with self.subTest(bad=bad):
                self.assertIn(rule, rules(bad))

    def test_03_forbidden_patterns_detected_with_synthetic_fakes(self):
        # Construct tokens dynamically so source tests avoid raw trigger phrases.
        a = "AI"
        cases = [
            ("This is the certified exact optimum.", "F-certified-exact-optimum"),
            ("The design was proven optimal.", "F-certified-exact-optimum"),
            ("The default runtime is Gurobi.", "F-gurobi-default"),
            ("See TBD later.", "F-placeholder"),
            ("Hosted at https://demo.hf.space", "F-unverified-host"),
            ("Profile: https://linkedin.com/in/example", "F-personal-github-url"),
            (f"Prepared with {a}-assisted tooling.", "F-ai-trace"),
            (f"Screened by a single {a} reviewer.", "F-ai-trace"),
            ("Drafted by a large language model.", "F-ai-trace"),
            ("Artifacts under .team/runs/001.", "F-ai-trace"),
            ("Contact researcher@university.invalid.", "F-pii-leak"),
            ("Phone +4915000000000.", "F-pii-leak"),
            (r"C:\Users\alice\file.md", "F-pii-leak"),
            ("/home/alice/notes.txt", "F-pii-leak"),
            ("See cfldp_2026_mapping_review.pdf", "F-old-pdf-path"),
        ]
        for text, rule in cases:
            with self.subTest(rule=rule, text=text):
                found = {v["rule"] for v in CA.audit_text(text, filename="GLOSSARY.md")}
                self.assertIn(rule, found, f"{rule} missing in {sorted(found)}")

    def test_04_missing_readme_url_detected(self):
        rules = {v["rule"] for v in CA.audit_text("# Minimal README\n", filename="README.md")}
        self.assertIn("R-companion-url", rules)
        self.assertIn("R-tech-pdf", rules)

    def test_05_cli_exit_codes(self):
        ok = subprocess.run([sys.executable, str(TOOL_PATH)], cwd=str(REPO_ROOT), capture_output=True, text=True)
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        with tempfile.TemporaryDirectory() as td:
            miss = subprocess.run([sys.executable, str(TOOL_PATH), "--repo-root", td, "nope.md"], capture_output=True, text=True)
            self.assertEqual(miss.returncode, 2)


if __name__ == "__main__":
    unittest.main()
