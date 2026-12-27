"""Contract tests for the offline Python-only CI workflow."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None


class WorkflowContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = WORKFLOW.read_text(encoding="utf-8")
        cls.active = "\n".join(
            line for line in cls.text.splitlines() if line.strip() and not line.lstrip().startswith("#")
        )

    def test_workflow_exists_valid_yaml_and_single_python_job(self):
        self.assertTrue(WORKFLOW.is_file())
        if yaml is not None:
            parsed = yaml.safe_load(self.text)
            self.assertIsInstance(parsed, dict)
            self.assertEqual(set(parsed["jobs"]), {"test"})
        self.assertIn("jobs:\n  test:", self.text)
        self.assertIn("workflow_dispatch:", self.text)
        self.assertIn("permissions:\n  contents: read", self.text)

    def test_pinned_ubuntu_and_python_matrix(self):
        self.assertEqual(re.findall(r"^\s*runs-on:\s*(\S+)\s*$", self.text, re.MULTILINE), ["ubuntu-24.04"])
        self.assertNotIn("ubuntu-latest", self.active)
        self.assertEqual(re.findall(r'^\s*-\s*"([0-9]+\.[0-9]+)"\s*$', self.text, re.MULTILINE), ["3.12", "3.14"])
        self.assertIn('CFLDP_OFFLINE: "1"', self.text)

    def test_runs_unit_tests_and_claims_audit_without_browser_tooling(self):
        self.assertIn("requirements.txt -r requirements-dev.txt", self.text)
        self.assertIn("python -m unittest discover -s prototype/tests -v", self.text)
        self.assertIn("python prototype/tools/claims_audit.py", self.text)
        self.assertNotIn("continue-on-error", self.active)
        self.assertNotIn("|| true", self.active)
        self.assertNotIn("map-e2e", self.active)
        self.assertNotIn("chromium", self.active.lower())
        self.assertNotIn("node --test", self.active)
        self.assertNotIn("map_perf_budget", self.active)


if __name__ == "__main__":
    unittest.main()
