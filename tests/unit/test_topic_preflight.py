"""Preflight failures must leave an inspectable report."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class PreflightCliTests(unittest.TestCase):
    def test_rejected_model_writes_failure_report(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "preflight.json"
            result = subprocess.run(
                [sys.executable, "-m", "topic_training.preflight", "--model",
                 "unapproved/model", "--report", str(report)],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(data["status"], "failed")
            self.assertFalse(data["backward_passed"])
            self.assertIn("Only the approved HFL base model", data["error"])
            self.assertIn("versions", data)


if __name__ == "__main__":
    unittest.main()
