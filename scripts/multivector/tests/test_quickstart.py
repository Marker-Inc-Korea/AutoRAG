import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class QuickstartTests(unittest.TestCase):
    def test_missing_model_path_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "sample"
            result = subprocess.run(
                [sys.executable, "quickstart.py", "--output", str(output)],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 2)
            self.assertFalse(output.exists())

    def test_sample_only_needs_no_model_path(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "sample"
            result = subprocess.run(
                [
                    sys.executable,
                    "quickstart.py",
                    "--sample-only",
                    "--output",
                    str(output),
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            sample = json.loads(result.stdout)
            self.assertEqual(sample["pages"], 2)
            self.assertEqual(sample["expected_page"], 2)
            self.assertTrue((output / "northstar-report.pdf").is_file())
