import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from multivector.cli import main

ROOT = Path(__file__).resolve().parents[1]


class DemoCliTests(unittest.TestCase):
    def test_help_exposes_demo_options_without_loading_model(self):
        result = subprocess.run(
            [sys.executable, "-m", "multivector", "demo", "--help"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--port", result.stdout)
        self.assertIn("--qwen-key-file", result.stdout)

    @unittest.skipUnless(os.name == "posix", "POSIX file permissions required")
    def test_group_readable_credential_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "credential"
            path.write_text("fixture-only-key")
            path.chmod(0o640)
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "multivector",
                    "demo",
                    "--config",
                    str(Path(directory) / "unused.json"),
                    "--qwen-key-file",
                    str(path),
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 1)
            self.assertEqual(json.loads(result.stderr)["error"]["type"], "ValueError")
            self.assertNotIn("fixture-only-key", result.stdout + result.stderr)

    def test_owner_credential_file_is_loaded_without_logging_value(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ):
            path = Path(directory) / "credential"
            path.write_text("fixture-only-key")
            path.chmod(0o600)
            with patch("multivector.demo.serve") as serve:
                result = main(
                    [
                        "demo",
                        "--config",
                        "backend.json",
                        "--qwen-key-file",
                        str(path),
                        "--qwen-base-url",
                        "https://example.invalid/v1",
                    ]
                )
            self.assertEqual(result, 0)
            self.assertEqual(os.environ["AUTORAG_QWEN_API_KEY"], "fixture-only-key")
            self.assertEqual(
                os.environ["AUTORAG_QWEN_BASE_URL"], "https://example.invalid/v1"
            )
            serve.assert_called_once_with("backend.json", host="127.0.0.1", port=8765)
