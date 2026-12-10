import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from multivector.store import write_store

ROOT = Path(__file__).resolve().parents[1]


class DoctorCliTests(unittest.TestCase):
    def test_doctor_validates_config_without_loading_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text("{}")
            (model / "model.safetensors").write_bytes(b"not loaded")
            write_store(
                root / "index",
                [{"id": "a"}],
                [np.eye(1, 128, dtype=np.float32)],
                {
                    "model": "colqwen2",
                    "revision": "r",
                    "dimension": 128,
                    "kind": "documents",
                },
            )
            config = {
                "source_root": str(root),
                "device": "cpu",
                "models": {"colqwen2": {"path": str(model), "revision": "r"}},
                "indexes": [
                    {"name": "x", "path": str(root / "index"), "model": "colqwen2"}
                ],
            }
            (root / "config.json").write_text(json.dumps(config))
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "multivector",
                    "doctor",
                    "--config",
                    str(root / "config.json"),
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            body = json.loads(result.stdout)
            self.assertTrue(body["ok"])
            self.assertFalse(body["model_loaded"])
            self.assertEqual(body["indexes"][0]["items"], 1)

    def test_doctor_reports_missing_index_without_creating_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {
                "models": {"colqwen2": {"path": str(root / "missing-model")}},
                "indexes": [
                    {
                        "name": "x",
                        "path": str(root / "missing-index"),
                        "model": "colqwen2",
                    }
                ],
            }
            (root / "config.json").write_text(json.dumps(config))
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "multivector",
                    "doctor",
                    "--config",
                    str(root / "config.json"),
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(json.loads(result.stdout)["ok"])
            self.assertFalse((root / "missing-index").exists())


if __name__ == "__main__":
    unittest.main()
