import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from multivector.cli import _evaluate
from multivector.store import write_store


class LiveCompatibilityTests(unittest.TestCase):
    def test_actual_encoder_identity_is_validated_before_live_evaluation(self):
        for model, revision in [("colpali", "fixed"), ("colbert", "wrong")]:
            with (
                self.subTest(model=model, revision=revision),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                write_store(
                    root / "docs",
                    [{"id": "a"}],
                    [np.eye(1, 128, dtype=np.float32)],
                    {
                        "kind": "documents",
                        "model": "colbert",
                        "revision": "fixed",
                        "dimension": 128,
                    },
                )
                (root / "queries.jsonl").write_text(
                    json.dumps({"id": "q", "text": "question"}) + "\n"
                )
                (root / "qrels.tsv").write_text("q\ta\t1\n")
                encoder = SimpleNamespace(
                    model=model,
                    revision=revision,
                    encode_queries=lambda texts: [np.eye(1, 128, dtype=np.float32)],
                )
                args = SimpleNamespace(
                    store=root / "docs",
                    device="cpu",
                    source_root=None,
                    qrels=root / "qrels.tsv",
                    limit=None,
                    live=True,
                    queries=root / "queries.jsonl",
                    warmup=0,
                    top_k=10,
                    unit="item",
                    output=root / "run",
                    overwrite=False,
                    baseline=None,
                )
                with (
                    patch("multivector.cli._model_encoder", return_value=encoder),
                    self.assertRaises(ValueError),
                ):
                    _evaluate(args)
                self.assertFalse((root / "run" / "metrics.json").exists())
