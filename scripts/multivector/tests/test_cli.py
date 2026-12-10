import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from multivector.store import EmbeddingStore, write_store

ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = self.root / "docs"
        self.query = self.root / "queries"
        matrix = np.eye(2, 128, dtype=np.float32)
        meta = {
            "model": "colbert",
            "revision": "fixed",
            "dimension": 128,
            "kind": "documents",
        }
        write_store(
            self.store,
            [
                {"id": "a", "doc_id": "a", "text": "proof"},
                {"id": "b", "doc_id": "b", "text": "other"},
            ],
            [matrix[:1], matrix[1:]],
            meta,
        )
        write_store(
            self.query, [{"id": "q"}], [matrix[:1]], {**meta, "kind": "queries"}
        )
        self.qrels = self.root / "qrels.tsv"
        self.qrels.write_text("query-id\tcorpus-id\tscore\nq\ta\t1\n")

    def tearDown(self):
        self.tmp.cleanup()

    def command(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "multivector", *map(str, args)],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )

    def test_cached_search_and_inspect_report_real_source_data(self):
        result = self.command(
            "search",
            "--store",
            self.store,
            "--query-store",
            self.query,
            "--query-id",
            "q",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(data["results"][0]["id"], "a")
        self.assertEqual(data["results"][0]["content"], "proof")
        self.assertFalse(data["statistics"]["query_encoding_included"])
        inspect = self.command("inspect", "--store", self.store)
        self.assertEqual(json.loads(inspect.stdout)["items"], 2)

    def test_compression_saves_new_native_store_and_keeps_full(self):
        result = self.command(
            "compress",
            "--store",
            self.store,
            "--output",
            self.root / "compressed",
            "--method",
            "cosine",
            "--max-vectors",
            1,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(EmbeddingStore(self.store)), 2)
        self.assertTrue((self.root / "compressed" / "CURRENT").exists())

    def test_missing_attention_exits_with_explicit_error(self):
        store = self.root / "many"
        write_store(
            store,
            [{"id": "a"}],
            [np.eye(2, 128, dtype=np.float32)],
            {"model": "colbert", "revision": "fixed", "dimension": 128},
        )
        result = self.command(
            "compress",
            "--store",
            store,
            "--output",
            self.root / "missing",
            "--method",
            "attention",
            "--max-vectors",
            1,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("attention", json.loads(result.stderr)["error"]["message"])
        self.assertFalse((self.root / "missing" / "CURRENT").exists())

    def test_evaluate_metrics_and_latency_scope_saved(self):
        output = self.root / "run"
        result = self.command(
            "evaluate",
            "--store",
            self.store,
            "--query-store",
            self.query,
            "--qrels",
            self.qrels,
            "--output",
            output,
            "--unit",
            "document",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((output / "metrics.json").read_text())
        self.assertEqual(report["aggregate"]["recall_at_10"], 1)
        self.assertFalse(report["measurement"]["query_encoding_included"])
        self.assertEqual(report["errors"], {})


if __name__ == "__main__":
    unittest.main()


class FusionCliTests(unittest.TestCase):
    def test_offline_fusion_merges_document_units_and_evaluates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = root / "a.jsonl"
            b = root / "b.jsonl"
            qrels = root / "qrels.tsv"
            a.write_text(
                json.dumps(
                    {
                        "query_id": "q",
                        "results": [
                            {"id": "chunk-a", "doc_id": "a", "score": 9},
                            {"id": "chunk-b", "doc_id": "b", "score": 8},
                        ],
                    }
                )
                + "\n"
            )
            b.write_text(
                json.dumps(
                    {
                        "query_id": "q",
                        "results": [{"id": "other-a", "doc_id": "a", "score": 0.9}],
                    }
                )
                + "\n"
            )
            qrels.write_text("q\ta\t1\n")
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "multivector",
                    "fuse",
                    "--run",
                    f"hybrid={a}",
                    "--run",
                    f"colbert={b}",
                    "--unit",
                    "document",
                    "--qrels",
                    str(qrels),
                    "--output",
                    str(root / "fused"),
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            metrics = json.loads((root / "fused" / "metrics.json").read_text())
            self.assertEqual(metrics["aggregate"]["mrr_at_10"], 1)
            ranking = json.loads((root / "fused" / "results.jsonl").read_text())[
                "results"
            ]
            self.assertEqual(len(ranking), 2)
            self.assertAlmostEqual(ranking[0]["score"], 2 / 61)


class ImmutableInputCliTests(unittest.TestCase):
    def test_compression_cannot_write_under_input_store(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "store"
            write_store(
                path,
                [{"id": "a"}],
                [np.eye(2, 128, dtype=np.float32)],
                {"model": "colbert", "revision": "r", "dimension": 128},
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "multivector",
                    "compress",
                    "--store",
                    str(path),
                    "--output",
                    str(path / "child"),
                    "--method",
                    "cosine",
                    "--max-vectors",
                    "1",
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((path / "child").exists())
