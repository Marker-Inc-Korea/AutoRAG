import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from multivector.encoders import EncodedDocument
from multivector.runtime import RetrievalRuntime
from multivector.store import EmbeddingStore, write_store


class BatchEncoder:
    def __init__(
        self, model, model_path, device="cpu", revision=None, attention_layers=None
    ):
        self.model = model
        self.model_path = Path(model_path)
        self.device = device
        self.revision = revision
        self.attention_layers = attention_layers

    def encode_documents(self, records, attention=False):
        values = np.random.default_rng(11).normal(size=(160, 128)).astype(np.float32)
        return [EncodedDocument(values.copy()) for _ in records]


class BatchRefreshTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.image = self.root / "page.png"
        self.image.write_bytes(b"local-image-input")
        self.collector = patch(
            "multivector.runtime.collect_source_records", self.collect_records
        )
        self.collector.start()
        self.addCleanup(self.collector.stop)
        self.encoder = patch("multivector.runtime.ModelEncoder", BatchEncoder)
        self.encoder.start()
        self.addCleanup(self.encoder.stop)

    def collect_records(self, paths, model, assets, **options):
        source = str(paths[0] / "paper.pdf")
        row = {"id": "page-1", "pdf_path": source, "page_number_1based": 1}
        row.update(
            {"text": "text from the same original PDF"}
            if model == "colbert"
            else {"image_path": str(self.image)}
        )
        return [row], []

    def example(self, name):
        path = Path(__file__).resolve().parents[1] / name
        return json.loads(path.read_text())

    def test_default_example_refresh_really_compresses_more_than_128_vectors(self):
        runtime = RetrievalRuntime(self.example("config.example.json"), self.root)
        result = runtime.refresh({"name": "local-pages"})
        store = EmbeddingStore(self.root / "indexes/local-pages")
        self.assertEqual(result["encoded"], 1)
        self.assertEqual(len(store.vectors(0)), 128)
        self.assertEqual(store.metadata["compression"]["method"], "clustering")
        self.assertEqual(store.records[0]["page_number_1based"], 1)

    def test_progressive_example_builds_text_and_three_visual_budgets(self):
        from multivector.batch import refresh_many

        config = self.example("progressive-config.example.json")
        runtime = RetrievalRuntime(config, self.root)
        result = refresh_many(
            runtime,
            {
                "names": ["text", "visual32", "visual64", "visual128"],
                "paths": [str(self.root / "shared-documents")],
                "force": True,
            },
        )
        self.assertTrue(result["ok"])
        self.assertEqual(
            [row["index"] for row in result["indexes"]],
            ["text", "visual32", "visual64", "visual128"],
        )
        self.assertEqual(
            [result[key] for key in ("scanned", "written", "deleted", "skipped")],
            [4, 4, 0, 0],
        )
        for entry, budget in zip(runtime.entries, [160, 32, 64, 128]):
            store = EmbeddingStore(runtime._path(entry["path"]))
            self.assertEqual(len(store.vectors(0)), budget)
            self.assertEqual(store.records[0]["page_number_1based"], 1)
            self.assertEqual(
                store.records[0]["pdf_path"],
                str(self.root / "shared-documents/paper.pdf"),
            )
        again = refresh_many(runtime, {"names": ["visual32", "visual64"]})
        self.assertEqual(
            [again[key] for key in ("scanned", "written", "deleted", "skipped")],
            [2, 0, 0, 2],
        )

    def test_validates_the_entire_selection_before_writing_any_index(self):
        from multivector.batch import refresh_many

        config = self.example("config.example.json")
        for request in [
            None,
            {},
            {"names": []},
            {"names": "local-pages"},
            {"names": ["local-pages", "missing"]},
            {"names": ["local-pages", "local-pages"]},
            {"names": ["local-pages", " "]},
            {"names": ["local-pages", 1]},
            {"names": ["local-pages"], "name": "other"},
        ]:
            with self.subTest(request=request):
                runtime = RetrievalRuntime(copy.deepcopy(config), self.root)
                with self.assertRaises(ValueError):
                    refresh_many(runtime, request)
                self.assertFalse((self.root / "indexes/local-pages").exists())

    def test_rejects_a_shared_output_override_before_writing(self):
        from multivector.batch import refresh_many

        runtime = RetrievalRuntime(
            self.example("progressive-config.example.json"), self.root
        )
        with self.assertRaises(ValueError):
            refresh_many(runtime, {"names": ["text", "visual32"], "output": "same"})
        self.assertFalse((self.root / "same").exists())
        self.assertFalse((self.root / "indexes").exists())

    def test_prepared_failure_keeps_earlier_commit_and_refreshes_later_index(self):
        from multivector.batch import refresh_many

        config = self.example("progressive-config.example.json")
        readonly = self.root / "prepared"
        write_store(
            readonly,
            [{"id": "original"}],
            [np.ones((1, 128))],
            {"model": "colqwen2", "revision": "prepared", "kind": "documents"},
        )
        metadata = EmbeddingStore(readonly).data_path / "metadata.json"
        original = metadata.read_bytes()
        config["indexes"].insert(
            1, {"name": "prepared", "path": "prepared", "model": "colqwen2"}
        )
        runtime = RetrievalRuntime(config, self.root)
        result = refresh_many(
            runtime,
            {
                "names": ["text", "prepared", "visual32"],
                "paths": [str(self.root / "shared-documents")],
            },
        )
        self.assertFalse(result["ok"])
        self.assertEqual([row["ok"] for row in result["indexes"]], [True, False, True])
        self.assertEqual(result["indexes"][1]["error"]["type"], "ValueError")
        self.assertEqual(metadata.read_bytes(), original)
        self.assertEqual(
            EmbeddingStore(self.root / "indexes/text").records[0]["id"], "page-1"
        )
        self.assertEqual(
            len(EmbeddingStore(self.root / "indexes/visual32").vectors(0)), 32
        )
        self.assertEqual(result["written"], 2)

    def test_numeric_aggregation_excludes_booleans_nonfinite_and_nested_values(self):
        from multivector.batch import refresh_many

        runtime = SimpleNamespace(
            entries=[{"name": "first"}, {"name": "second", "enabled": False}],
            refresh=lambda request: {
                "scanned": 2 if request["name"] == "first" else 3,
                "written": True,
                "deleted": float("nan"),
                "skipped": {"count": 9},
            },
        )
        result = refresh_many(runtime, {"names": ["first", "second"]})
        self.assertTrue(result["ok"])
        self.assertEqual(
            [result[key] for key in ("scanned", "written", "deleted", "skipped")],
            [5, 0, 0, 0],
        )


if __name__ == "__main__":
    unittest.main()
