import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from multivector.ingest import refresh_records
from multivector.store import EmbeddingStore


class FakeEncoder:
    model = "colbert"
    revision = "fixed"
    attention_layers = None

    def __init__(self):
        self.calls = []

    def encode_documents(self, rows, attention=False):
        self.calls.extend(r["id"] for r in rows)
        if any(r.get("text") == "fail" for r in rows):
            raise RuntimeError("encoding failed")
        return [
            SimpleNamespace(
                vectors=np.eye(2, 128, dtype=np.float32),
                attention_scores=None,
                visual_mask=None,
            )
            for r in rows
        ]


class RefreshTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "index"

    def tearDown(self):
        self.tmp.cleanup()

    def test_unchanged_reused_changed_encoded_and_deleted_removed(self):
        encoder = FakeEncoder()
        refresh_records(
            [{"id": "a", "text": "one"}, {"id": "b", "text": "two"}], self.path, encoder
        )
        encoder.calls.clear()
        result = refresh_records(
            [{"id": "a", "text": "one"}, {"id": "c", "text": "three"}],
            self.path,
            encoder,
        )
        self.assertEqual(encoder.calls, ["c"])
        self.assertEqual(result["reused"], 1)
        self.assertEqual(result["removed"], 1)
        self.assertEqual(
            [r["id"] for r in EmbeddingStore(self.path).records], ["a", "c"]
        )
        encoder.calls.clear()
        refresh_records([{"id": "a", "text": "changed"}], self.path, encoder)
        self.assertEqual(encoder.calls, ["a"])

    def test_failed_encoding_preserves_last_complete_index(self):
        encoder = FakeEncoder()
        refresh_records([{"id": "a", "text": "ok"}], self.path, encoder)
        with self.assertRaises(RuntimeError):
            refresh_records([{"id": "b", "text": "fail"}], self.path, encoder)
        self.assertEqual(EmbeddingStore(self.path).records[0]["id"], "a")

    def test_duplicate_ids_and_no_text_are_errors(self):
        encoder = FakeEncoder()
        for records in [
            [{"id": "a", "text": "x"}, {"id": "a", "text": "y"}],
            [{"id": "a"}],
        ]:
            with self.assertRaises(ValueError):
                refresh_records(records, self.path, encoder)
        self.assertEqual(encoder.calls, [])

    def test_metadata_updates_even_when_vectors_reused(self):
        encoder = FakeEncoder()
        refresh_records(
            [
                {
                    "id": "a",
                    "text": "same",
                    "source_path": "/a.pdf",
                    "page_number_1based": 1,
                }
            ],
            self.path,
            encoder,
        )
        encoder.calls.clear()
        refresh_records(
            [
                {
                    "id": "a",
                    "text": "same",
                    "source_path": "/a.pdf",
                    "page_number_1based": 2,
                }
            ],
            self.path,
            encoder,
        )
        self.assertEqual(encoder.calls, [])
        self.assertEqual(EmbeddingStore(self.path).records[0]["page_number_1based"], 2)


if __name__ == "__main__":
    unittest.main()


class RefreshValidationTests(unittest.TestCase):
    def test_invalid_page_is_rejected_before_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index"
            encoder = FakeEncoder()
            with self.assertRaises(ValueError):
                refresh_records(
                    [{"id": "bad", "text": "proof", "page_number_1based": 0}],
                    path,
                    encoder,
                )
            self.assertFalse((path / "CURRENT").exists())
            self.assertEqual(encoder.calls, [])

    def test_changed_checkpoint_path_reencodes_without_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index"
            encoder = FakeEncoder()
            encoder.revision = None
            encoder.model_path = Path(directory) / "model-v1"
            refresh_records([{"id": "a", "text": "same"}], path, encoder)
            encoder.calls.clear()
            encoder.model_path = Path(directory) / "model-v2"
            refresh_records([{"id": "a", "text": "same"}], path, encoder)
            self.assertEqual(encoder.calls, ["a"])


class PageConventionTests(unittest.TestCase):
    def test_conflicting_and_reversed_page_conventions_rejected(self):
        for fields in [
            {"page_number_1based": 2, "pdf_page_index": 0},
            {"page_number_1based": 2, "pageEnd": 1},
            {"pageStart": 2, "agent_page_number": 3},
        ]:
            with (
                self.subTest(fields=fields),
                tempfile.TemporaryDirectory() as directory,
            ):
                path = Path(directory) / "bad"
                with self.assertRaises(ValueError):
                    refresh_records(
                        [{"id": "a", "text": "proof", **fields}], path, FakeEncoder()
                    )
                self.assertFalse((path / "CURRENT").exists())
