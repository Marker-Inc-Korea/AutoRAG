import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from multivector.store import EmbeddingStore, write_store


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.meta = {"model": "colbert", "revision": "abc", "dimension": 128}
        self.vector = np.eye(2, 128, dtype=np.float16)

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip_source_and_attention(self):
        path = self.root / "index"
        write_store(
            path,
            [{"id": "a", "source_path": "/paper.pdf", "page_number_1based": 3}],
            [self.vector],
            self.meta,
            attention_scores=[np.array([0.1, 0.9])],
            visual_masks=[np.array([False, True])],
        )
        store = EmbeddingStore(path)
        self.assertEqual(store.records[0]["page_number_1based"], 3)
        np.testing.assert_array_equal(store.vectors(0), self.vector)
        np.testing.assert_allclose(store.attention(0), [0.1, 0.9])
        np.testing.assert_array_equal(store.visual_mask(0), [False, True])
        self.assertEqual(store.metadata["revision"], "abc")

    def test_refresh_publishes_new_snapshot_and_removes_deleted_records(self):
        path = self.root / "index"
        write_store(path, [{"id": "old"}], [self.vector], self.meta)
        old = EmbeddingStore(path)
        write_store(path, [{"id": "new"}], [self.vector[:1]], self.meta, overwrite=True)
        self.assertEqual([r["id"] for r in old.records], ["old"])
        self.assertEqual([r["id"] for r in EmbeddingStore(path).records], ["new"])

    def test_duplicate_id_rejected_without_changing_current_snapshot(self):
        path = self.root / "index"
        write_store(path, [{"id": "old"}], [self.vector], self.meta)
        with self.assertRaises(ValueError):
            write_store(
                path,
                [{"id": "a"}, {"id": "a"}],
                [self.vector, self.vector],
                self.meta,
                overwrite=True,
            )
        self.assertEqual(EmbeddingStore(path).records[0]["id"], "old")

    def test_cannot_overwrite_prepared_store(self):
        path = self.root / "prepared"
        path.mkdir()
        (path / "metadata.json").write_text(json.dumps(self.meta))
        with self.assertRaises((ValueError, FileExistsError)):
            write_store(path, [{"id": "new"}], [self.vector], self.meta, overwrite=True)

    def test_bad_dimension_nonfinite_and_empty_documents_rejected(self):
        for i, vector in enumerate(
            [np.ones((2, 127)), np.full((1, 128), np.nan), np.empty((0, 128))]
        ):
            with self.subTest(i=i), self.assertRaises(ValueError):
                write_store(self.root / str(i), [{"id": "a"}], [vector], self.meta)

    def test_empty_index_valid_and_readable(self):
        path = self.root / "empty"
        write_store(path, [], [], self.meta)
        store = EmbeddingStore(path)
        self.assertEqual(len(store), 0)
        self.assertEqual(store.flat_vectors.shape, (0, 128))

    def test_prepared_npz_offset_corruption_and_path_escape_rejected(self):
        for case in ["offset", "escape"]:
            with self.subTest(case=case):
                path = self.root / case
                path.mkdir()
                (path / "metadata.json").write_text(json.dumps(self.meta))
                shard = path / "shard.npz"
                np.savez(
                    shard,
                    vectors=self.vector,
                    lengths=np.array([2], dtype=np.int32),
                    offsets=np.array([0, 3 if case == "offset" else 2], dtype=np.int64),
                )
                row = {
                    "id": "a",
                    "shard": "../outside.npz" if case == "escape" else "shard.npz",
                    "row_in_shard": 0,
                    "offset": 0,
                    "length": 2,
                }
                (path / "manifest.jsonl").write_text(json.dumps(row) + "\n")
                with self.assertRaises(ValueError):
                    EmbeddingStore(path)


if __name__ == "__main__":
    unittest.main()


class ProvenanceTests(unittest.TestCase):
    def test_writer_rejects_different_vector_revision(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                write_store(
                    Path(root) / "bad",
                    [{"id": "x", "model_revision": "old"}],
                    [np.eye(1, 128, dtype=np.float32)],
                    {"model": "colbert", "revision": "new", "dimension": 128},
                )
