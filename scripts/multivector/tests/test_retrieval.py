import tempfile
import unittest
from pathlib import Path

import numpy as np

from multivector.fusion import reciprocal_rank_fusion
from multivector.retrieval import MaxSimIndex
from multivector.store import EmbeddingStore, write_store


def vector(x, y):
    result = np.zeros(128, dtype=np.float32)
    result[:2] = [x, y]
    return result


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "store"

    def tearDown(self):
        self.tmp.cleanup()

    def index(self, records, arrays, **kwargs):
        write_store(
            self.path,
            records,
            arrays,
            {"model": "colbert", "revision": "abc", "dimension": 128},
        )
        return MaxSimIndex(EmbeddingStore(self.path), **kwargs)

    def test_sum_of_per_query_token_maxima_not_mean_or_single_vector(self):
        index = self.index(
            [{"id": "specialists"}, {"id": "generalist"}],
            [np.stack([vector(1, 0), vector(0, 1)]), np.stack([vector(0.6, 0.6)])],
            block_vectors=2,
        )
        hits = index.search(np.stack([vector(1, 0), vector(0, 1)]), top_k=2)
        self.assertEqual([h["id"] for h in hits], ["specialists", "generalist"])
        self.assertAlmostEqual(hits[0]["score"], 2.0)
        self.assertAlmostEqual(hits[1]["score"], 1.2, places=3)
        self.assertEqual(index.last_statistics["dot_products"], 6)
        self.assertEqual(index.last_statistics["multiply_accumulate_operations"], 768)

    def test_negative_similarities_do_not_match_padding_zero(self):
        index = self.index(
            [{"id": "long"}, {"id": "short"}],
            [np.stack([vector(-0.8, 0), vector(-1, 0)]), np.stack([vector(-0.5, 0)])],
            block_vectors=1,
        )
        hits = index.search(np.stack([vector(1, 0)]), top_k=2)
        self.assertEqual([h["id"] for h in hits], ["short", "long"])
        self.assertLess(hits[0]["score"], 0)

    def test_document_dedup_precedes_cutoff_and_page_citations_are_one_based(self):
        index = self.index(
            [
                {
                    "id": "a1",
                    "doc_id": "a",
                    "source_path": "/a.pdf",
                    "page_number_1based": 2,
                },
                {
                    "id": "a2",
                    "doc_id": "a",
                    "source_path": "/a.pdf",
                    "page_number_1based": 3,
                },
                {
                    "id": "b1",
                    "doc_id": "b",
                    "source_path": "/b.pdf",
                    "page_number_1based": 1,
                },
            ],
            [
                np.stack([vector(1, 0)]),
                np.stack([vector(0.9, 0)]),
                np.stack([vector(0.8, 0)]),
            ],
        )
        query = np.stack([vector(1, 0)])
        docs = index.search(query, top_k=2, unit="document")
        self.assertEqual([h["id"] for h in docs], ["a1", "b1"])
        pages = index.search(query, top_k=2, unit="page")
        self.assertEqual([h["id"] for h in pages], ["a1", "a2"])
        self.assertEqual(pages[0]["metadata"]["pageStart"], 2)
        self.assertEqual(pages[0]["metadata"]["pageEnd"], 2)
        self.assertEqual(pages[0]["source"], "/a.pdf")

    def test_invalid_query_model_and_missing_index_explicit(self):
        index = self.index([{"id": "a"}], [np.stack([vector(1, 0)])])
        for query in [np.ones((1, 127)), np.zeros((0, 128)), np.full((1, 128), np.inf)]:
            with self.subTest(shape=query.shape), self.assertRaises(ValueError):
                index.search(query)
        with self.assertRaises(ValueError):
            index.search(np.stack([vector(1, 0)]), model="colpali")
        with self.assertRaises(ValueError):
            index.search(np.stack([vector(1, 0)]), revision="wrong")

    def test_scope_filters_before_ranking_and_ties_are_stable(self):
        index = self.index(
            [
                {"id": "z", "source_path": "/outside/a.pdf"},
                {"id": "a", "source_path": "/inside/a.pdf"},
                {"id": "b", "source_path": "/inside/b.pdf"},
            ],
            [np.stack([vector(1, 0)])] * 3,
        )
        hits = index.search(np.stack([vector(1, 0)]), scope="/inside", top_k=2)
        self.assertEqual([h["id"] for h in hits], ["a", "b"])

    def test_rrf_merges_same_page_but_preserves_distinct_pages(self):
        first = {
            "id": "text",
            "source": "/a.pdf",
            "score": 9,
            "content": "proof",
            "metadata": {"page_id": "p1", "doc_id": "a", "pageStart": 1, "pageEnd": 1},
        }
        same = {
            "id": "image",
            "source": "/a.pdf",
            "score": 0.1,
            "content": "",
            "metadata": {
                "page_id": "p1",
                "doc_id": "a",
                "pageStart": 1,
                "pageEnd": 1,
                "mirrorKind": "image",
            },
        }
        second = {
            "id": "page2",
            "source": "/a.pdf",
            "score": 0.09,
            "content": "",
            "metadata": {"page_id": "p2", "doc_id": "a", "pageStart": 2, "pageEnd": 2},
        }
        hits = reciprocal_rank_fusion(
            {"text": [first], "image": [same, second]}, top_k=2, unit="page"
        )
        self.assertEqual(len(hits), 2)
        self.assertAlmostEqual(hits[0]["score"], 2 / 61)
        self.assertEqual(hits[0]["metadata"]["page_id"], "p1")
        self.assertEqual(hits[0]["content"], "proof")
        self.assertEqual(hits[1]["metadata"]["page_id"], "p2")


if __name__ == "__main__":
    unittest.main()


class FusionIdentityTests(unittest.TestCase):
    def test_local_page_ids_do_not_merge_different_files(self):
        a = {
            "id": "a",
            "source": "/a.pdf",
            "score": 1,
            "content": "",
            "metadata": {"page_id": "0", "pageStart": 1, "pageEnd": 1},
        }
        b = {
            "id": "b",
            "source": "/b.pdf",
            "score": 1,
            "content": "",
            "metadata": {"page_id": "0", "pageStart": 1, "pageEnd": 1},
        }
        self.assertEqual(
            len(reciprocal_rank_fusion({"a": [a], "b": [b]}, unit="page")), 2
        )

    def test_unique_rank_positions_after_duplicate_pages(self):
        a = {
            "id": "a",
            "source": "/a.pdf",
            "score": 1,
            "content": "",
            "metadata": {"pageStart": 1, "pageEnd": 1},
        }
        b = {
            "id": "b",
            "source": "/a.pdf",
            "score": 1,
            "content": "",
            "metadata": {"pageStart": 2, "pageEnd": 2},
        }
        result = reciprocal_rank_fusion({"x": [a, a, b]}, unit="page")
        self.assertAlmostEqual(result[1]["score"], 1 / 62)


class NullDocumentIdentityTests(unittest.TestCase):
    def test_null_document_id_does_not_merge_distinct_sources(self):
        hits = [
            {
                "id": name,
                "source": source,
                "score": 1,
                "content": "",
                "metadata": {"doc_id": None},
            }
            for name, source in [("a", "/a.pdf"), ("b", "/b.pdf")]
        ]
        result = reciprocal_rank_fusion({"x": hits}, unit="document")
        self.assertEqual(len(result), 2)


class NullableMetadataTests(unittest.TestCase):
    def test_image_optional_nulls_fall_back_to_pdf_and_empty_text(self):
        from multivector.retrieval import source_hit

        hit = source_hit(
            {
                "id": "a",
                "source_path": None,
                "pdf_path": "paper.pdf",
                "image_path": "page.png",
                "text": None,
                "page_number_1based": 2,
                "pageEnd": None,
            },
            1.0,
            "colqwen2",
            root="/tmp/source",
        )
        self.assertEqual(hit["source"], "/tmp/source/paper.pdf")
        self.assertEqual(hit["content"], "")
        self.assertEqual(hit["metadata"]["pageStart"], 2)
        self.assertEqual(hit["metadata"]["pageEnd"], 2)
