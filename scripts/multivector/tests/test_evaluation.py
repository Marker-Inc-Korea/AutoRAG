import math
import tempfile
import unittest
from pathlib import Path

from multivector.evaluation import (
    compare_runs,
    evaluate_rankings,
    load_qrels,
    ranked_ids,
)


class EvaluationTests(unittest.TestCase):
    def test_graded_metrics_use_all_relevant_documents_and_rank_discounts(self):
        result = evaluate_rankings(
            {"q": [{"id": "x"}, {"id": "b"}, {"id": "a"}, {"id": "c"}]},
            {"q": {"a": 3, "b": 1, "c": 1}},
            k=3,
        )
        metric = result["aggregate"]
        self.assertAlmostEqual(metric["recall_at_3"], 2 / 3)
        self.assertAlmostEqual(
            metric["ndcg_at_3"],
            (1 / math.log2(3) + 3 / 2) / (3 + 1 / math.log2(3) + 1 / 2),
        )
        self.assertAlmostEqual(metric["mrr_at_3"], 1 / 2)
        self.assertEqual(metric["recall_at_k"], metric["recall_at_3"])
        self.assertAlmostEqual(metric["recall_at_10"], 1)

    def test_missing_queries_and_queries_without_positive_qrels_count_as_zero(self):
        result = evaluate_rankings(
            {"present": [{"id": "a"}], "extra": [{"id": "b"}]},
            {"present": {"a": 1}, "missing": {"b": 1}, "no_positive": {"c": 0}},
        )
        self.assertAlmostEqual(result["aggregate"]["recall_at_10"], 1 / 3)
        self.assertEqual(result["per_query"]["missing"]["mrr_at_10"], 0)
        self.assertEqual(result["per_query"]["no_positive"]["ndcg_at_10"], 0)
        self.assertEqual(result["coverage"]["qrels_queries"], 3)
        self.assertEqual(result["coverage"]["ranked_queries"], 1)
        self.assertEqual(
            result["coverage"]["missing_queries"], ["missing", "no_positive"]
        )
        self.assertEqual(result["coverage"]["extra_ranking_queries"], ["extra"])

    def test_document_dedup_happens_before_cutoff_and_accepts_flat_baseline_hits(self):
        hits = [
            {"id": "chunk-a", "doc_id": "wrong", "metadata": {"doc_id": "a"}},
            {"id": "chunk-a2", "metadata": {"doc_id": "a"}},
            {"id": "chunk-b", "doc_id": "b"},
        ]
        self.assertEqual(ranked_ids(hits, unit="document", k=2), ["a", "b"])
        result = evaluate_rankings(
            {"q": hits}, {"q": {"a": 1, "b": 1}}, k=2, unit="doc"
        )
        self.assertEqual(result["aggregate"]["recall_at_2"], 1)
        self.assertEqual(result["per_query"]["q"]["ranked_ids"], ["a", "b"])

    def test_page_ids_preserve_zero_and_distinct_pages_from_same_document(self):
        hits = [
            {
                "id": "chunk-a",
                "source": "report.pdf",
                "metadata": {"page_id": 0, "doc_id": "d"},
            },
            {
                "id": "chunk-b",
                "source": "report.pdf",
                "metadata": {"page_id": "0", "doc_id": "d"},
            },
            {
                "id": "chunk-c",
                "source": "report.pdf",
                "page_id": "1",
                "metadata": {"doc_id": "d"},
            },
        ]
        self.assertEqual(ranked_ids(hits, unit="page"), ["0", "1"])
        result = evaluate_rankings(
            {"q": hits}, {"q": {"0": 1, "1": 1}}, k=2, unit="page"
        )
        self.assertEqual(result["aggregate"]["recall_at_2"], 1)

    def test_page_fallback_converts_known_zero_based_index_and_keeps_spans_whole(self):
        hits = [
            {"id": "a", "source": "d.pdf", "metadata": {"pageStart": 1, "pageEnd": 2}},
            {"id": "b", "source": "d.pdf", "metadata": {"pdf_page_index": 1}},
            {"id": "c", "source": "d.pdf", "metadata": {"page_number_1based": 2}},
        ]
        self.assertEqual(
            ranked_ids(hits, unit="page"), ["d.pdf#pages=1-2", "d.pdf#page=2"]
        )
        result = evaluate_rankings({"q": hits}, {"q": {"d.pdf#page=1": 1}}, unit="page")
        self.assertEqual(result["aggregate"]["recall_at_10"], 0)

    def test_tied_scores_keep_supplied_rank_order(self):
        result = evaluate_rankings(
            {"q": [{"id": "x", "score": 1}, {"id": "a", "score": 1}]}, {"q": {"a": 1}}
        )
        self.assertEqual(result["aggregate"]["mrr_at_10"], 0.5)

    def test_latency_p95_uses_nearest_rank_and_ignores_extra_queries(self):
        result = evaluate_rankings(
            {"a": [], "b": [], "extra": []},
            {"a": {"d": 1}, "b": {"d": 1}},
            latencies_ms={"a": 10, "b": 30, "extra": 1000},
        )
        self.assertEqual(result["aggregate"]["p95_latency_ms"], 30)
        self.assertEqual(result["aggregate"]["latency_query_count"], 2)

    def test_linear_gain_matches_existing_graded_protocol(self):
        result = evaluate_rankings(
            {"q": [{"id": "b"}, {"id": "a"}]}, {"q": {"a": 3, "b": 1}}, k=2
        )
        self.assertAlmostEqual(
            result["aggregate"]["ndcg_at_2"],
            (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3)),
        )

    def test_alternate_gain_and_percentile_require_explicit_options(self):
        result = evaluate_rankings(
            {"q": [{"id": "b"}, {"id": "a"}], "q2": []},
            {"q": {"a": 3, "b": 1}, "q2": {"a": 1}},
            k=2,
            latencies_ms={"q": 10, "q2": 30},
            gain="exponential",
            percentile_method="linear",
        )
        self.assertAlmostEqual(
            result["per_query"]["q"]["ndcg_at_2"],
            (1 + 7 / math.log2(3)) / (7 + 1 / math.log2(3)),
        )
        self.assertEqual(result["aggregate"]["p95_latency_ms"], 29)

    def test_empty_evaluation_reports_zero_metrics_and_absent_latency(self):
        result = evaluate_rankings({}, {})
        self.assertEqual(result["aggregate"]["recall_at_10"], 0)
        self.assertEqual(result["aggregate"]["ndcg_at_10"], 0)
        self.assertEqual(result["aggregate"]["mrr_at_10"], 0)
        self.assertIsNone(result["aggregate"]["p95_latency_ms"])

    def test_invalid_cutoff_units_relevance_and_latency_fail_explicitly(self):
        for cutoff in (0, -1, 1.5, True):
            with self.subTest(cutoff=cutoff), self.assertRaises(ValueError):
                evaluate_rankings({}, {}, k=cutoff)
        with self.assertRaises(ValueError):
            ranked_ids([], unit="paragraph")
        for relevance in (-1, math.nan, math.inf):
            with self.subTest(relevance=relevance), self.assertRaises(ValueError):
                evaluate_rankings({}, {"q": {"d": relevance}})
        for latency in (-1, math.nan, math.inf):
            with self.subTest(latency=latency), self.assertRaises(ValueError):
                evaluate_rankings({}, {"q": {}}, latencies_ms={"q": latency})

    def test_run_comparison_counts_query_recovery_loss_and_partial_relevant_items(self):
        baseline = {
            "recovered": [{"id": "x"}],
            "lost": [{"id": "a"}],
            "partial": [{"id": "a"}],
        }
        candidate = {
            "recovered": [{"id": "a"}],
            "lost": [{"id": "x"}],
            "partial": [{"id": "b"}],
            "extra": [{"id": "a"}],
        }
        qrels = {"recovered": {"a": 1}, "lost": {"a": 1}, "partial": {"a": 1, "b": 1}}
        result = compare_runs(baseline, candidate, qrels)
        self.assertEqual(result["recovered_query_count"], 1)
        self.assertEqual(result["lost_query_count"], 1)
        self.assertEqual(result["recovered_query_ids"], ["recovered"])
        self.assertEqual(result["lost_query_ids"], ["lost"])
        self.assertEqual(result["new_relevant_item_count"], 2)
        self.assertEqual(result["lost_relevant_item_count"], 2)

    def test_qrels_tsv_header_and_trec_four_columns_keep_ids_and_max_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "qrels.tsv"
            path.write_text(
                "query-id\tcorpus-id\tscore\n001\tdoc-a\t1\n001\tdoc-a\t2\n002\tdoc-b\t0\n",
                encoding="utf-8",
            )
            self.assertEqual(
                load_qrels(path), {"001": {"doc-a": 2}, "002": {"doc-b": 0}}
            )
            path.write_text("q1 0 d1 2\nq1 0 d2 1\n", encoding="utf-8")
            self.assertEqual(load_qrels(path), {"q1": {"d1": 2, "d2": 1}})

    def test_malformed_qrels_has_line_number_and_real_path(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "qrels.tsv"
            path.write_text(
                "query-id\tcorpus-id\tscore\nq\td\tinvalid\n", encoding="utf-8"
            )
            with self.assertRaises(ValueError) as raised:
                load_qrels(path)
            self.assertIn(str(path), str(raised.exception))
            self.assertIn(":2:", str(raised.exception))

    def test_literal_qid_is_a_valid_query_id_without_a_header(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "qrels.tsv"
            path.write_text("qid 0 d1 1\n", encoding="utf-8")
            self.assertEqual(load_qrels(path), {"qid": {"d1": 1}})


if __name__ == "__main__":
    unittest.main()
