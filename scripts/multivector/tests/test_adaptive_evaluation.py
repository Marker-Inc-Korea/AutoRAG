import copy
import math
import unittest

from multivector.adaptive_evaluation import evaluate_progressive_runs


def response(ids, selected=32, total=100, judge=40):
    return {
        "results": [{"id": identity} for identity in ids],
        "statistics": {"selected_k": selected, "total_ms": total, "judge_ms": judge},
    }


def fixed(ids, total=120):
    return {
        "results": [{"id": identity} for identity in ids],
        "statistics": {"total_ms": total},
    }


class AdaptiveEvaluationTests(unittest.TestCase):
    def test_reports_partial_and_total_recall_losses_without_counting_irrelevant_hits(
        self,
    ):
        adaptive = {
            "partial": response(["a"]),
            "missed": response(["x"], 64, total=50, judge=20),
            "irrelevant": response(["x"], total=10, judge=0),
        }
        baseline = {
            "partial": fixed(["a", "b"]),
            "missed": fixed(["c"]),
            "irrelevant": fixed(["z"]),
        }
        qrels = {
            "partial": {"a": 1, "b": 1},
            "missed": {"c": 1},
            "irrelevant": {"z": 0, "never-found": 1},
            "unmeasured": {"outside-run": 1},
        }
        report = evaluate_progressive_runs(adaptive, baseline, qrels)
        self.assertEqual(report["false_early_stop"]["query_ids"], ["missed"])
        self.assertEqual(
            report["harmful_early_stop"]["query_ids"], ["missed", "partial"]
        )
        self.assertEqual(report["false_early_stop"]["count"], 1)
        self.assertEqual(report["harmful_early_stop"]["count"], 2)
        self.assertAlmostEqual(report["false_early_stop"]["rate_all_queries"], 1 / 3)
        self.assertAlmostEqual(
            report["harmful_early_stop"]["rate_eligible_early"], 2 / 3
        )
        self.assertEqual(report["lost_relevant_page_count"], 2)
        self.assertEqual(report["per_query"]["partial"]["lost_relevant_ids"], ["b"])
        self.assertEqual(
            report["selected_k_distribution"], {"32": 2, "64": 1, "128": 0}
        )
        self.assertAlmostEqual(report["adaptive"]["aggregate"]["recall_at_10"], 1 / 6)
        self.assertAlmostEqual(report["fixed128"]["aggregate"]["recall_at_10"], 2 / 3)
        self.assertAlmostEqual(report["adaptive"]["aggregate"]["mrr_at_10"], 1 / 3)
        self.assertEqual(report["adaptive"]["aggregate"]["p95_latency_ms"], 100)
        self.assertEqual(report["p95_judge_ms"], 40)
        self.assertEqual(report["coverage"]["evaluated_queries"], 3)
        self.assertEqual(report["coverage"]["excluded_qrels_query_ids"], ["unmeasured"])

    def test_k128_losses_are_not_early_stop_errors(self):
        report = evaluate_progressive_runs(
            {"q": response([], 128)}, {"q": fixed(["a"])}, {"q": {"a": 1}}
        )
        self.assertEqual(report["eligible_early_query_count"], 0)
        self.assertEqual(report["false_early_stop"]["count"], 0)
        self.assertEqual(report["harmful_early_stop"]["count"], 0)
        self.assertEqual(report["lost_relevant_page_count"], 0)
        self.assertIsNone(report["false_early_stop"]["rate_eligible_early"])
        self.assertEqual(report["per_query"]["q"]["lost_relevant_ids"], ["a"])

    def test_deduplicates_page_identity_before_cutoff_across_different_chunk_ids(self):
        hits = [
            {"id": "chunk-a", "source": "d.pdf", "metadata": {"pageStart": 1}},
            {"id": "chunk-a2", "source": "d.pdf", "metadata": {"pageStart": 1}},
            {"id": "chunk-b", "source": "d.pdf", "metadata": {"pageStart": 2}},
        ]
        adaptive = response([])
        adaptive["results"] = hits
        baseline = fixed([])
        baseline["results"] = [hits[0], hits[2]]
        report = evaluate_progressive_runs(
            {"q": adaptive},
            {"q": baseline},
            {"q": {"d.pdf#page=1": 2, "d.pdf#page=2": 1}},
            k=2,
        )
        self.assertEqual(report["adaptive"]["aggregate"]["recall_at_2"], 1)
        self.assertEqual(report["adaptive"]["aggregate"]["ndcg_at_2"], 1)
        self.assertEqual(report["harmful_early_stop"]["count"], 0)

    def test_rates_name_both_denominators_when_only_one_query_stops_early(self):
        report = evaluate_progressive_runs(
            {"early": response([]), "late": response([], 128)},
            {"early": fixed(["a"]), "late": fixed(["a"])},
            {"early": {"a": 1}, "late": {"a": 1}},
        )
        self.assertEqual(report["false_early_stop"]["rate_all_queries"], 0.5)
        self.assertEqual(report["false_early_stop"]["rate_eligible_early"], 1)

    def test_rejects_mismatched_runs_missing_qrels_and_empty_comparisons(self):
        for adaptive, baseline, qrels in [
            ({"a": response([])}, {"b": fixed([])}, {"a": {}, "b": {}}),
            ({"a": response([])}, {"a": fixed([])}, {"b": {}}),
            ({}, {}, {"a": {}}),
        ]:
            with self.subTest(adaptive=adaptive), self.assertRaises(ValueError):
                evaluate_progressive_runs(adaptive, baseline, qrels)

    def test_rejects_unmeasured_or_invalid_selection_and_timing(self):
        invalid = []
        for value in [None, True, 32.0, "32", 0]:
            item = response([])
            item["statistics"]["selected_k"] = value
            invalid.append(item)
        for key in ["total_ms", "judge_ms"]:
            item = response([])
            del item["statistics"][key]
            invalid.append(item)
            for value in [True, "10", -1, math.nan, math.inf]:
                item = response([])
                item["statistics"][key] = value
                invalid.append(item)
        invalid.extend(
            [{}, {"results": [], "statistics": []}, response([], total=5, judge=10)]
        )
        for item in invalid:
            with self.subTest(response=item), self.assertRaises(ValueError):
                evaluate_progressive_runs({"q": item}, {"q": fixed([])}, {"q": {}})
        missing_baseline_time = fixed([])
        del missing_baseline_time["statistics"]["total_ms"]
        with self.assertRaises(ValueError):
            evaluate_progressive_runs(
                {"q": response([])}, {"q": missing_baseline_time}, {"q": {}}
            )

    def test_inputs_are_unchanged_and_conflicting_selection_metadata_fails(self):
        adaptive = {"q": response(["a"])}
        baseline = {"q": fixed(["a"])}
        before = copy.deepcopy((adaptive, baseline))
        evaluate_progressive_runs(adaptive, baseline, {"q": {"a": 1}})
        self.assertEqual((adaptive, baseline), before)
        adaptive["q"]["selectedK"] = 64
        with self.assertRaises(ValueError):
            evaluate_progressive_runs(adaptive, baseline, {"q": {"a": 1}})

    def test_explicit_no_visual_timeout_keeps_all_query_metrics_and_denominator(self):
        timeout = response([], selected=None, total=30000, judge=0)
        timeout["statistics"]["stop_reason"] = "time_budget"
        report = evaluate_progressive_runs(
            {"timeout": timeout, "early": response([])},
            {"timeout": fixed(["a"]), "early": fixed(["a"])},
            {"timeout": {"a": 1}, "early": {"a": 1}},
        )
        self.assertEqual(report["query_count"], 2)
        self.assertEqual(report["selected_k_distribution"]["no_visual"], 1)
        self.assertEqual(report["eligible_early_query_count"], 1)
        self.assertEqual(report["false_early_stop"]["query_ids"], ["early"])
        self.assertEqual(report["false_early_stop"]["rate_all_queries"], 0.5)
        self.assertEqual(report["false_early_stop"]["rate_eligible_early"], 1)
        self.assertEqual(report["adaptive"]["aggregate"]["latency_query_count"], 2)
        self.assertEqual(report["p95_total_ms"]["adaptive"], 30000)
        self.assertEqual(report["adaptive"]["per_query"]["timeout"]["recall_at_10"], 0)

    def test_failed_visual_indexes_keep_text_recall_in_comparison(self):
        for reason in ["visual_unavailable", "max_k"]:
            text_only = response(["a"], selected=None, total=20, judge=0)
            text_only["statistics"]["stop_reason"] = reason
            report = evaluate_progressive_runs(
                {"q": text_only}, {"q": fixed(["a", "b"])}, {"q": {"a": 1, "b": 1}}
            )
            with self.subTest(reason=reason):
                self.assertEqual(report["selected_k_distribution"]["no_visual"], 1)
                self.assertEqual(report["adaptive"]["aggregate"]["recall_at_10"], 0.5)
                self.assertEqual(report["eligible_early_query_count"], 0)

    def test_failed_final_stage_is_not_counted_as_an_early_stop(self):
        adaptive = {}
        for query, reason in [
            ("failure", "visual_unavailable"),
            ("legacy_failure", "max_k"),
            ("timeout", "time_budget"),
        ]:
            adaptive[query] = response([], selected=64)
            adaptive[query]["statistics"]["stop_reason"] = reason
        report = evaluate_progressive_runs(
            adaptive,
            {qid: fixed(["a"]) for qid in adaptive},
            {qid: {"a": 1} for qid in adaptive},
        )
        self.assertEqual(report["query_count"], 3)
        self.assertEqual(report["eligible_early_query_count"], 1)
        self.assertEqual(report["false_early_stop"]["query_ids"], ["timeout"])
        self.assertEqual(report["false_early_stop"]["rate_all_queries"], 1 / 3)
        self.assertEqual(report["adaptive"]["aggregate"]["latency_query_count"], 3)

    def test_no_visual_requires_explicit_null_and_valid_reason(self):
        for reason in [None, "supported"]:
            item = response([], selected=None)
            item["statistics"]["stop_reason"] = reason
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                evaluate_progressive_runs({"q": item}, {"q": fixed([])}, {"q": {}})
        item = response([])
        del item["statistics"]["selected_k"]
        item["statistics"]["stop_reason"] = "time_budget"
        with self.assertRaises(ValueError):
            evaluate_progressive_runs({"q": item}, {"q": fixed([])}, {"q": {}})


if __name__ == "__main__":
    unittest.main()
