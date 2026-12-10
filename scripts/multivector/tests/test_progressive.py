import copy
import unittest
from pathlib import Path
from types import SimpleNamespace

from multivector.progressive import search_progressive


def hit(name, page):
    return {
        "id": name,
        "source": "report.pdf",
        "content": name,
        "score": 1.0,
        "metadata": {"pageStart": page, "pageEnd": page},
    }


class Runtime:
    def __init__(self):
        self.config = {
            "progressive": {
                "text_indexes": ["text"],
                "visual_stages": [
                    {"k": k, "index_names": [f"visual{k}"]} for k in (32, 64, 128)
                ],
                "sufficiency": {"mode": "none"},
            }
        }
        self.entries = [{"name": "text", "model": "colbert"}] + [
            {"name": f"visual{k}", "model": "colqwen2"} for k in (32, 64, 128)
        ]
        self.unit = "page"
        self.rank_constant = 60
        self.base_path = Path(".")
        self.source_root = Path(".")
        self.calls = []
        self.fail = set()
        self.invalid_budget = None

    def _index(self, entry):
        k = int(entry["name"].removeprefix("visual"))
        store = SimpleNamespace(
            metadata={
                "compression": {
                    "enabled": True,
                    "method": "clustering",
                    "max_vectors": k,
                }
            },
            lengths=[k + 1 if self.invalid_budget == k else k],
        )
        return SimpleNamespace(store=store), False

    def search(self, query, **options):
        names = options["index_names"]
        self.calls.append((query, copy.deepcopy(options)))
        if any(name in self.fail for name in names):
            raise RuntimeError("fixture retrieval failure")
        name = names[0]
        page = 1 if name == "text" else int(name.removeprefix("visual"))
        return {
            "by_method": {name: [hit(name, page)]},
            "diagnostics": [],
            "statistics": {
                "query_encoding_ms": 1.0,
                "search_ms": 2.0,
                "encoded_query_count": int(len(self.calls) <= 2),
                "cached_query_count": int(len(self.calls) > 2),
            },
        }


class ScoreMarginRuntime(Runtime):
    def __init__(self, k32, k64):
        super().__init__()
        for stage, gap in zip(self.config["progressive"]["visual_stages"], (k32, k64)):
            if gap is not None:
                stage["min_score_gap"] = gap
        self.visual_pages = {
            name: [1, 2] for name in ("visual32", "visual64", "visual128")
        }

    def search(self, query, **options):
        result = super().search(query, **options)
        name = options["index_names"][0]
        if name in self.visual_pages:
            result["by_method"][name] = [
                {**hit(f"{name}-{rank}", page), "score": score}
                for rank, (page, score) in enumerate(
                    zip(self.visual_pages[name], (8.0, 6.0))
                )
            ]
        return result


class Judge:
    def __init__(self, stop_at=1, fail=False):
        self.stop_at = stop_at
        self.fail = fail
        self.calls = []
        self.requirement_calls = 0

    def requirements(self, query, **options):
        self.requirement_calls += 1
        if self.fail:
            raise RuntimeError("fixture API unavailable")
        return [{"id": "r1", "requirement": "reported value", "requires_visual": False}]

    def assess(self, query, requirements, hits, **options):
        self.calls.append(hits)
        sufficient = len(self.calls) >= self.stop_at
        return {
            "sufficient": sufficient,
            "requirements": [],
            "unresolved": [] if sufficient else ["r1"],
        }


class ProgressiveTests(unittest.TestCase):
    def test_visual_only_search_skips_the_configured_text_index(self):
        runtime = Runtime()
        runtime.config["progressive"]["text_indexes"] = []
        result = search_progressive(runtime, "question")
        self.assertEqual(
            [options["index_names"] for _, options in runtime.calls],
            [["visual32"], ["visual64"], ["visual128"]],
        )
        self.assertEqual(set(result["by_method"]), {"visual128"})
        self.assertEqual([row["id"] for row in result["results"]], ["visual128"])
        self.assertFalse(result["diagnostics"])

    def test_visual_only_score_margin_can_stop_at_k32(self):
        runtime = ScoreMarginRuntime(0.1, 0.1)
        runtime.config["progressive"]["text_indexes"] = []
        result = search_progressive(runtime, "question")
        self.assertEqual(result["statistics"]["stop_reason"], "score_margin")
        self.assertEqual(result["statistics"]["selected_k"], 32)
        self.assertEqual(
            [options["index_names"] for _, options in runtime.calls], [["visual32"]]
        )

    def test_score_margin_stops_without_a_judge_when_the_leader_is_clear(self):
        runtime = ScoreMarginRuntime(0.1, 0.1)
        judge = Judge()
        result = search_progressive(runtime, "question", judge=judge)
        self.assertEqual(result["statistics"]["selected_k"], 32)
        self.assertEqual(result["statistics"]["stop_reason"], "score_margin")
        self.assertEqual(result["statistics"]["judge_invocations"], 0)
        self.assertEqual(judge.requirement_calls, 0)
        self.assertFalse(result["sufficiency"]["sufficient"])
        self.assertEqual(
            [row[1]["index_names"] for row in runtime.calls], [["text"], ["visual32"]]
        )

    def test_score_margin_at_the_threshold_widens_to_k64(self):
        runtime = ScoreMarginRuntime(0.25, 0.2)
        result = search_progressive(runtime, "question")
        self.assertEqual(result["statistics"]["selected_k"], 64)
        self.assertEqual(
            [stage["score_margin"]["passed"] for stage in result["stages"]],
            [False, True],
        )

    def test_score_margin_needs_an_agreeing_leader_and_two_distinct_pages(self):
        runtime = ScoreMarginRuntime(0.1, 0.1)
        runtime.visual_pages["visual32"] = [3, 1]
        runtime.visual_pages["visual64"] = [1, 1]
        result = search_progressive(runtime, "question")
        self.assertEqual(result["statistics"]["selected_k"], 128)
        self.assertEqual(result["statistics"]["stop_reason"], "max_k")

    def test_score_margin_does_not_stop_if_the_text_index_failed(self):
        runtime = ScoreMarginRuntime(0.1, 0.1)
        runtime.fail.add("text")
        result = search_progressive(runtime, "question")
        self.assertEqual(result["statistics"]["selected_k"], 128)
        self.assertEqual(result["statistics"]["judge_invocations"], 0)

    def test_score_margin_rejects_invalid_thresholds_before_retrieval(self):
        runtime = ScoreMarginRuntime(0.1, False)
        with self.assertRaisesRegex(ValueError, "min_score_gap"):
            search_progressive(runtime, "question")
        self.assertFalse(runtime.calls)

    def test_score_margin_can_be_enabled_only_at_k64(self):
        runtime = ScoreMarginRuntime(None, 0.1)
        result = search_progressive(runtime, "question")
        self.assertEqual(result["statistics"]["selected_k"], 64)
        self.assertNotIn("score_margin", result["stages"][0])

    def test_score_margin_rejects_an_api_judge_configuration(self):
        runtime = ScoreMarginRuntime(0.1, 0.1)
        runtime.config["progressive"]["sufficiency"] = {"mode": "evidence"}
        with self.assertRaisesRegex(ValueError, "min_score_gap"):
            search_progressive(runtime, "question")
        self.assertFalse(runtime.calls)

    def test_text_is_searched_once_and_only_current_visual_ranking_is_fused(self):
        runtime = Runtime()
        result = search_progressive(runtime, "question")
        self.assertEqual(
            [options["index_names"] for _, options in runtime.calls],
            [["text"], ["visual32"], ["visual64"], ["visual128"]],
        )
        self.assertEqual(
            len({options["query_session"] for _, options in runtime.calls}), 1
        )
        self.assertEqual(
            {row["id"] for row in result["results"]}, {"text", "visual128"}
        )
        self.assertEqual(result["statistics"]["selected_k"], 128)
        self.assertEqual(result["statistics"]["encoded_query_count"], 2)
        self.assertFalse(result["sufficiency"]["sufficient"])
        self.assertEqual(result["sufficiency"]["unresolved"], [])

    def test_supported_requirements_stop_before_loading_larger_index(self):
        runtime, judge = Runtime(), Judge()
        result = search_progressive(runtime, "question", judge=judge)
        self.assertEqual(judge.requirement_calls, 1)
        self.assertEqual(len(judge.calls), 1)
        self.assertEqual(len(runtime.calls), 2)
        self.assertEqual(result["statistics"]["selected_k"], 32)
        self.assertEqual(result["statistics"]["stop_reason"], "supported")

    def test_missing_requirements_advance_and_are_reused(self):
        judge = Judge(stop_at=2)
        result = search_progressive(Runtime(), "question", judge=judge)
        self.assertEqual(judge.requirement_calls, 1)
        self.assertEqual(result["statistics"]["selected_k"], 64)
        self.assertEqual(len(result["stages"]), 2)

    def test_decomposition_error_does_not_claim_support_or_abort_retrieval(self):
        result = search_progressive(Runtime(), "question", judge=Judge(fail=True))
        self.assertEqual(result["statistics"]["selected_k"], 128)
        self.assertFalse(result["sufficiency"]["sufficient"])
        self.assertTrue(result["sufficiency"]["unresolved"])
        self.assertEqual(result["diagnostics"][0]["stage"], "requirements")

    def test_failed_stage_does_not_discard_text_or_later_healthy_stage(self):
        runtime = Runtime()
        runtime.fail.add("visual32")
        result = search_progressive(runtime, "question")
        self.assertEqual(result["statistics"]["selected_k"], 128)
        self.assertTrue(result["diagnostics"])

    def test_full_or_over_budget_store_is_not_used_as_smaller_visual_stage(self):
        runtime = Runtime()
        runtime.invalid_budget = 32
        result = search_progressive(runtime, "question")
        self.assertNotIn(["visual32"], [row[1]["index_names"] for row in runtime.calls])
        self.assertEqual(result["statistics"]["selected_k"], 128)
        self.assertTrue(any(row.get("k") == 32 for row in result["diagnostics"]))

    def test_non_page_units_and_invalid_stage_order_fail_before_search(self):
        runtime = Runtime()
        with self.assertRaises(ValueError):
            search_progressive(runtime, "question", unit="document")
        runtime.config["progressive"]["visual_stages"].reverse()
        with self.assertRaises(ValueError):
            search_progressive(runtime, "question")
        self.assertFalse(runtime.calls)

    def test_expired_budget_keeps_last_stage_and_unresolved_requirements(self):
        runtime = Runtime()
        runtime.config["progressive"]["time_budget_ms"] = 12
        ticks = iter(index * 0.005 for index in range(100))
        result = search_progressive(runtime, "question", clock=lambda: next(ticks))
        self.assertEqual(result["statistics"]["selected_k"], 32)
        self.assertEqual(result["statistics"]["stop_reason"], "time_budget")
        self.assertEqual(result["sufficiency"]["unresolved"], [])
        self.assertFalse(result["sufficiency"]["sufficient"])
        self.assertEqual(len(runtime.calls), 2)

    def test_text_retrieval_can_exhaust_budget_without_a_judge_call(self):
        runtime = Runtime()
        runtime.config["progressive"]["time_budget_ms"] = 5
        judge = Judge()
        ticks = iter(index * 0.01 for index in range(100))
        result = search_progressive(
            runtime, "question", judge=judge, clock=lambda: next(ticks)
        )
        self.assertEqual(judge.requirement_calls, 0)
        self.assertEqual([row["id"] for row in result["results"]], ["text"])
        self.assertEqual(result["statistics"]["stop_reason"], "time_budget")

    def test_slow_requirements_cannot_suppress_the_first_healthy_visual_ranking(self):
        now = [0.0]

        class SlowRequirements(Judge):
            def requirements(self, query, **options):
                result = super().requirements(query, **options)
                now[0] = 2.0
                return result

        runtime, judge = Runtime(), SlowRequirements()
        runtime.config["progressive"]["time_budget_ms"] = 1000
        result = search_progressive(
            runtime, "question", judge=judge, clock=lambda: now[0]
        )
        self.assertEqual(
            [options["index_names"] for _, options in runtime.calls],
            [["text"], ["visual32"]],
        )
        self.assertEqual(result["statistics"]["selected_k"], 32)
        self.assertEqual(result["statistics"]["stop_reason"], "time_budget")
        self.assertEqual(judge.requirement_calls, 1)
        self.assertEqual(judge.calls, [])
        self.assertEqual({row["id"] for row in result["results"]}, {"text", "visual32"})
        self.assertFalse(result["sufficiency"]["sufficient"])

    def test_a_supported_judge_result_after_deadline_cannot_stop_as_supported(self):
        now = [0.0]

        class LateJudge(Judge):
            def assess(self, query, requirements, hits, **options):
                result = super().assess(query, requirements, hits, **options)
                now[0] = 2.0
                return result

        runtime = Runtime()
        runtime.config["progressive"]["time_budget_ms"] = 1000
        result = search_progressive(
            runtime, "question", judge=LateJudge(), clock=lambda: now[0]
        )
        self.assertEqual(result["statistics"]["selected_k"], 32)
        self.assertEqual(result["statistics"]["stop_reason"], "time_budget")
        self.assertFalse(result["sufficiency"]["sufficient"])
        self.assertEqual(result["sufficiency"]["unresolved"], ["r1"])
        self.assertEqual(len(runtime.calls), 2)
        self.assertFalse(
            result["results"][0]["metadata"]["progressiveAssessment"]["sufficient"]
        )

    def test_stage_budgets_must_be_integers_before_any_retrieval(self):
        for value in [32.0, True, "32"]:
            runtime = Runtime()
            runtime.config["progressive"]["visual_stages"][0]["k"] = value
            with self.subTest(k=value), self.assertRaises(ValueError):
                search_progressive(runtime, "question")
            self.assertEqual(runtime.calls, [])

    def test_judge_handoffs_never_receive_zero_or_negative_remaining_time(self):
        class RecordingJudge(Judge):
            def __init__(self):
                super().__init__()
                self.timeouts = []

            def requirements(self, query, **options):
                self.timeouts.append(options["timeout_seconds"])
                return super().requirements(query, **options)

            def assess(self, query, requirements, hits, **options):
                self.timeouts.append(options["timeout_seconds"])
                return super().assess(query, requirements, hits, **options)

        for boundary in range(1, 20):
            runtime, judge = Runtime(), RecordingJudge()
            runtime.config["progressive"]["time_budget_ms"] = 1000
            ticks = iter([0.0] * boundary + [1.0] * 100)
            result = search_progressive(
                runtime, "question", judge=judge, clock=lambda: next(ticks)
            )
            with self.subTest(boundary=boundary):
                self.assertTrue(all(timeout > 0 for timeout in judge.timeouts))
                self.assertEqual(
                    result["statistics"]["judge_invocations"], len(judge.timeouts)
                )

    def test_skipped_decomposition_cannot_leak_a_reused_judges_report(self):
        runtime, judge = Runtime(), Judge()
        judge.last_requirements_report = {"previous_query": "unrelated"}
        runtime.config["progressive"]["time_budget_ms"] = 5
        ticks = iter(index * 0.01 for index in range(100))
        result = search_progressive(
            runtime, "question", judge=judge, clock=lambda: next(ticks)
        )
        self.assertIsNone(result["requirements_report"])
        self.assertEqual(judge.requirement_calls, 0)

    def test_unavailable_final_visual_stage_retains_earlier_ranking_with_failure_reason(
        self,
    ):
        runtime = Runtime()
        runtime.fail.add("visual128")
        result = search_progressive(runtime, "question")
        self.assertEqual(result["statistics"]["selected_k"], 64)
        self.assertEqual(result["statistics"]["stop_reason"], "visual_unavailable")
        self.assertEqual({row["id"] for row in result["results"]}, {"text", "visual64"})
        self.assertEqual(
            result["results"][0]["metadata"]["progressiveAssessment"]["stopReason"],
            "visual_unavailable",
        )
