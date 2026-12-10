import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from multivector.judge import EvidenceJudge
from multivector.sample import create_sample_pdf


class FakeService:
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = []
        self.timeout = 45.0

    def complete(self, messages, options=None, *, purpose="sampling"):
        self.calls.append(
            {
                "messages": messages,
                "options": options,
                "purpose": purpose,
                "timeout": self.timeout,
            }
        )
        payload = self.payloads.pop(0)
        if isinstance(payload, Exception):
            raise payload
        if isinstance(payload, dict) and "response" in payload:
            return payload
        return {
            "response": {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(payload)},
                    }
                ]
            },
            "usage": {"prompt_tokens": 40, "completion_tokens": 6, "total_tokens": 46},
            "budget": {"requests_used": len(self.calls)},
        }


class EvidenceJudgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "report.txt"
        self.source.write_text("Digital skills received 18 million euros.")
        self.hit = {
            "id": "passage-1",
            "source": str(self.source),
            "content": self.source.read_text(),
            "metadata": {"pageStart": 2, "pageEnd": 2},
        }
        self.requirement = {
            "id": "r1",
            "requirement": "Identify the largest allocation and its amount.",
            "requires_visual": False,
        }

    def judge(self, payloads, **settings):
        service = FakeService(payloads)
        config = {"enabled": True, "model": "test-model", **settings}
        return EvidenceJudge(config, self.root, self.root, service=service), service

    def supported(self, **citation):
        return {
            "requirements": [
                {
                    "id": "r1",
                    "status": "supported",
                    "evidence": [
                        {
                            "id": "e1",
                            "basis": "text",
                            "quote": "18 million euros",
                            **citation,
                        }
                    ],
                }
            ]
        }

    def test_explicit_enablement_is_required(self):
        for config in ({}, {"enabled": False}, {"enabled": "true"}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                EvidenceJudge(config, self.root, self.root, service=FakeService([]))

    def test_requirements_are_decomposed_once_into_validated_items(self):
        judge, service = self.judge([{"requirements": [self.requirement]}])
        self.assertEqual(judge.requirements("Original question"), [self.requirement])
        self.assertEqual(len(service.calls), 1)
        self.assertEqual(service.calls[0]["purpose"], "requirements")
        self.assertEqual(judge.last_requirements_report["usage"]["total_tokens"], 46)

    def test_requirements_respects_remaining_timeout_and_restores_service(self):
        judge, service = self.judge([{"requirements": [self.requirement]}])
        judge.requirements("Question", timeout_seconds=2)
        self.assertEqual(service.calls[0]["timeout"], 2)
        self.assertEqual(service.timeout, 45)

    def test_supported_requires_a_quote_from_that_evidence(self):
        judge, service = self.judge([self.supported()])
        result = judge.assess("Original question", [self.requirement], [self.hit])
        self.assertTrue(result["sufficient"])
        self.assertEqual(result["unresolved"], [])
        self.assertEqual(result["evidence"][0]["page_start"], 2)
        self.assertEqual(result["evidence"][0]["source"], str(self.source))
        payload = json.loads(service.calls[0]["messages"][1]["content"])
        self.assertEqual(payload["question"], "Original question")

    def test_assessment_subtracts_local_preparation_from_remaining_api_timeout(self):
        judge, service = self.judge([self.supported()])
        with patch("time.monotonic", side_effect=[10.0, 11.25]):
            result = judge.assess(
                "Question", [self.requirement], [self.hit], timeout_seconds=2
            )
        self.assertTrue(result["sufficient"])
        self.assertEqual(service.calls[0]["timeout"], 0.75)
        self.assertEqual(service.timeout, 45)

    def test_expired_preparation_budget_never_starts_an_api_request(self):
        judge, service = self.judge([self.supported()])
        with patch("time.monotonic", side_effect=[10.0, 12.5]):
            result = judge.assess(
                "Question", [self.requirement], [self.hit], timeout_seconds=2
            )
        self.assertFalse(result["sufficient"])
        self.assertEqual(result["unresolved"], ["r1"])
        self.assertEqual(service.calls, [])
        self.assertTrue(result["errors"])

    def test_unknown_citation_or_fabricated_quote_fails_closed(self):
        for citation in ({"id": "e9"}, {"quote": "99 million euros"}, {"quote": ""}):
            with self.subTest(citation=citation):
                judge, _ = self.judge([self.supported(**citation)])
                result = judge.assess("Question", [self.requirement], [self.hit])
                self.assertFalse(result["sufficient"])
                self.assertEqual(result["unresolved"], ["r1"])

    def test_quote_on_another_page_does_not_validate_wrong_citation(self):
        other = {
            **self.hit,
            "id": "other",
            "content": "Other information",
            "metadata": {"pageStart": 3, "pageEnd": 3},
        }
        judge, _ = self.judge([self.supported(id="e2")])
        result = judge.assess("Question", [self.requirement], [self.hit, other])
        self.assertFalse(result["sufficient"])

    def test_missing_conflicting_and_missing_requirement_ids_do_not_stop(self):
        for rows in (
            [{"id": "r1", "status": "missing", "evidence": []}],
            [{"id": "r1", "status": "conflicting", "evidence": []}],
            [],
            [{"id": "r2", "status": "supported", "evidence": []}],
            [self.supported()["requirements"][0]] * 2,
        ):
            with self.subTest(rows=rows):
                judge, _ = self.judge([{"requirements": rows}])
                result = judge.assess("Question", [self.requirement], [self.hit])
                self.assertFalse(result["sufficient"])
                self.assertEqual(result["unresolved"], ["r1"])

    def test_visual_requirement_needs_actual_image_basis(self):
        visual = {**self.requirement, "requires_visual": True}
        judge, service = self.judge([])
        result = judge.assess("Question", [visual], [self.hit])
        self.assertFalse(result["sufficient"])
        self.assertEqual(service.calls, [])

    def test_nullable_page_end_preserves_the_cited_page(self):
        hit = {**self.hit, "metadata": {"pageStart": 2, "pageEnd": None}}
        judge, _ = self.judge([self.supported()])
        result = judge.assess("Question", [self.requirement], [hit])
        self.assertTrue(result["sufficient"])
        self.assertEqual(result["evidence"][0]["page_end"], 2)

    def test_image_basis_requires_image_actually_sent(self):
        payload = self.supported(
            basis="image",
            quote="",
            image_support="The tallest bar is labelled Digital skills.",
        )
        judge, _ = self.judge([payload], send_images=False)
        result = judge.assess("Question", [self.requirement], [self.hit])
        self.assertFalse(result["sufficient"])

    def test_visual_support_uses_only_trusted_bounded_image(self):
        image = self.root / "page.png"
        Image.new("RGB", (1400, 1400), "white").save(image)
        hit = {
            **self.hit,
            "metadata": {**self.hit["metadata"], "image_path": str(image)},
        }
        payload = self.supported(
            basis="image",
            quote="",
            image_support="The labelled bar shows the largest amount.",
        )
        judge, service = self.judge([payload], send_images=True)
        result = judge.assess(
            "Question", [{**self.requirement, "requires_visual": True}], [hit]
        )
        self.assertTrue(result["sufficient"])
        blocks = service.calls[0]["messages"][1]["content"]
        self.assertEqual(sum(block["type"] == "image_url" for block in blocks), 1)
        self.assertNotIn("image_data_url", result["evidence"][0])

    def test_untrusted_source_is_not_sent_and_does_not_call_api(self):
        outside = self.root.parent / "outside-judge-fixture.txt"
        hit = {**self.hit, "source": str(outside)}
        judge, service = self.judge([])
        result = judge.assess("Question", [self.requirement], [hit])
        self.assertFalse(result["sufficient"])
        self.assertEqual(service.calls, [])

    def test_page_ranges_do_not_supply_unverifiable_single_page_quotes(self):
        hit = {**self.hit, "metadata": {"pageStart": 2, "pageEnd": 3}}
        judge, service = self.judge([])
        result = judge.assess("Question", [self.requirement], [hit])
        self.assertFalse(result["sufficient"])
        self.assertEqual(service.calls, [])

    def test_out_of_range_pdf_page_is_never_submitted(self):
        pdf = self.root / "sample.pdf"
        create_sample_pdf(pdf)
        hit = {
            **self.hit,
            "source": str(pdf),
            "metadata": {"pageStart": 99, "pageEnd": 99},
        }
        judge, service = self.judge([])
        result = judge.assess("Question", [self.requirement], [hit])
        self.assertFalse(result["sufficient"])
        self.assertEqual(service.calls, [])
        self.assertEqual(result["diagnostics"][0]["type"], "ValueError")

    def test_pdf_text_is_read_from_actual_selected_page_when_hit_has_no_text(self):
        pdf = self.root / "sample.pdf"
        create_sample_pdf(pdf)
        hit = {**self.hit, "source": str(pdf), "content": ""}
        payload = self.supported(quote="Digital skills")
        judge, _ = self.judge([payload])
        result = judge.assess("Question", [self.requirement], [hit])
        self.assertTrue(result["sufficient"])
        self.assertEqual(result["evidence"][0]["page_start"], 2)

    def test_wrong_page_passage_text_cannot_override_actual_pdf_page(self):
        pdf = self.root / "sample.pdf"
        create_sample_pdf(pdf)
        quote = "Participants by quarter"
        hit = {**self.hit, "source": str(pdf), "content": quote}
        judge, _ = self.judge([self.supported(quote=quote)])
        result = judge.assess("Question", [self.requirement], [hit])
        self.assertFalse(result["sufficient"])
        self.assertEqual(result["unresolved"], ["r1"])

    def test_requirement_schema_is_validated_without_assessment_call(self):
        for row in (
            {**self.requirement, "id": "r9"},
            {**self.requirement, "requires_visual": "true"},
            {**self.requirement, "requirement": ""},
        ):
            judge, _ = self.judge([{"requirements": [row]}])
            with self.subTest(row=row), self.assertRaises(ValueError):
                judge.requirements("Question")

    def test_truncated_or_non_json_response_fails_closed(self):
        for choice in (
            {
                "finish_reason": "length",
                "message": {"content": json.dumps(self.supported())},
            },
            {"finish_reason": "stop", "message": {"content": "invalid JSON"}},
        ):
            judge, _ = self.judge([{"response": {"choices": [choice]}, "usage": {}}])
            result = judge.assess("Question", [self.requirement], [self.hit])
            self.assertFalse(result["sufficient"])

    def test_api_failure_propagates_and_timeout_is_restored(self):
        judge, service = self.judge([TimeoutError("fixture timeout")])
        with self.assertRaises(TimeoutError):
            judge.assess("Question", [self.requirement], [self.hit], timeout_seconds=2)
        self.assertGreater(service.calls[0]["timeout"], 0)
        self.assertLessEqual(service.calls[0]["timeout"], 2)
        self.assertEqual(service.timeout, 45)

    def test_partial_logprobs_are_only_telemetry_and_never_a_stop_threshold(self):
        content = json.dumps(self.supported())
        response = {
            "response": {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": content},
                        "logprobs": {
                            "content": [
                                {"token": "{", "logprob": -20.0, "bytes": [123]},
                                {"token": '"', "logprob": -30.0, "bytes": [34]},
                            ]
                        },
                    }
                ]
            },
            "usage": {"completion_tokens": 6},
        }
        judge, _ = self.judge([response])
        result = judge.assess("Question", [self.requirement], [self.hit])
        self.assertTrue(result["sufficient"])
        self.assertEqual(result["logprobs"]["returned_token_count"], 2)
        self.assertEqual(result["logprobs"]["mean_logprob"], -25)
        self.assertAlmostEqual(result["logprobs"]["token_coverage"], 1 / 3)
        self.assertFalse(result["logprobs"]["reconstructed_matches_response"])

    def test_extreme_logprob_telemetry_cannot_prevent_validated_support(self):
        response = {
            "response": {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(self.supported())},
                        "logprobs": {
                            "content": [{"logprob": -1e308}, {"logprob": -1e308}]
                        },
                    }
                ]
            },
            "usage": {"completion_tokens": 6},
        }
        judge, _ = self.judge([response])
        result = judge.assess("Question", [self.requirement], [self.hit])
        self.assertTrue(result["sufficient"])
        self.assertEqual(result["logprobs"]["mean_logprob"], -1e308)
