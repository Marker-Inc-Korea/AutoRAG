import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from multivector.answer import AnswerService


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.environment = patch.dict(
            os.environ, {"TEST_COMPLETION_KEY": "fixture-key"}
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.service = AnswerService(
            {
                "enabled": True,
                "model": "fixture-model",
                "base_url": "https://example.invalid/v1",
                "api_key_env": "TEST_COMPLETION_KEY",
                "max_requests": 2,
                "max_output_tokens": 64,
            },
            Path(self.temp.name) / "usage.json",
        )
        self.messages = [{"role": "user", "content": "A public fixture question"}]
        self.response = {
            "choices": [
                {
                    "message": {"content": "Paris"},
                    "logprobs": {"content": [{"token": "Paris", "logprob": -0.1}]},
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        }

    def test_independent_samples_are_not_answer_cache_hits(self):
        options = {"logprobs": True, "top_logprobs": 2, "temperature": 0.7}
        with patch.object(self.service, "_call", return_value=self.response) as call:
            first = self.service.complete(
                self.messages, options, purpose="self-consistency"
            )
            second = self.service.complete(
                self.messages, options, purpose="self-consistency"
            )
        self.assertEqual(call.call_count, 2)
        self.assertEqual(
            first["response"]["choices"][0]["logprobs"],
            self.response["choices"][0]["logprobs"],
        )
        self.assertEqual(second["budget"]["requests_used"], 2)
        self.assertEqual(second["budget"]["tokens_used"], 22)
        self.assertFalse(self.service._read()["cache"])
        with self.assertRaises(ValueError):
            self.service.complete(self.messages, options)

    def test_unknown_options_fail_before_budget_or_network(self):
        with patch.object(self.service, "_call") as call:
            with self.assertRaises(ValueError):
                self.service.complete(
                    self.messages, {"base_url": "https://other.invalid"}
                )
        call.assert_not_called()
        self.assertEqual(self.service.status()["budget"]["requests_used"], 0)

    def test_failed_sampling_retains_reserved_usage(self):
        with patch.object(
            self.service, "_call", side_effect=RuntimeError("fixture failure")
        ):
            with self.assertRaises(RuntimeError):
                self.service.complete(self.messages)
        budget = self.service.status()["budget"]
        self.assertEqual(budget["requests_used"], 1)
        self.assertGreater(budget["budget_tokens_used"], 0)
        self.assertEqual(self.service._read()["history"][0]["status"], "failed")
