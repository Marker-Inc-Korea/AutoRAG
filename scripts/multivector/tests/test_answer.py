import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from multivector.answer import AnswerService


class Provider(BaseHTTPRequestHandler):
    calls = []
    status_code = 200
    content = "The allocation is 10 million euros [e1]."
    gate = None
    received = None
    redirect_url = None

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.calls.append(
            {"payload": payload, "authorization": self.headers.get("Authorization")}
        )
        if self.received is not None:
            self.received.set()
        if self.gate is not None:
            self.gate.wait(5)
        if self.redirect_url:
            self.send_response(302)
            self.send_header("Location", self.redirect_url)
            self.end_headers()
            return
        self.send_response(self.status_code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        result = {
            "choices": [{"message": {"content": self.content}}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50},
        }
        if self.status_code != 200:
            result = {"error": {"message": "rate limited test-secret"}}
        self.wfile.write(json.dumps(result).encode())

    def log_message(self, *args):
        pass


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "usage.json"
        Provider.calls = []
        Provider.status_code = 200
        Provider.content = "The allocation is 10 million euros [e1]."
        Provider.gate = None
        Provider.received = None
        Provider.redirect_url = None
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.env = patch.dict(
            os.environ,
            {
                "TEST_QWEN_KEY": "test-secret",
                "TEST_QWEN_BASE": f"http://127.0.0.1:{self.server.server_port}/v1",
            },
        )
        self.env.start()
        self.config = {
            "enabled": True,
            "api_key_env": "TEST_QWEN_KEY",
            "base_url_env": "TEST_QWEN_BASE",
            "model": "test-model",
            "allow_local_http": True,
            "max_requests": 2,
            "max_total_tokens": 20000,
            "max_output_tokens": 100,
        }
        self.evidence = [
            {
                "id": "e1",
                "text": "Programme allocation: 10 million euros.",
                "source_label": "report.pdf",
                "page_start": 3,
                "page_end": 3,
                "pdf_url": "/api/assets/" + "a" * 64 + "#page=3",
                "thumbnail_url": "/api/assets/" + "b" * 64,
            }
        ]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.env.stop()
        self.temp.cleanup()

    def test_disabled_and_status_do_not_call_or_write(self):
        service = AnswerService({**self.config, "enabled": False}, self.path)
        self.assertFalse(service.status()["enabled"])
        with self.assertRaises(ValueError):
            service.answer("Question", self.evidence)
        self.assertEqual(len(Provider.calls), 0)
        self.assertFalse(self.path.exists())

    def test_grounded_answer_records_usage_and_cache_avoids_second_call(self):
        service = AnswerService(self.config, self.path)
        answer = service.answer("What allocation?", self.evidence)
        self.assertEqual(answer["citations"][0]["page_start"], 3)
        self.assertEqual(answer["usage"]["total_tokens"], 50)
        self.assertFalse(answer["cached"])
        repeated = service.answer("What allocation?", self.evidence)
        self.assertTrue(repeated["cached"])
        self.assertEqual(len(Provider.calls), 1)
        self.assertEqual(service.status()["budget"]["requests_used"], 1)
        self.assertEqual(service.status()["budget"]["tokens_used"], 50)
        self.assertEqual(Provider.calls[0]["authorization"], "Bearer test-secret")
        self.assertNotIn("test-secret", self.path.read_text())
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)

    def test_request_and_token_caps_prevent_outbound_call(self):
        service = AnswerService({**self.config, "max_requests": 1}, self.path)
        service.answer("First", self.evidence)
        with self.assertRaises(ValueError):
            service.answer("Second", self.evidence)
        self.assertEqual(len(Provider.calls), 1)
        with self.assertRaises(ValueError):
            AnswerService(
                {**self.config, "max_total_tokens": 50},
                Path(self.temp.name) / "tiny.json",
            ).answer("First", self.evidence)
        self.assertEqual(len(Provider.calls), 1)

    def test_failed_provider_call_is_counted_redacted_and_not_retried(self):
        Provider.status_code = 429
        service = AnswerService(self.config, self.path)
        with self.assertRaises(RuntimeError) as raised:
            service.answer("Question", self.evidence)
        self.assertNotIn("test-secret", str(raised.exception))
        self.assertEqual(len(Provider.calls), 1)
        self.assertEqual(service.status()["budget"]["requests_used"], 1)
        self.assertGreater(service.status()["budget"]["budget_tokens_used"], 0)

    def test_invented_citation_is_removed_and_not_registered(self):
        Provider.content = "Unknown [e99]. Supported [e1]."
        result = AnswerService(self.config, self.path).answer("Question", self.evidence)
        self.assertNotIn("[e99]", result["answer"])
        self.assertEqual([citation["id"] for citation in result["citations"]], ["e1"])
        self.assertIn("unknown-citation", result["warnings"])

    def test_empty_evidence_and_invalid_remote_endpoint_do_not_call(self):
        with self.assertRaises(ValueError):
            AnswerService(self.config, self.path).answer(
                "Question", [{"id": "e1", "text": ""}]
            )
        with self.assertRaises(ValueError):
            AnswerService(
                {
                    **self.config,
                    "base_url": "http://remote.example/v1",
                    "base_url_env": None,
                },
                self.path,
            )
        self.assertEqual(len(Provider.calls), 0)

    def test_status_returns_pending_budget_without_waiting_for_provider(self):
        Provider.gate = threading.Event()
        Provider.received = threading.Event()
        service = AnswerService(self.config, self.path)
        with ThreadPoolExecutor(max_workers=2) as executor:
            answer = executor.submit(service.answer, "Question", self.evidence)
            self.assertTrue(Provider.received.wait(2))
            status = executor.submit(service.status)
            try:
                result = status.result(timeout=0.3)
                self.assertEqual(result["budget"]["requests_used"], 1)
            finally:
                Provider.gate.set()
                answer.result(timeout=3)

    def test_provider_redirect_does_not_forward_authorization(self):
        captured = []

        class Receiver(BaseHTTPRequestHandler):
            def do_GET(self):
                captured.append(self.headers.get("Authorization"))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {
                            "choices": [{"message": {"content": "Redirected [e1]."}}],
                            "usage": {
                                "prompt_tokens": 1,
                                "completion_tokens": 1,
                                "total_tokens": 2,
                            },
                        }
                    ).encode()
                )

            def log_message(self, *args):
                pass

        receiver = ThreadingHTTPServer(("127.0.0.1", 0), Receiver)
        thread = threading.Thread(target=receiver.serve_forever, daemon=True)
        thread.start()
        Provider.redirect_url = f"http://127.0.0.1:{receiver.server_port}/capture"
        try:
            with self.assertRaises(RuntimeError):
                AnswerService(self.config, self.path).answer("Question", self.evidence)
            self.assertEqual(captured, [])
            self.assertEqual(len(Provider.calls), 1)
        finally:
            receiver.shutdown()
            receiver.server_close()
            thread.join()

    def test_budget_persists_across_service_restart(self):
        AnswerService(self.config, self.path).answer("First", self.evidence)
        service = AnswerService({**self.config, "max_requests": 1}, self.path)
        with self.assertRaises(ValueError):
            service.answer("Second", self.evidence)
        self.assertEqual(len(Provider.calls), 1)


if __name__ == "__main__":
    unittest.main()
