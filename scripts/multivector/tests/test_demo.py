import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from multivector.demo import DemoApplication, create_server
from multivector.encoders import EncodedDocument
from multivector.store import write_store


class DemoEncoder:
    queries = []
    documents = []

    def __init__(
        self, model, model_path, device="cpu", revision=None, attention_layers=None
    ):
        self.model = model
        self.model_path = Path(model_path)
        self.device = device
        self.revision = revision
        self.attention_layers = attention_layers

    def encode_queries(self, texts):
        type(self).queries.extend(texts)
        value = np.zeros((1, 128), dtype=np.float32)
        value[0, 0] = 1
        return [value.copy() for _ in texts]

    def encode_documents(self, records, attention=False):
        type(self).documents.extend(record["id"] for record in records)
        vector = np.zeros((130, 128), dtype=np.float32)
        vector[:, 0] = 1
        return [EncodedDocument(vector.copy()) for _ in records]


class DemoHttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.patch = patch("multivector.runtime.ModelEncoder", DemoEncoder)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        DemoEncoder.queries = []
        DemoEncoder.documents = []
        self.source = self.base / "paper.pdf"
        self.source.write_bytes(b"%PDF-1.7\n0123456789abcdef")
        self.image = self.base / "page.png"
        self.image.write_bytes(b"png fixture")
        self.web = self.base / "web"
        self.web.mkdir()
        (self.web / "index.html").write_bytes(b'<main id="comparison"></main>')
        (self.web / "demo.js").write_bytes(b"globalThis.ready=true;")
        (self.web / "demo.css").write_bytes(b"main{display:grid}")
        examples = {
            "examples": [
                {
                    "id": "q1",
                    "query": "original question",
                    "label": "table",
                    "dataset": "vidore",
                    "relevant_page_ids": ["p1"],
                }
            ]
        }
        (self.base / "examples.json").write_text(json.dumps(examples))
        value = np.zeros((2, 128), dtype=np.float32)
        value[:, 0] = 1
        for name, method in [
            ("full", "full"),
            ("cosine", "cosine"),
            ("clustering", "clustering"),
        ]:
            write_store(
                self.base / name,
                [
                    {
                        "id": "p1",
                        "page_id": "p1",
                        "doc_id": "paper",
                        "source_path": str(self.source),
                        "pdf_path": str(self.source),
                        "image_path": str(self.image),
                        "page_number_1based": 2,
                    }
                ],
                [value],
                {
                    "model": "colqwen2",
                    "revision": "test",
                    "kind": "documents",
                    "compression": {"method": method, "max_vectors": 128},
                },
            )
        benchmark = {
            "reports": [
                {
                    "name": "repeated-live",
                    "query_encoding_included": True,
                    "repeats": 3,
                    "rows": [
                        {
                            "variant": "full",
                            "ndcg_at_10": 0.7,
                            "p95_latency_ms": 50,
                            "p95_range_ms": [40, 60],
                        }
                    ],
                }
            ]
        }
        (self.base / "benchmark.json").write_text(json.dumps(benchmark))
        self.config = {
            "source_root": ".",
            "device": "cpu",
            "unit": "page",
            "models": {"colqwen2": {"path": "model", "revision": "test"}},
            "indexes": [
                {"name": name, "path": name, "model": "colqwen2"}
                for name in ["full", "cosine", "clustering"]
            ],
            "demo": {
                "datasets": [
                    {
                        "id": "vidore",
                        "label": "ViDoRe",
                        "index_names": ["full", "cosine", "clustering"],
                    }
                ],
                "examples_path": "examples.json",
                "benchmark_paths": ["benchmark.json"],
                "data_dir": "demo-data",
            },
        }
        self.app = DemoApplication(self.config, self.base, web_root=self.web)
        self.server = create_server(self.app, port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_server)

    def stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection(
            "127.0.0.1", self.server.server_port, timeout=10
        )
        payload = json.dumps(body).encode() if isinstance(body, dict) else body
        request_headers = dict(headers or {})
        if isinstance(body, dict):
            request_headers.setdefault("Content-Type", "application/json")
        connection.request(method, path, body=payload, headers=request_headers)
        response = connection.getresponse()
        result = (response.status, dict(response.getheaders()), response.read())
        connection.close()
        return result

    def search(self, query="original question", **extra):
        status, headers, body = self.request(
            "POST",
            "/api/search",
            {"query": query, "dataset": "vidore", "top_k": 5, **extra},
        )
        self.assertEqual(status, 200, body)
        return json.loads(body)

    def test_overview_is_model_free_and_preserves_benchmark_protocol(self):
        status, _, body = self.request("GET", "/api/overview")
        data = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(
            [item["name"] for item in data["datasets"][0]["variants"]],
            ["full", "cosine", "clustering"],
        )
        self.assertEqual(data["datasets"][0]["variants"][0]["vectors"], 2)
        self.assertEqual(data["benchmark"]["reports"][0]["repeats"], 3)
        self.assertEqual(
            data["benchmark"]["reports"][0]["rows"][0]["p95_range_ms"], [40, 60]
        )
        self.assertEqual(DemoEncoder.queries, [])
        self.assertFalse(self.app.runtime._indexes)

    def test_live_comparison_shares_query_and_serves_original_page_assets(self):
        result = self.search(example_id="q1")
        self.assertEqual(len(DemoEncoder.queries), 1)
        self.assertEqual(len(result["methods"]), 3)
        self.assertEqual(result["statistics"]["encoded_query_count"], 1)
        for method in result["methods"]:
            hit = method["results"][0]
            self.assertAlmostEqual(hit["score"], 1)
            self.assertEqual(hit["page_start"], 2)
            self.assertEqual(hit["page_end"], 2)
            self.assertTrue(hit["judged_relevant"])
            self.assertEqual(hit["metadata"]["page_id"], "p1")
            self.assertTrue(hit["pdf_url"].endswith("#page=2"))
            asset = self.request("GET", hit["thumbnail_url"])
            self.assertEqual(asset[0], 200)
            self.assertEqual(asset[2], self.image.read_bytes())
        arbitrary = self.search(query="different wording")
        self.assertNotIn("judged_relevant", arbitrary["methods"][0]["results"][0])

    def test_pdf_byte_ranges_and_invalid_range(self):
        hit = self.search()["methods"][0]["results"][0]
        path = hit["pdf_url"].split("#")[0]
        status, headers, body = self.request(
            "GET", path, headers={"Range": "bytes=5-9"}
        )
        self.assertEqual(status, 206)
        self.assertEqual(body, self.source.read_bytes()[5:10])
        self.assertEqual(
            headers["Content-Range"], f"bytes 5-9/{self.source.stat().st_size}"
        )
        suffix = self.request("GET", path, headers={"Range": "bytes=-4"})
        self.assertEqual(suffix[2], self.source.read_bytes()[-4:])
        invalid = self.request("GET", path, headers={"Range": "bytes=999-1000"})
        self.assertEqual(invalid[0], 416)
        self.assertEqual(
            invalid[1]["Content-Range"], f"bytes */{self.source.stat().st_size}"
        )

    def test_unknown_assets_traversal_and_cross_origin_posts_are_denied(self):
        for path in [
            "/api/assets/" + "a" * 64,
            "/api/assets/../../examples.json",
            "/%2e%2e/examples.json",
            "/examples.json",
        ]:
            with self.subTest(path=path):
                self.assertEqual(self.request("GET", path)[0], 404)
        rejected = self.request(
            "POST",
            "/api/search",
            {"query": "question", "dataset": "vidore"},
            headers={"Origin": "https://example.org"},
        )
        self.assertEqual(rejected[0], 403)
        self.assertEqual(DemoEncoder.queries, [])

    def test_input_validation_and_partial_errors_are_visible(self):
        invalid = self.request(
            "POST", "/api/search", {"query": "question", "dataset": "missing"}
        )
        self.assertEqual(invalid[0], 400)
        for top_k in [0, 11, True]:
            self.assertEqual(
                self.request(
                    "POST",
                    "/api/search",
                    {"query": "question", "dataset": "vidore", "top_k": top_k},
                )[0],
                400,
            )
        malformed = self.request(
            "POST", "/api/search", b"not json", {"Content-Type": "application/json"}
        )
        self.assertEqual(malformed[0], 400)
        self.app.runtime.entries[1]["revision"] = "wrong"
        result = self.search()
        self.assertEqual(len(result["methods"]), 2)
        self.assertEqual(result["diagnostics"][0]["index"], "cosine")
        self.assertIn("wrong", result["diagnostics"][0]["message"])

    def test_static_head_and_unlisted_files(self):
        self.assertEqual(
            self.request("GET", "/")[2], (self.web / "index.html").read_bytes()
        )
        self.assertEqual(
            self.request("GET", "/demo.js")[1]["Content-Type"],
            "text/javascript; charset=utf-8",
        )
        head = self.request("HEAD", "/")
        self.assertEqual(head[0], 200)
        self.assertEqual(head[2], b"")
        self.assertEqual(
            int(head[1]["Content-Length"]), (self.web / "index.html").stat().st_size
        )


class DemoUploadTests(unittest.TestCase):
    setUp = DemoHttpTests.setUp
    stop_server = DemoHttpTests.stop_server
    request = DemoHttpTests.request
    search = DemoHttpTests.search

    def pdf_bytes(self):
        import io

        import pypdfium2 as pdfium

        document = pdfium.PdfDocument.new()
        try:
            document.new_page(120, 160).close()
            document.new_page(120, 160).close()
            output = io.BytesIO()
            document.save(output)
            return output.getvalue()
        finally:
            document.close()

    def test_explicit_pdf_upload_refresh_and_dataset_selection(self):
        before = self.app.overview()
        self.assertTrue(before["capabilities"]["upload"])
        self.assertTrue(before["capabilities"]["refresh"])
        self.assertNotIn("uploaded", [d["id"] for d in before["datasets"]])
        status, _, body = self.request(
            "POST",
            "/api/upload",
            self.pdf_bytes(),
            {"Content-Type": "application/pdf", "X-Filename": "../../two-pages.pdf"},
        )
        uploaded = json.loads(body)
        self.assertEqual(status, 200, body)
        self.assertEqual(uploaded["filename"], "two-pages.pdf")
        self.assertEqual(DemoEncoder.documents, [])
        status, _, body = self.request(
            "POST", "/api/refresh", {"upload_id": uploaded["upload_id"]}
        )
        refreshed = json.loads(body)
        self.assertEqual(status, 200, body)
        self.assertEqual(refreshed["dataset"], "uploaded")
        self.assertEqual(refreshed["items"], 2)
        self.assertTrue(refreshed["coverage"][0]["all_pages_processed"])
        self.assertEqual(len(DemoEncoder.documents), 2)
        status, _, body = self.request(
            "POST",
            "/api/search",
            {"query": "new paper", "dataset": "uploaded", "top_k": 5},
        )
        result = json.loads(body)
        self.assertEqual(status, 200, body)
        self.assertEqual(len(result["methods"]), 3)
        self.assertEqual(
            [h["page_start"] for h in result["methods"][0]["results"]], [1, 2]
        )
        self.assertEqual(
            {h["source_label"] for h in result["methods"][0]["results"]},
            {"two-pages.pdf"},
        )
        self.assertEqual(len(DemoEncoder.documents), 2)
        original = self.search()
        self.assertEqual(
            original["methods"][0]["results"][0]["metadata"]["page_id"], "p1"
        )

    def test_upload_validation_and_failed_refresh_leave_prepared_data_unchanged(self):
        for payload, mime in [
            (b"not a PDF", "application/pdf"),
            (b"%PDF-1.7", "text/plain"),
        ]:
            with self.subTest(mime=mime):
                self.assertIn(
                    self.request(
                        "POST", "/api/upload", payload, {"Content-Type": mime}
                    )[0],
                    [400, 415],
                )
        self.assertEqual(
            self.request("POST", "/api/refresh", {"upload_id": "../../outside"})[0], 404
        )
        _, _, body = self.request(
            "POST", "/api/upload", b"%PDF-broken", {"Content-Type": "application/pdf"}
        )
        identity = json.loads(body)["upload_id"]
        status, _, _ = self.request("POST", "/api/refresh", {"upload_id": identity})
        self.assertNotEqual(status, 200)
        self.assertNotIn("uploaded", [d["id"] for d in self.app.overview()["datasets"]])
        self.assertEqual(
            self.search()["methods"][0]["results"][0]["metadata"]["page_id"], "p1"
        )

    def test_upload_size_limit(self):
        self.app.max_upload_bytes = 8
        self.assertEqual(
            self.request(
                "POST",
                "/api/upload",
                b"%PDF-" + b"x" * 10,
                {"Content-Type": "application/pdf"},
            )[0],
            413,
        )

    def test_registered_asset_cannot_be_replaced_by_outside_symlink(self):
        hit = self.search()["methods"][0]["results"][0]
        with tempfile.TemporaryDirectory() as other:
            secret = Path(other) / "private.png"
            secret.write_bytes(b"private")
            self.image.unlink()
            self.image.symlink_to(secret)
            self.assertEqual(self.request("GET", hit["thumbnail_url"])[0], 404)


class FakeAnswerService:
    def __init__(self):
        self.calls = []

    def status(self):
        return {
            "enabled": True,
            "configured": True,
            "model": "fixture",
            "budget": {"remaining_requests": 20 - len(self.calls)},
        }

    def answer(self, query, evidence):
        self.calls.append((query, evidence))
        return {
            "answer": "Grounded answer [e1]",
            "citations": evidence,
            "usage": {"total_tokens": 20},
            "cached": False,
            "budget": {"remaining_requests": 20 - len(self.calls)},
            "model": "fixture",
            "elapsed_ms": 1.0,
        }


class DemoAnswerTests(unittest.TestCase):
    setUp = DemoHttpTests.setUp
    stop_server = DemoHttpTests.stop_server
    request = DemoHttpTests.request
    search = DemoHttpTests.search

    def test_answer_is_explicit_and_uses_only_cached_server_evidence(self):
        self.app._answer_service = FakeAnswerService()
        status, _, body = self.request("GET", "/api/overview")
        self.assertTrue(json.loads(body)["capabilities"]["answer"])
        result = self.search()
        self.assertEqual(len(self.app._answer_service.calls), 0)
        self.assertIn("search_id", result)
        with patch("multivector.demo._page_text", return_value="Verified page text"):
            status, _, body = self.request(
                "POST",
                "/api/answer",
                {
                    "search_id": result["search_id"],
                    "method": "cosine",
                    "source_path": "/not-trusted.pdf",
                    "query": "do not use this",
                },
            )
        answer = json.loads(body)
        self.assertEqual(status, 200, body)
        self.assertEqual(answer["citations"][0]["source_label"], "paper.pdf")
        self.assertEqual(answer["citations"][0]["page_start"], 2)
        self.assertEqual(answer["citations"][0]["text"], "Verified page text")
        self.assertEqual(self.app._answer_service.calls[0][0], "original question")

    def test_unknown_and_expired_searches_never_call_answer_provider(self):
        self.app._answer_service = FakeAnswerService()
        first = self.search()
        for i in range(10):
            self.search(query=f"new query {i}")
        for identity in [first["search_id"], "missing"]:
            self.assertEqual(
                self.request(
                    "POST", "/api/answer", {"search_id": identity, "method": "full"}
                )[0],
                404,
            )
        self.assertEqual(self.app._answer_service.calls, [])
        current = self.search()
        self.assertEqual(
            self.request(
                "POST",
                "/api/answer",
                {"search_id": current["search_id"], "method": "other"},
            )[0],
            400,
        )
        self.assertEqual(self.app._answer_service.calls, [])

    def test_missing_credentials_keeps_local_search_available(self):
        result = self.search()
        self.assertFalse(self.app.overview()["capabilities"]["answer"])
        status, _, _ = self.request(
            "POST", "/api/answer", {"search_id": result["search_id"], "method": "full"}
        )
        self.assertEqual(status, 503)
        self.assertEqual(len(self.search()["methods"]), 3)


class DemoOptionalArtifactTests(unittest.TestCase):
    setUp = DemoHttpTests.setUp
    stop_server = DemoHttpTests.stop_server
    request = DemoHttpTests.request
    search = DemoHttpTests.search

    def test_invalid_optional_artifacts_do_not_disable_live_search(self):
        (self.base / "examples.json").write_text("{broken")
        (self.base / "benchmark.json").write_text("{broken")
        status, _, body = self.request("GET", "/api/overview")
        data = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(data["examples"], [])
        self.assertTrue(data["diagnostics"])
        self.assertTrue(data["benchmark"]["reports"][0]["error"])
        self.assertEqual(len(self.search(query="arbitrary query")["methods"]), 3)


class DemoVisionAnswerTests(unittest.TestCase):
    setUp = DemoHttpTests.setUp
    stop_server = DemoHttpTests.stop_server
    request = DemoHttpTests.request
    search = DemoHttpTests.search

    def test_visual_evidence_uses_registered_pixels_and_keeps_payload_private(self):
        import base64
        import io

        from PIL import Image

        self.app.config["answer"] = {"enabled": True, "send_images": True}
        self.app._answer_service = FakeAnswerService()
        Image.new("RGB", (2048, 1024), "white").save(self.image)
        result = self.search()
        with patch("multivector.demo._page_text", return_value=""):
            status, _, body = self.request(
                "POST",
                "/api/answer",
                {
                    "search_id": result["search_id"],
                    "method": "full",
                    "image_data_url": "data:image/jpeg;base64,client-untrusted",
                    "thumbnail_url": "/private/file.png",
                },
            )
        self.assertEqual(status, 200, body)
        evidence = self.app._answer_service.calls[0][1][0]
        self.assertEqual(evidence["text"], "")
        payload = evidence["image_data_url"]
        self.assertTrue(payload.startswith("data:image/jpeg;base64,"))
        with Image.open(
            io.BytesIO(base64.b64decode(payload.split(",", 1)[1]))
        ) as image:
            self.assertEqual(image.size, (1024, 512))
            self.assertEqual(image.format, "JPEG")
        response = json.loads(body)
        self.assertNotIn("image_data_url", response["citations"][0])

    def test_quota_status_disables_answer_capability_and_errors_are_429(self):
        class Exhausted(FakeAnswerService):
            def status(self):
                return {
                    "enabled": True,
                    "configured": True,
                    "budget": {"remaining_requests": 0, "remaining_tokens": 0},
                }

            def answer(self, query, evidence):
                raise ValueError("Qwen quota exhausted")

        self.app._answer_service = Exhausted()
        self.assertFalse(self.app.overview()["capabilities"]["answer"])
        result = self.search()
        with patch("multivector.demo._page_text", return_value="proof"):
            status, _, _ = self.request(
                "POST",
                "/api/answer",
                {"search_id": result["search_id"], "method": "full"},
            )
        self.assertEqual(status, 429)


class DemoAnswerConcurrencyTests(unittest.TestCase):
    setUp = DemoHttpTests.setUp
    stop_server = DemoHttpTests.stop_server
    request = DemoHttpTests.request
    search = DemoHttpTests.search

    def test_waiting_for_provider_does_not_block_local_search(self):
        entered = threading.Event()
        release = threading.Event()
        searched = threading.Event()
        errors = []

        class SlowService(FakeAnswerService):
            def answer(self, query, evidence):
                entered.set()
                release.wait(5)
                return super().answer(query, evidence)

        self.app._answer_service = SlowService()
        prior = self.search()

        def answer():
            try:
                with patch("multivector.demo._page_text", return_value="proof"):
                    status, _, _ = self.request(
                        "POST",
                        "/api/answer",
                        {"search_id": prior["search_id"], "method": "full"},
                    )
                if status != 200:
                    errors.append(status)
            except Exception as error:
                errors.append(str(error))

        def search():
            try:
                self.search(query="another local query")
                searched.set()
            except Exception as error:
                errors.append(str(error))

        pending = threading.Thread(target=answer)
        pending.start()
        self.assertTrue(entered.wait(2))
        local = threading.Thread(target=search)
        local.start()
        try:
            progressed = searched.wait(1.5)
        finally:
            release.set()
            pending.join(timeout=5)
            local.join(timeout=5)
        self.assertTrue(progressed)
        self.assertEqual(errors, [])


class DemoUploadModelOverrideTests(unittest.TestCase):
    setUp = DemoHttpTests.setUp
    stop_server = DemoHttpTests.stop_server
    request = DemoHttpTests.request
    search = DemoHttpTests.search
    pdf_bytes = DemoUploadTests.pdf_bytes

    def test_uploaded_indexes_keep_the_encoder_overrides_used_for_refresh(self):
        for entry in self.app.runtime.entries:
            entry["model_path"] = "custom-model"
        _, _, body = self.request(
            "POST", "/api/upload", self.pdf_bytes(), {"Content-Type": "application/pdf"}
        )
        identity = json.loads(body)["upload_id"]
        status, _, body = self.request("POST", "/api/refresh", {"upload_id": identity})
        self.assertEqual(status, 200, body)
        status, _, body = self.request(
            "POST", "/api/search", {"query": "question", "dataset": "uploaded"}
        )
        self.assertEqual(status, 200, body)
        self.assertEqual(len(json.loads(body)["methods"]), 3)


class DemoProxyPolicyTests(unittest.TestCase):
    setUp = DemoHttpTests.setUp
    stop_server = DemoHttpTests.stop_server
    request = DemoHttpTests.request

    def test_explicit_proxy_host_and_origin_allowlists_preserve_default_denial(self):
        headers = {
            "Host": "notebook.example.test",
            "Origin": "https://notebook.example.test",
        }
        self.assertEqual(self.request("GET", "/api/overview", headers=headers)[0], 403)
        config = json.loads(json.dumps(self.config))
        config["demo"]["allowed_hosts"] = ["notebook.example.test"]
        config["demo"]["allowed_origins"] = ["https://notebook.example.test"]
        self.app = DemoApplication(config, self.base, web_root=self.web)
        self.server.application = self.app
        self.assertEqual(self.request("GET", "/api/overview", headers=headers)[0], 200)
        self.assertEqual(
            self.request(
                "GET",
                "/api/overview",
                headers={"Origin": "https://notebook.example.test"},
            )[0],
            200,
        )
        self.assertEqual(
            self.request(
                "GET",
                "/api/overview",
                headers={**headers, "Origin": "https://evil.example"},
            )[0],
            403,
        )
        self.assertEqual(
            self.request(
                "GET", "/api/overview", headers={**headers, "Host": "evil.example"}
            )[0],
            403,
        )

    def test_proxy_allowlists_reject_wildcards_and_non_origin_urls(self):
        for settings in [
            {"allowed_hosts": ["*"]},
            {"allowed_origins": ["*"]},
            {"allowed_origins": ["https://example.test/path"]},
            {"allowed_hosts": ["https://example.test"]},
        ]:
            with self.subTest(settings=settings):
                config = json.loads(json.dumps(self.config))
                config["demo"].update(settings)
                with self.assertRaises(ValueError):
                    DemoApplication(config, self.base, web_root=self.web)


if __name__ == "__main__":
    unittest.main()
