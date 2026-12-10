import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from multivector.encoders import EncodedDocument
from multivector.runtime import RetrievalRuntime
from multivector.store import EmbeddingStore, write_store


def vector(value=1.0):
    values = np.zeros((1, 128), dtype=np.float32)
    values[0, 0] = value
    return values


class BoundaryEncoder:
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
        type(self).queries.append((self.model, str(self.model_path), list(texts)))
        return [vector() for text in texts]

    def encode_documents(self, records, attention=False):
        type(self).documents.extend(record["id"] for record in records)
        return [
            EncodedDocument(vector(-1.0 if record.get("text") == "negative" else 1.0))
            for record in records
        ]


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.base.joinpath("models").mkdir()
        self.base.joinpath("sources").mkdir()
        BoundaryEncoder.queries = []
        BoundaryEncoder.documents = []
        self.patch = patch("multivector.runtime.ModelEncoder", BoundaryEncoder)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def store(
        self,
        name,
        model="colbert",
        revision="sha",
        kind="documents",
        source="paper.pdf",
        page=1,
        score=1.0,
    ):
        path = self.base / name
        record = {
            "id": name,
            "doc_id": "paper",
            "pdf_path": source,
            "page_number_1based": page,
            "text": name,
        }
        write_store(
            path,
            [record],
            [vector(score)],
            {"model": model, "revision": revision, "kind": kind},
        )
        return path

    def config(self, indexes):
        return {
            "source_root": "sources",
            "device": "cpu",
            "unit": "page",
            "models": {
                "colbert": {"path": "models", "revision": "sha"},
                "colpali": {"path": "models", "revision": "sha"},
            },
            "indexes": indexes,
            "fusion": {"rank_constant": 60},
            "candidate_budget": 100,
        }

    def test_shares_query_encoding_across_full_and_compressed_indexes(self):
        self.store("full")
        self.store("compressed")
        runtime = RetrievalRuntime(
            self.config(
                [
                    {"name": "full", "path": "full", "model": "colbert"},
                    {"name": "small", "path": "compressed", "model": "colbert"},
                ]
            ),
            base_path=self.base,
        )
        first = runtime.search("question")
        self.assertEqual(len(first["results"]), 1)
        self.assertAlmostEqual(first["results"][0]["score"], 2 / 61)
        self.assertEqual(len(BoundaryEncoder.queries), 1)
        self.assertEqual(set(first["by_method"]), {"full", "small"})
        self.assertEqual(first["statistics"]["index_count"], 2)
        self.assertFalse(first["statistics"]["cache_warm_start"])
        self.assertTrue(first["statistics"]["load_included"])
        second = runtime.search("question")
        self.assertTrue(second["statistics"]["cache_warm_start"])
        self.assertFalse(second["statistics"]["load_included"])
        self.assertEqual(len(BoundaryEncoder.queries), 2)

    def test_pdf_page_identity_is_canonical_across_models_and_paths(self):
        self.store("text", source="./paper.pdf")
        self.store(
            "image", model="colpali", source=str(self.base / "sources" / "paper.pdf")
        )
        self.store("next-page", model="colpali", source="paper.pdf", page=2)
        runtime = RetrievalRuntime(
            self.config(
                [
                    {"name": "text", "path": "text", "model": "colbert"},
                    {"name": "image", "path": "image", "model": "colpali"},
                    {"name": "next", "path": "next-page", "model": "colpali"},
                ]
            ),
            base_path=self.base,
        )
        result = runtime.search("question")
        self.assertEqual(len(result["results"]), 2)
        self.assertEqual(result["results"][0]["metadata"]["pageStart"], 1)
        self.assertEqual(result["results"][1]["metadata"]["pageStart"], 2)
        self.assertEqual(
            result["results"][0]["source"], str(self.base / "sources" / "paper.pdf")
        )
        self.assertEqual(len(BoundaryEncoder.queries), 2)

    def test_partial_failure_preserves_success_and_raw_diagnostics(self):
        self.store("good")
        self.store("bad", revision="different-sha")
        runtime = RetrievalRuntime(
            self.config(
                [
                    {"name": "good", "path": "good", "model": "colbert"},
                    {"name": "bad", "path": "bad", "model": "colbert"},
                ]
            ),
            base_path=self.base,
        )
        result = runtime.search("question")
        self.assertEqual(len(result["results"]), 1)
        self.assertEqual(len(result["diagnostics"]), 1)
        self.assertEqual(result["diagnostics"][0]["index"], "bad")
        self.assertIn("different-sha", result["diagnostics"][0]["message"])

    def test_all_failure_raises_explicit_runtime_error_without_encoding(self):
        self.store("bad", kind="queries")
        runtime = RetrievalRuntime(
            self.config([{"name": "bad", "path": "bad", "model": "colbert"}]), self.base
        )
        with self.assertRaisesRegex(RuntimeError, "documents"):
            runtime.search("question")
        self.assertEqual(BoundaryEncoder.queries, [])

    def test_status_is_model_free_and_config_paths_use_base(self):
        config = self.config(
            [{"name": "missing", "path": "does-not-exist", "model": "colbert"}]
        )
        original = copy.deepcopy(config)
        runtime = RetrievalRuntime(config, self.base)
        with patch(
            "multivector.runtime.ModelEncoder",
            side_effect=AssertionError("model initialized"),
        ):
            status = runtime.status()
        self.assertEqual(
            status["indexes"][0]["path"], str(self.base / "does-not-exist")
        )
        self.assertEqual(status["indexes"][0]["model_path"], str(self.base / "models"))
        self.assertEqual(status["source_root"], str(self.base / "sources"))
        self.assertEqual(config, original)

    def test_refresh_invalidates_native_index_and_updates_ranked_contents(self):
        self.store("native", page=1)
        manifest = self.base / "input.jsonl"
        row = {
            "id": "new",
            "doc_id": "paper",
            "pdf_path": "paper.pdf",
            "page_number_1based": 2,
            "text": "positive",
        }
        manifest.write_text(json.dumps(row) + "\n")
        runtime = RetrievalRuntime(
            self.config(
                [
                    {
                        "name": "native",
                        "path": "native",
                        "model": "colbert",
                        "input_manifest": "input.jsonl",
                    }
                ]
            ),
            self.base,
        )
        self.assertEqual(
            runtime.search("question")["results"][0]["metadata"]["pageStart"], 1
        )
        refreshed = runtime.refresh({"name": "native"})
        self.assertEqual(refreshed["items"], 1)
        self.assertEqual(BoundaryEncoder.documents, ["new"])
        self.assertEqual(
            runtime.search("question")["results"][0]["metadata"]["pageStart"], 2
        )
        self.assertEqual(EmbeddingStore(self.base / "native").records[0]["id"], "new")

    def test_readonly_entry_requires_explicit_different_output_for_refresh(self):
        self.store("prepared")
        manifest = self.base / "input.jsonl"
        manifest.write_text(json.dumps({"id": "new", "text": "positive"}) + "\n")
        runtime = RetrievalRuntime(
            self.config([{"name": "prepared", "path": "prepared", "model": "colbert"}]),
            self.base,
        )
        with self.assertRaises(ValueError):
            runtime.refresh({"name": "prepared", "input_manifest": "input.jsonl"})
        result = runtime.refresh(
            {"name": "prepared", "input_manifest": "input.jsonl", "output": "new-index"}
        )
        self.assertEqual(result["output"], str(self.base / "new-index"))
        self.assertEqual(
            EmbeddingStore(self.base / "prepared").records[0]["id"], "prepared"
        )
        self.assertEqual(
            runtime.search("question", unit="item")["results"][0]["id"], "new"
        )

    def test_native_encoder_identity_mismatch_is_rejected_before_query_encoding(self):
        path = self.base / "native"
        record = {"id": "old", "text": "old"}
        write_store(
            path,
            [record],
            [vector()],
            {
                "model": "colbert",
                "revision": "sha",
                "kind": "documents",
                "encoder_identity": {
                    "model": "colbert",
                    "revision": "sha",
                    "model_path": "/different/checkpoint",
                },
            },
        )
        runtime = RetrievalRuntime(
            self.config([{"name": "native", "path": "native", "model": "colbert"}]),
            self.base,
        )
        with self.assertRaisesRegex(RuntimeError, "identity"):
            runtime.search("question")
        self.assertEqual(BoundaryEncoder.queries, [])

    def test_failed_refresh_preserves_searchable_previous_native_version(self):
        self.store("native")
        manifest = self.base / "input.jsonl"
        manifest.write_text(json.dumps({"id": "new", "text": "   "}) + "\n")
        runtime = RetrievalRuntime(
            self.config(
                [
                    {
                        "name": "native",
                        "path": "native",
                        "model": "colbert",
                        "input_manifest": "input.jsonl",
                    }
                ]
            ),
            self.base,
        )
        before = runtime.search("question")["results"][0]["id"]
        with self.assertRaises(ValueError):
            runtime.refresh({"name": "native"})
        self.assertEqual(runtime.search("question")["results"][0]["id"], before)
        self.assertEqual(EmbeddingStore(self.base / "native").records[0]["id"], before)

    def test_prepared_directory_is_never_overwritten_even_with_configured_input(self):
        prepared = self.base / "legacy-prepared"
        prepared.mkdir()
        sentinel = prepared / "metadata.json"
        sentinel.write_text('{"immutable":true}')
        runtime = RetrievalRuntime(
            self.config(
                [
                    {
                        "name": "prepared",
                        "path": "legacy-prepared",
                        "model": "colbert",
                        "input_manifest": "input.jsonl",
                    }
                ]
            ),
            self.base,
        )
        with self.assertRaises(FileExistsError):
            runtime.refresh({"name": "prepared"})
        self.assertEqual(json.loads(sentinel.read_text()), {"immutable": True})
        self.assertEqual(BoundaryEncoder.documents, [])

    def test_scope_and_disabled_indexes_are_respected(self):
        self.store("good")
        runtime = RetrievalRuntime(
            self.config(
                [
                    {"name": "good", "path": "good", "model": "colbert"},
                    {
                        "name": "disabled",
                        "path": "does-not-exist",
                        "model": "colbert",
                        "enabled": False,
                    },
                ]
            ),
            self.base,
        )
        result = runtime.search(
            "question", scope=str(self.base / "sources" / "unrelated")
        )
        self.assertEqual(result["results"], [])
        self.assertEqual(set(result["by_method"]), {"good"})
        self.assertEqual(result["diagnostics"], [])


class RuntimeSelectionTests(unittest.TestCase):
    setUp = RuntimeTests.setUp
    store = RuntimeTests.store
    config = RuntimeTests.config

    def test_index_names_limits_search_before_model_or_other_index_loading(self):
        self.store("selected")
        self.store("excluded", revision="bad")
        runtime = RetrievalRuntime(
            self.config(
                [
                    {"name": "selected", "path": "selected", "model": "colbert"},
                    {"name": "excluded", "path": "excluded", "model": "colbert"},
                ]
            ),
            base_path=self.base,
        )
        result = runtime.search("question", index_names=["selected"])
        self.assertEqual(list(result["by_method"]), ["selected"])
        self.assertEqual(result["diagnostics"], [])
        self.assertNotIn("excluded", runtime._indexes)

    def test_invalid_index_selection_fails_before_loading(self):
        self.store("selected")
        runtime = RetrievalRuntime(
            self.config([{"name": "selected", "path": "selected", "model": "colbert"}]),
            base_path=self.base,
        )
        for selection in [
            ["unknown"],
            ["selected", "selected"],
            [],
            ["selected", None],
            "selected",
        ]:
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                runtime.search("question", index_names=selection)
        self.assertEqual(BoundaryEncoder.queries, [])
        self.assertFalse(runtime._indexes)


class RuntimeQuerySessionTests(unittest.TestCase):
    setUp = RuntimeTests.setUp
    store = RuntimeTests.store
    config = RuntimeTests.config

    def runtime(self, cache=None):
        self.store("full")
        self.store("compressed")
        config = self.config(
            [
                {"name": "full", "path": "full", "model": "colbert"},
                {"name": "small", "path": "compressed", "model": "colbert"},
            ]
        )
        if cache is not None:
            config["query_cache"] = cache
        return RetrievalRuntime(config, self.base)

    def test_session_reuses_query_across_selected_indexes_and_calls(self):
        runtime = self.runtime()
        first = runtime.search("question", index_names=["full"], query_session="step")
        second = runtime.search("question", index_names=["small"], query_session="step")
        self.assertEqual(len(BoundaryEncoder.queries), 1)
        self.assertEqual(first["statistics"]["encoded_query_count"], 1)
        self.assertEqual(first["statistics"]["cached_query_count"], 0)
        self.assertEqual(second["statistics"]["encoded_query_count"], 0)
        self.assertEqual(second["statistics"]["cached_query_count"], 1)
        self.assertEqual(second["statistics"]["query_encoding_ms"], 0)
        self.assertEqual(second["statistics"]["query_cache_scope"], "session")

    def test_no_session_keeps_request_only_encoding_and_ignores_session_cache(self):
        runtime = self.runtime()
        runtime.search("question", query_session="step")
        for _ in range(2):
            result = runtime.search("question")
            self.assertEqual(result["statistics"]["encoded_query_count"], 1)
            self.assertEqual(result["statistics"]["cached_query_count"], 0)
            self.assertEqual(result["statistics"]["query_cache_scope"], "request")
        self.assertEqual(len(BoundaryEncoder.queries), 3)

    def test_different_queries_and_sessions_do_not_reuse_vectors(self):
        runtime = self.runtime()
        runtime.search("first", query_session="a")
        runtime.search("second", query_session="a")
        runtime.search("second", query_session="b")
        runtime.search("first", query_session="a")
        self.assertEqual(len(BoundaryEncoder.queries), 4)

    def test_different_model_path_misses_session_cache(self):
        runtime = self.runtime()
        runtime.search("question", query_session="step")
        runtime.config["models"]["colbert"]["path"] = "other-model"
        result = runtime.search("question", query_session="step")
        self.assertEqual(len(BoundaryEncoder.queries), 2)
        self.assertEqual(result["statistics"]["encoded_query_count"], 1)

    def test_changed_local_checkpoint_identity_misses_session_cache(self):
        self.store("local", revision=None)
        config = self.config([{"name": "local", "path": "local", "model": "colbert"}])
        config["models"]["colbert"]["revision"] = None
        checkpoint = self.base / "models" / "config.json"
        checkpoint.write_text("{}")
        runtime = RetrievalRuntime(config, self.base)
        runtime.search("question", query_session="step")
        checkpoint.write_text('{"changed":true}')
        result = runtime.search("question", query_session="step")
        self.assertEqual(len(BoundaryEncoder.queries), 2)
        self.assertEqual(result["statistics"]["cached_query_count"], 0)

    def test_invalid_session_is_rejected_before_any_index_or_model_load(self):
        runtime = self.runtime()
        for session in ("", "  ", True, 1, "x" * 129):
            with self.subTest(session=session), self.assertRaises(ValueError):
                runtime.search("question", query_session=session)
        self.assertEqual(BoundaryEncoder.queries, [])
        self.assertFalse(runtime._indexes)

    def test_invalid_cache_config_is_rejected(self):
        for cache in ([], None, {"max_sessions": 0}, {"ttl_seconds": -1}):
            config = self.config([])
            config["query_cache"] = cache
            with self.subTest(cache=cache), self.assertRaises(ValueError):
                RetrievalRuntime(config, self.base)

    def test_successful_refresh_clears_query_sessions(self):
        runtime = self.runtime()
        manifest = self.base / "input.jsonl"
        manifest.write_text(json.dumps({"id": "new", "text": "positive"}) + "\n")
        runtime.entries[0]["input_manifest"] = "input.jsonl"
        runtime.search("question", query_session="step")
        runtime.refresh({"name": "full"})
        result = runtime.search("question", query_session="step")
        self.assertEqual(len(BoundaryEncoder.queries), 2)
        self.assertEqual(result["statistics"]["cached_query_count"], 0)

    def test_failed_refresh_preserves_query_sessions_for_unchanged_encoder(self):
        runtime = self.runtime()
        manifest = self.base / "input.jsonl"
        manifest.write_text(json.dumps({"id": "new", "text": "   "}) + "\n")
        runtime.entries[0]["input_manifest"] = "input.jsonl"
        runtime.search("question", query_session="step")
        with self.assertRaises(ValueError):
            runtime.refresh({"name": "full"})
        result = runtime.search("question", query_session="step")
        self.assertEqual(len(BoundaryEncoder.queries), 1)
        self.assertEqual(result["statistics"]["cached_query_count"], 1)

    def test_clear_query_cache_forces_fresh_encoding(self):
        runtime = self.runtime()
        runtime.search("question", query_session="step")
        runtime.clear_query_cache()
        runtime.search("question", query_session="step")
        self.assertEqual(len(BoundaryEncoder.queries), 2)


if __name__ == "__main__":
    unittest.main()
