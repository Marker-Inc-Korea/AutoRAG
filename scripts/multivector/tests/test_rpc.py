import contextlib
import io
import json
import unittest

from multivector.rpc import serve


class FakeRuntime:
    def __init__(self):
        self.calls = []

    def search(self, query, top_k=10, unit=None, scope=None):
        self.calls.append(("search", query, top_k, unit, scope))
        print("model progress output")
        if query == "fail":
            raise RuntimeError("/tmp/model: native failure")
        return {
            "results": [
                {
                    "id": "p2",
                    "source": "report.pdf",
                    "content": "",
                    "score": 1.5,
                    "metadata": {"pageStart": 2, "pageEnd": 2},
                }
            ],
            "by_method": {},
            "statistics": {"query": query},
        }

    def refresh(self, request):
        self.calls.append(("refresh", request))
        return {"indexed": 2}

    def status(self):
        self.calls.append(("status",))
        return {"models_loaded": 0}


class FlushingStream(io.StringIO):
    def __init__(self):
        super().__init__()
        self.flushes = 0

    def flush(self):
        self.flushes += 1
        super().flush()


class RpcTests(unittest.TestCase):
    def run_requests(self, text, runtime=None):
        runtime = FakeRuntime() if runtime is None else runtime
        output = FlushingStream()
        error_output = io.StringIO()
        with contextlib.redirect_stderr(error_output):
            serve(runtime, io.StringIO(text), output)
        responses = [json.loads(line) for line in output.getvalue().splitlines()]
        return runtime, responses, output.flushes, error_output.getvalue()

    def test_search_preserves_result_shape_parameters_and_separates_progress(self):
        runtime, responses, flushes, logs = self.run_requests(
            json.dumps(
                {
                    "id": 1,
                    "op": "search",
                    "query": "figure",
                    "top_k": 3,
                    "scope": "/docs",
                    "unit": "page",
                }
            )
            + "\n"
        )
        self.assertEqual(runtime.calls, [("search", "figure", 3, "page", "/docs")])
        self.assertEqual(responses[0]["id"], 1)
        self.assertEqual(
            responses[0]["result"]["results"][0]["metadata"],
            {"pageStart": 2, "pageEnd": 2},
        )
        self.assertEqual(flushes, 1)
        self.assertIn("model progress output", logs)

    def test_malformed_json_and_runtime_failure_do_not_stop_later_requests(self):
        _, responses, _, _ = self.run_requests(
            'broken json\n{"id":"a","op":"search","query":"fail"}\n{"id":"b","op":"ping"}\n'
        )
        self.assertIsNone(responses[0]["id"])
        self.assertEqual(responses[0]["error"]["type"], "JSONDecodeError")
        self.assertEqual(
            responses[1]["error"],
            {"type": "RuntimeError", "message": "/tmp/model: native failure"},
        )
        self.assertTrue(responses[2]["result"]["ok"])

    def test_ping_and_status_load_no_models_and_shutdown_stops_reading(self):
        runtime, responses, _, _ = self.run_requests(
            '\n{"id":1,"op":"ping"}\n{"id":2,"op":"status"}\n{"id":3,"op":"shutdown"}\n{"id":4,"op":"search","query":"ignored"}\n'
        )
        self.assertEqual(runtime.calls, [("status",)])
        self.assertEqual(len(responses), 3)
        self.assertEqual(responses[0]["result"]["protocol"], "multivector-jsonl")
        self.assertEqual(responses[1]["result"], {"models_loaded": 0})
        self.assertTrue(responses[2]["result"]["shutdown"])

    def test_refresh_requires_an_explicit_operation_and_accepts_nested_or_flat_request(
        self,
    ):
        runtime, responses, _, _ = self.run_requests(
            '{"id":1,"op":"refresh","request":{"manifest":"new.jsonl"}}\n{"id":2,"op":"refresh","manifest":"flat.jsonl"}\n'
        )
        self.assertEqual(
            runtime.calls,
            [
                ("refresh", {"manifest": "new.jsonl"}),
                ("refresh", {"manifest": "flat.jsonl"}),
            ],
        )
        self.assertEqual(
            [response["result"]["indexed"] for response in responses], [2, 2]
        )

    def test_request_validation_returns_errors_per_line(self):
        _, responses, _, _ = self.run_requests(
            '[]\n{"id":2,"op":"unknown"}\n{"id":3,"op":"search","query":"q","top_k":0}\n{"id":4,"op":"search","query":""}\n{"id":5,"op":"refresh","request":[]}\n'
        )
        self.assertEqual(len(responses), 5)
        self.assertTrue(all("error" in response for response in responses))
        self.assertEqual([response["id"] for response in responses], [None, 2, 3, 4, 5])

    def test_nonfinite_output_is_reported_as_error_not_invalid_json(self):
        class NonfiniteRuntime:
            def search(self, query, top_k=10):
                return {"score": float("nan")}

        _, responses, _, _ = self.run_requests(
            '{"id":1,"op":"search","query":"q"}\n', NonfiniteRuntime()
        )
        self.assertEqual(responses[0]["error"]["type"], "ValueError")


if __name__ == "__main__":
    unittest.main()
