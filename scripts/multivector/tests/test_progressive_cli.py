import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from multivector.cli import main


class ProgressiveCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.config = self.base / "backend.json"
        self.config.write_text('{"indexes": []}')

    def test_progressive_command_dispatches_once_with_query_session(self):
        with (
            patch("multivector.runtime.RetrievalRuntime") as runtime,
            patch(
                "multivector.progressive.search_progressive",
                return_value={"results": []},
            ) as progressive,
            redirect_stdout(io.StringIO()),
        ):
            code = main(
                [
                    "search",
                    "--config",
                    str(self.config),
                    "--query",
                    "question",
                    "--progressive",
                    "--query-session",
                    "session-1",
                ]
            )
        self.assertEqual(code, 0)
        runtime.return_value.search.assert_not_called()
        self.assertEqual(progressive.call_args.kwargs["query_session"], "session-1")
        self.assertEqual(progressive.call_count, 1)

    def test_index_subset_and_session_reach_normal_search(self):
        with (
            patch("multivector.runtime.RetrievalRuntime") as runtime,
            redirect_stdout(io.StringIO()),
        ):
            runtime.return_value.search.return_value = {"results": []}
            code = main(
                [
                    "search",
                    "--config",
                    str(self.config),
                    "--query",
                    "question",
                    "--index-name",
                    "visual32",
                    "--query-session",
                    "session-1",
                ]
            )
        self.assertEqual(code, 0)
        options = runtime.return_value.search.call_args.kwargs
        self.assertEqual(options["index_names"], ["visual32"])
        self.assertEqual(options["query_session"], "session-1")

    def test_comparison_writes_measured_report_with_early_stop_loss(self):
        adaptive = {
            "q1": {
                "results": [],
                "statistics": {"selected_k": 32, "total_ms": 20, "judge_ms": 15},
            }
        }
        fixed = {"q1": {"results": [{"id": "p1"}], "statistics": {"total_ms": 10}}}
        for name, value in (("adaptive", adaptive), ("fixed", fixed)):
            (self.base / f"{name}.json").write_text(json.dumps(value))
        qrels = self.base / "qrels.tsv"
        qrels.write_text("q1 p1 1\n")
        output = self.base / "metrics.json"
        with redirect_stdout(io.StringIO()):
            code = main(
                [
                    "compare-progressive",
                    "--adaptive",
                    str(self.base / "adaptive.json"),
                    "--fixed128",
                    str(self.base / "fixed.json"),
                    "--qrels",
                    str(qrels),
                    "--unit",
                    "item",
                    "--output",
                    str(output),
                ]
            )
        self.assertEqual(code, 0)
        report = json.loads(output.read_text())
        self.assertEqual(report["false_early_stop"]["count"], 1)
        self.assertEqual(report["harmful_early_stop"]["query_ids"], ["q1"])
