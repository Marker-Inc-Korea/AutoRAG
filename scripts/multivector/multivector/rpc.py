import contextlib
import json
import math
import sys
from typing import Any, TextIO


def _request_id(value: Any) -> str | int | float | None:
    if value is None or isinstance(value, str):
        return value
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError("RPC id must be a finite number, string, or null")
    return value


def _index_names(value: Any, label: str) -> list[str]:
    if (
        not isinstance(value, list)
        or not 1 <= len(value) <= 64
        or any(
            not isinstance(name, str) or not name.strip() or len(name) > 256
            for name in value
        )
        or len(set(value)) != len(value)
    ):
        raise ValueError(
            f"{label} must contain 1 to 64 unique nonempty strings of at most 256 characters"
        )
    return list(value)


def _query_session(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise ValueError(
            "query_session must be a nonempty string of at most 128 characters"
        )
    return value


def _dispatch(runtime: Any, request: dict) -> tuple[Any, bool]:
    operation = request.get("op")
    if operation == "ping":
        return {"ok": True, "protocol": "multivector-jsonl", "version": 1}, False
    if operation == "shutdown":
        return {"ok": True, "shutdown": True}, True
    if operation == "status":
        status = getattr(runtime, "status", None)
        if callable(status):
            return status(), False
        return {"ok": True, "protocol": "multivector-jsonl", "version": 1}, False
    if operation in {"search", "search_progressive"}:
        query = request.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("search query must be a nonempty string")
        top_k = request.get("top_k", 10)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        options: dict[str, Any] = {"top_k": top_k}
        for key in ("unit", "scope"):
            value = request.get(key)
            if value is not None:
                if not isinstance(value, str):
                    raise ValueError(f"{key} must be a string")
                options[key] = value
        if "index_names" in request:
            options["index_names"] = _index_names(request["index_names"], "index_names")
        if "query_session" in request:
            options["query_session"] = _query_session(request["query_session"])
        if operation == "search_progressive":
            if "index_names" in options:
                raise ValueError(
                    "search_progressive uses configured stages; use search for explicit index_names"
                )
            from .progressive import search_progressive

            return search_progressive(runtime, query, **options), False
        return runtime.search(query, **options), False
    if operation == "refresh":
        payload = request.get(
            "request",
            {key: value for key, value in request.items() if key not in ("id", "op")},
        )
        if not isinstance(payload, dict):
            raise ValueError("refresh request must be an object")
        if "names" in payload:
            if "name" in payload or "index" in payload:
                raise ValueError("refresh names and name/index are mutually exclusive")
            _index_names(payload["names"], "names")
            from .batch import refresh_many

            return refresh_many(runtime, payload), False
        refresh = getattr(runtime, "refresh", None)
        if not callable(refresh):
            raise ValueError("this runtime does not support refresh")
        return refresh(payload), False
    raise ValueError(f"unknown RPC operation: {operation}")


def serve(
    runtime: Any,
    input_stream: TextIO | None = None,
    output_stream: TextIO | None = None,
) -> None:
    source = sys.stdin if input_stream is None else input_stream
    destination = sys.stdout if output_stream is None else output_stream
    for line in source:
        if not line.strip():
            continue
        identifier = None
        shutdown = False
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("RPC request must be an object")
            identifier = _request_id(request.get("id"))
            with contextlib.redirect_stdout(sys.stderr):
                result, shutdown = _dispatch(runtime, request)
            encoded = json.dumps(
                {"id": identifier, "result": result},
                ensure_ascii=False,
                allow_nan=False,
            )
        except Exception as error:
            encoded = json.dumps(
                {
                    "id": identifier,
                    "error": {"type": type(error).__name__, "message": str(error)},
                },
                ensure_ascii=False,
                allow_nan=False,
            )
        destination.write(encoded + "\n")
        destination.flush()
        if shutdown:
            break
