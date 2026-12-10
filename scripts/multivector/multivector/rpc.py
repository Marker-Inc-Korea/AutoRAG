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
    if operation == "search":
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
        return runtime.search(query, **options), False
    if operation == "refresh":
        refresh = getattr(runtime, "refresh", None)
        if not callable(refresh):
            raise ValueError("this runtime does not support refresh")
        payload = request.get(
            "request",
            {key: value for key, value in request.items() if key not in ("id", "op")},
        )
        if not isinstance(payload, dict):
            raise ValueError("refresh request must be an object")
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
