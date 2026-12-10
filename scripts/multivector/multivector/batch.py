import math


def refresh_many(runtime, request):
    if not isinstance(request, dict):
        raise ValueError("Batch refresh request must be an object")
    names = request.get("names")
    if (
        not isinstance(names, list)
        or not names
        or any(not isinstance(name, str) or not name.strip() for name in names)
    ):
        raise ValueError("Batch refresh names must be a nonempty array of names")
    if len(names) != len(set(names)):
        raise ValueError("Batch refresh names must be unique")
    if "name" in request or "index" in request:
        raise ValueError("Batch refresh names cannot be combined with name or index")
    configured = {entry["name"] for entry in runtime.entries}
    unknown = [name for name in names if name not in configured]
    if unknown:
        raise ValueError(f"Unknown configured refresh indexes: {unknown}")
    if len(names) > 1 and "output" in request:
        raise ValueError("Batch refresh cannot share one output across indexes")
    options = {key: value for key, value in request.items() if key != "names"}
    result = {
        "ok": True,
        "indexes": [],
        "scanned": 0,
        "written": 0,
        "deleted": 0,
        "skipped": 0,
    }
    counts = {
        "scanned": "items",
        "written": "encoded",
        "deleted": "removed",
        "skipped": "reused",
    }
    for name in names:
        try:
            refreshed = runtime.refresh({**options, "name": name})
            if not isinstance(refreshed, dict):
                raise ValueError("Index refresh result must be an object")
            result["indexes"].append({**refreshed, "index": name, "ok": True})
            for target, native in counts.items():
                value = refreshed.get(target, refreshed.get(native, 0))
                if type(value) is int or (
                    type(value) is float and math.isfinite(value)
                ):
                    result[target] += value
        except Exception as error:
            result["ok"] = False
            result["indexes"].append(
                {
                    "index": name,
                    "ok": False,
                    "error": {
                        "type": type(error).__name__,
                        "message": str(error),
                    },
                }
            )
    return result
