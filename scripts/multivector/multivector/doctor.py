import json
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from .runtime import RetrievalRuntime


def check_environment(config_path, check_gpu=False, deep=False):
    path = Path(config_path).expanduser().resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    runtime = RetrievalRuntime(config, base_path=path.parent)
    checks = []
    packages = {}
    for name in (
        "numpy",
        "scipy",
        "torch",
        "transformers",
        "colpali-engine",
        "colbert-ai",
        "Pillow",
        "pypdfium2",
    ):
        try:
            packages[name] = metadata.version(name)
            checks.append({"name": f"package:{name}", "ok": True, "required": True})
        except metadata.PackageNotFoundError:
            packages[name] = None
            checks.append(
                {
                    "name": f"package:{name}",
                    "ok": False,
                    "required": True,
                    "message": f"{name} is not installed in this Python environment",
                }
            )
    indexes = []
    for entry in runtime.entries:
        if not entry.get("enabled", True):
            continue
        row = {"name": entry["name"], "path": str(runtime._path(entry["path"]))}
        try:
            spec = runtime._spec(entry)
            model_path = spec["model_path"]
            if not (model_path / "config.json").is_file():
                raise FileNotFoundError(f"Model config not found: {model_path}")
            weights = list(model_path.glob("*.safetensors")) + list(
                model_path.glob("pytorch_model*.bin")
            )
            if not any(item.stat().st_size > 0 for item in weights):
                raise FileNotFoundError(f"Local model weights not found: {model_path}")
            source = Path(row["path"])
            snapshot = source
            if (source / "CURRENT").exists():
                version = (source / "CURRENT").read_text().strip()
                if (
                    not re.fullmatch("[a-f0-9]{32}", version)
                    or not (source / ".multivector-store").is_file()
                ):
                    raise ValueError(f"Invalid index snapshot: {source}")
                snapshot = source / "versions" / version
            data = json.loads((snapshot / "metadata.json").read_text())
            if (
                int(data.get("dimension", 0)) != 128
                or data.get("model") != entry["model"]
                or data.get("revision") != spec["revision"]
                or data.get("kind") != "documents"
            ):
                raise ValueError(f"Index/model metadata mismatch: {source}")
            if not (snapshot / "manifest.jsonl").is_file():
                raise FileNotFoundError(snapshot / "manifest.jsonl")
            if deep:
                from .store import EmbeddingStore

                store = EmbeddingStore(source)
                row["validated_vectors"] = len(store.flat_vectors)
            row.update(
                ok=True,
                items=data.get("item_count"),
                vectors=data.get("total_valid_vectors"),
                model=entry["model"],
                revision=data.get("revision"),
                model_path=str(model_path),
            )
        except Exception as error:
            row.update(
                ok=False, error={"type": type(error).__name__, "message": str(error)}
            )
        indexes.append(row)
        checks.append(
            {"name": f"index:{entry['name']}", "ok": row["ok"], "required": True}
        )
    if not indexes:
        checks.append(
            {
                "name": "enabled_indexes",
                "ok": False,
                "required": True,
                "message": "No enabled retrieval indexes are configured",
            }
        )
    gpu = None
    if check_gpu:
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.total,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
            gpu = {"available": True, "devices": []}
            for line in result.stdout.splitlines():
                fields = [value.strip() for value in line.split(",")]
                gpu["devices"].append(
                    {
                        "index": int(fields[0]),
                        "name": fields[1],
                        "total_mib": int(fields[2]),
                        "used_mib": int(fields[3]),
                    }
                )
        except Exception as error:
            gpu = {"available": False, "error": str(error)}
    return {
        "ok": all(check["ok"] for check in checks if check["required"]),
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "model_loaded": False,
        "network_used": False,
        "validation_scope": "local packages, files and metadata; deep option validates numeric shards, never executes models",
        "packages": packages,
        "checks": checks,
        "indexes": indexes,
        "gpu": gpu,
    }
