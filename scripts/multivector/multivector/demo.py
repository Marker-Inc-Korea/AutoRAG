import base64
import hashlib
import io
import json
import mimetypes
import re
import threading
import uuid
from collections import OrderedDict
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from .compression import compress_document
from .ingest import collect_source_records, refresh_records
from .runtime import RetrievalRuntime
from .store import EmbeddingStore, write_store


class HttpError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _positive(value, name, maximum=None):
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 1
        or (maximum is not None and value > maximum)
    ):
        raise ValueError(
            f"{name} must be a positive integer"
            + (f" at most {maximum}" if maximum else "")
        )
    return value


def _snapshot(path):
    pointer = path / "CURRENT"
    if pointer.exists():
        version = pointer.read_text(encoding="utf-8").strip()
        if (
            not re.fullmatch("[0-9a-f]{32}", version)
            or not (path / ".multivector-store").is_file()
        ):
            raise ValueError(f"Invalid native index pointer: {path}")
        return path / "versions" / version
    return path


def _page_text(path, page_number):
    import pypdfium2 as pdfium

    document = pdfium.PdfDocument(path)
    try:
        if (
            not isinstance(page_number, int)
            or isinstance(page_number, bool)
            or not 1 <= page_number <= len(document)
        ):
            raise ValueError("Evidence page is outside the source PDF")
        page = document[page_number - 1]
        try:
            text_page = page.get_textpage()
            try:
                return text_page.get_text_range()[:6000]
            finally:
                text_page.close()
        finally:
            page.close()
    finally:
        document.close()


def _image_data_url(path):
    from PIL import Image

    with Image.open(path) as original:
        image = original.convert("RGB")
    try:
        image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=75)
        return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode(
            "ascii"
        )
    finally:
        image.close()


class DemoApplication:
    def __init__(self, config, base_path=None, runtime=None, web_root=None):
        self.config = deepcopy(config)
        self.runtime = runtime or RetrievalRuntime(config, base_path=base_path)
        self.base_path = self.runtime.base_path
        self.settings = config.get("demo", {})
        if not isinstance(self.settings, dict):
            raise ValueError("demo configuration must be an object")
        self.web_root = Path(web_root or Path(__file__).parent / "web").resolve()
        self.data_dir = self._path(self.settings.get("data_dir", "demo-data"))
        self.lock = threading.RLock()
        self._asset_lock = threading.Lock()
        self._assets = {}
        self._gpu_prepared = set()
        self._summary_cache = {}
        self._uploads = {}
        self._searches = OrderedDict()
        self._answer_service = None
        self._startup_diagnostics = []
        self.max_upload_bytes = _positive(
            self.settings.get("max_upload_bytes", 20 * 1024 * 1024), "max_upload_bytes"
        )
        self.allowed_hosts = self._proxy_allowlist("allowed_hosts", origin=False)
        self.allowed_origins = self._proxy_allowlist("allowed_origins", origin=True)
        defaults = [
            {
                "id": "vidore",
                "label": "Documents",
                "index_names": [
                    entry["name"]
                    for entry in self.runtime.entries
                    if entry.get("enabled", True)
                ],
            }
        ]
        groups = self.settings.get("datasets", defaults)
        if not isinstance(groups, list) or not groups:
            raise ValueError("demo.datasets must be a nonempty array")
        self.datasets = {}
        available = {entry["name"] for entry in self.runtime.entries}
        for group in groups:
            if (
                not isinstance(group, dict)
                or not isinstance(group.get("id"), str)
                or not re.fullmatch("[a-zA-Z0-9_-]+", group["id"])
            ):
                raise ValueError(
                    "Dataset IDs must be nonempty letters, digits, underscores or hyphens"
                )
            names = group.get("index_names")
            if (
                not isinstance(names, list)
                or not names
                or any(not isinstance(name, str) for name in names)
                or len(names) != len(set(names))
                or not set(names) <= available
            ):
                raise ValueError(f"Invalid index_names for dataset {group['id']}")
            if group["id"] in self.datasets:
                raise ValueError("Dataset IDs must be unique")
            self.datasets[group["id"]] = {
                "id": group["id"],
                "label": str(group.get("label", group["id"])),
                "index_names": list(names),
            }
        for entry in self.runtime.entries:
            if self.data_dir.is_relative_to(self._path(entry["path"])):
                raise ValueError(
                    "Demo data directory must be outside the read-only input indexes"
                )
        self._restore_uploaded()

    def _proxy_allowlist(self, key, origin):
        values = self.settings.get(key, [])
        if not isinstance(values, list):
            raise ValueError(f"demo.{key} must be an array")
        result = set()
        for value in values:
            if (
                not isinstance(value, str)
                or not value
                or "*" in value
                or any(character.isspace() for character in value)
            ):
                raise ValueError(
                    f"demo.{key} requires explicit values without wildcards"
                )
            parsed = urlsplit(value if origin else "//" + value)
            if (
                not parsed.hostname
                or parsed.username
                or parsed.password
                or parsed.query
                or parsed.fragment
                or parsed.path
            ):
                raise ValueError(f"Invalid demo.{key} value")
            if origin and parsed.scheme not in {"http", "https"}:
                raise ValueError("Allowed origins must use http or https")
            if not origin and ("://" in value or parsed.scheme):
                raise ValueError(
                    "Allowed hosts must be hostname[:port], without a scheme"
                )
            result.add(value.lower())
        return result

    def _path(self, value):
        if not isinstance(value, (str, Path)) or not str(value):
            raise ValueError("A nonempty local path is required")
        path = Path(value).expanduser()
        return (path if path.is_absolute() else self.base_path / path).resolve()

    def _entries(self):
        return {entry["name"]: entry for entry in self.runtime.entries}

    def _summary(self, entry):
        path = self._path(entry["path"])
        snapshot = _snapshot(path)
        metadata_path = snapshot / "metadata.json"
        signature = (str(snapshot), metadata_path.stat().st_mtime_ns)
        if signature not in self._summary_cache:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            compression = metadata.get("compression") or {}
            method = compression.get("method", "full")
            k = compression.get("max_vectors") if method != "full" else None
            labels = {
                "full": "Full",
                "cosine": "Cosine",
                "clustering": "Cluster",
                "attention": "Attention",
            }
            label = labels.get(method, method)
            if k is not None:
                label = f"{label} K{k}"
            self._summary_cache[signature] = {
                "method": method,
                "k": k,
                "label": label,
                "index_bytes": sum(
                    item.stat().st_size
                    for item in snapshot.rglob("*")
                    if item.is_file()
                ),
                "vectors": int(metadata.get("total_valid_vectors", 0)),
                "items": int(metadata.get("item_count", 0)),
            }
        return {
            "name": entry["name"],
            **self._summary_cache[signature],
            **({"label": str(entry["label"])} if entry.get("label") else {}),
        }

    def _examples(self):
        filename = self.settings.get("examples_path")
        if not filename:
            return []
        path = self._path(filename)
        if not path.is_file():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, (list, dict)):
                raise ValueError("Demo examples must be an array or object")
            rows = (
                data
                if isinstance(data, list)
                else data.get("examples", data.get("cases", []))
            )
            if not isinstance(rows, list):
                raise ValueError("Demo examples must be an array")
        except (OSError, ValueError) as error:
            self._artifact_error(path, error)
            return []
        result = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            identity = row.get("id", row.get("query_id"))
            query = row.get("query", row.get("text"))
            if identity is None or not isinstance(query, str) or not query.strip():
                continue
            dataset = row.get("dataset", next(iter(self.datasets)))
            if dataset not in self.datasets:
                continue
            result.append(
                {
                    **row,
                    "id": str(identity),
                    "query": query,
                    "label": str(row.get("label", identity)),
                    "dataset": dataset,
                }
            )
        return result

    def _artifact_error(self, path, error):
        item = {
            "stage": "optional_artifact",
            "artifact": path.name,
            "type": type(error).__name__,
            "message": str(error),
        }
        with self.lock:
            if item not in self._startup_diagnostics:
                self._startup_diagnostics.append(item)
                self._startup_diagnostics[:] = self._startup_diagnostics[-20:]

    def _benchmarks(self):
        reports = []
        allowed = {
            "variant",
            "method",
            "k",
            "label",
            "recall_at_10",
            "ndcg_at_10",
            "mrr_at_10",
            "p95_latency_ms",
            "p95_range_ms",
            "index_bytes",
            "notes",
            "scope",
        }
        for filename in self.settings.get("benchmark_paths", []):
            path = self._path(filename)
            if not path.is_file():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("Benchmark artifact must be an object")
            except (OSError, ValueError) as error:
                self._artifact_error(path, error)
                reports.append(
                    {
                        "name": path.stem,
                        "rows": [],
                        "error": {"type": type(error).__name__, "message": str(error)},
                    }
                )
                continue
            if isinstance(data.get("reports"), list):
                for report in data["reports"]:
                    if isinstance(report, dict):
                        reports.append(
                            {
                                key: value
                                for key, value in report.items()
                                if key
                                in {
                                    "name",
                                    "label",
                                    "query_encoding_included",
                                    "repeats",
                                    "scope",
                                    "notes",
                                    "device",
                                    "query_count",
                                }
                            }
                            | {
                                "rows": [
                                    {
                                        key: value
                                        for key, value in row.items()
                                        if key in allowed
                                    }
                                    for row in report.get("rows", [])
                                    if isinstance(row, dict)
                                ]
                            }
                        )
                continue
            cases = data.get("runs", data.get("cases", []))
            if isinstance(cases, dict):
                cases = list(cases.values())
            rows = []
            for case in cases if isinstance(cases, list) else []:
                if not isinstance(case, dict):
                    continue
                aggregate = case.get(
                    "aggregate", case.get("metrics", {}).get("aggregate", {})
                )
                index = case.get("index", case.get("metrics", {}).get("index", {}))
                if not aggregate:
                    continue
                variant = case.get(
                    "variant", case.get("name", case.get("method", "unknown"))
                )
                rows.append(
                    {
                        "variant": variant,
                        "method": case.get(
                            "method", index.get("compression", {}).get("method")
                        ),
                        "k": case.get(
                            "k", index.get("compression", {}).get("max_vectors")
                        ),
                        **{
                            key: aggregate.get(key)
                            for key in (
                                "recall_at_10",
                                "ndcg_at_10",
                                "mrr_at_10",
                                "p95_latency_ms",
                            )
                        },
                        "index_bytes": index.get("bytes"),
                    }
                )
            measurement = data.get("measurement", {})
            reports.append(
                {
                    "name": path.stem,
                    "query_encoding_included": bool(
                        data.get(
                            "query_encoding_included",
                            measurement.get("query_encoding_included", False),
                        )
                    ),
                    "repeats": data.get("repeats", measurement.get("repeats", 1)),
                    "scope": data.get("measurement_kind", "saved benchmark"),
                    "rows": rows,
                }
            )
        return {"reports": reports}

    def overview(self):
        with self.lock:
            groups = deepcopy(list(self.datasets.values()))
            entries = self._entries()
        datasets = []
        for group in groups:
            variants = []
            for name in group["index_names"]:
                try:
                    variants.append({**self._summary(entries[name]), "available": True})
                except Exception as error:
                    variants.append(
                        {
                            "name": name,
                            "label": entries[name].get("label", name),
                            "available": False,
                            "error": {
                                "type": type(error).__name__,
                                "message": str(error),
                            },
                        }
                    )
            datasets.append(
                {"id": group["id"], "label": group["label"], "variants": variants}
            )
        examples = [
            {
                key: row[key]
                for key in ("id", "query", "label", "dataset", "note")
                if key in row
            }
            for row in self._examples()
        ]
        answer_status = self.answer_status()
        return {
            "datasets": datasets,
            "examples": examples,
            "benchmark": self._benchmarks(),
            "capabilities": {
                "upload": self._upload_model() is not None,
                "refresh": self._upload_model() is not None,
                "answer": bool(
                    answer_status.get("enabled")
                    and answer_status.get("configured")
                    and self._quota_available(answer_status)
                ),
            },
            "answer_status": answer_status,
            "diagnostics": list(self._startup_diagnostics),
        }

    def _prepare_gpu(self, names):
        entries = self._entries()
        devices = {self.runtime._spec(entries[name])["device"] for name in names}
        for device in devices:
            if not device.startswith("cuda") or device in self._gpu_prepared:
                continue
            fraction = self.settings.get("gpu_memory_fraction")
            if fraction is None:
                self._gpu_prepared.add(device)
                continue
            index = int(device.partition(":")[2] or "0")
            if (
                isinstance(fraction, bool)
                or not isinstance(fraction, (int, float))
                or not 0 < fraction <= 1
            ):
                raise ValueError("gpu_memory_fraction must be between zero and one")
            import torch

            torch.cuda.set_per_process_memory_fraction(fraction, index)
            self._gpu_prepared.add(device)

    def _register_asset(self, value):
        if not isinstance(value, (str, Path)) or not str(value):
            return None
        path = Path(value).expanduser()
        path = (
            path if path.is_absolute() else self.runtime.source_root / path
        ).resolve()
        if not path.is_file() or path.suffix.lower() not in {
            ".pdf",
            ".png",
            ".jpg",
            ".jpeg",
            ".webp",
            ".gif",
        }:
            return None
        if not any(
            path.is_relative_to(root)
            for root in (self.runtime.source_root, self.data_dir)
        ):
            return None
        identity = hashlib.sha256(str(path).encode()).hexdigest()
        with self._asset_lock:
            self._assets[identity] = path
        return f"/api/assets/{identity}"

    def asset(self, identity):
        if not re.fullmatch("[a-f0-9]{64}", identity):
            raise HttpError(404, "Unknown asset")
        with self._asset_lock:
            path = self._assets.get(identity)
        if path is None or not path.is_file() or path.resolve() != path:
            raise HttpError(404, "Unknown asset")
        if not any(
            path.is_relative_to(root)
            for root in (self.runtime.source_root, self.data_dir)
        ):
            raise HttpError(404, "Unknown asset")
        return path

    def search(self, body):
        if not isinstance(body, dict):
            raise ValueError("Search request must be an object")
        query = body.get("query")
        if not isinstance(query, str) or not query.strip() or len(query) > 16384:
            raise ValueError(
                "Query must be a nonempty string of at most 16384 characters"
            )
        dataset = body.get("dataset", next(iter(self.datasets)))
        top_k = _positive(body.get("top_k", 5), "top_k", 10)
        with self.lock:
            group = self.datasets.get(dataset)
            if group is None:
                raise ValueError(f"Unknown dataset: {dataset}")
            names = list(group["index_names"])
            self._prepare_gpu(names)
            response = self.runtime.search(
                query, top_k=top_k, unit="page", index_names=names
            )
            entries = self._entries()
            example = next(
                (
                    row
                    for row in self._examples()
                    if row["id"] == str(body.get("example_id"))
                    and row["dataset"] == dataset
                    and row["query"] == query
                ),
                None,
            )
            judged = (
                set(map(str, example.get("relevant_page_ids", [])))
                if example is not None
                else None
            )
            methods = []
            for name in names:
                if name not in response["by_method"]:
                    continue
                hits = []
                for hit in response["by_method"][name][:top_k]:
                    metadata = hit.get("metadata", {})
                    page = metadata.get("pageStart")
                    end = metadata.get("pageEnd", page)
                    pdf = metadata.get("pdf_path") or (
                        hit["source"]
                        if str(hit["source"]).lower().endswith(".pdf")
                        else None
                    )
                    pdf_url = self._register_asset(pdf)
                    if pdf_url is not None and page is not None:
                        pdf_url += f"#page={page}"
                    source_label = (
                        metadata.get("source_label") or Path(hit["source"]).name
                    )
                    item = {
                        "id": hit["id"],
                        "score": hit["score"],
                        "source_label": source_label,
                        "page_start": page,
                        "page_end": end,
                        "thumbnail_url": self._register_asset(
                            metadata.get("image_path")
                        ),
                        "pdf_url": pdf_url,
                        "content": hit["content"],
                        "metadata": metadata,
                    }
                    if judged is not None:
                        identity = metadata.get("page_id", hit["id"])
                        item["judged_relevant"] = str(identity) in judged
                    hits.append(item)
                methods.append(
                    {
                        **self._summary(entries[name]),
                        "search_ms": response["statistics"]["methods"][name][
                            "search_ms"
                        ],
                        "results": hits,
                    }
                )
            result = {
                "query": query,
                "dataset": dataset,
                "methods": methods,
                "statistics": response["statistics"],
                "diagnostics": response["diagnostics"],
                "search_id": uuid.uuid4().hex,
            }
            self._searches[result["search_id"]] = deepcopy(result)
            while len(self._searches) > 10:
                self._searches.popitem(last=False)
            return result

    def _quota_available(self, status):
        budget = status.get("budget") or {}
        return all(
            budget.get(key) is None or budget[key] > 0
            for key in ("remaining_requests", "remaining_tokens")
        )

    def _answer_component(self):
        if self._answer_service is not None:
            return self._answer_service
        settings = self.config.get("answer")
        if not isinstance(settings, dict) or settings.get("enabled") is not True:
            return None
        with self.lock:
            if self._answer_service is None:
                from .answer import AnswerService

                self._answer_service = AnswerService(
                    settings, state_path=self.data_dir / "qwen-usage.json"
                )
            return self._answer_service

    def answer_status(self):
        try:
            service = self._answer_component()
            return (
                service.status()
                if service is not None
                else {"enabled": False, "configured": False}
            )
        except Exception as error:
            settings = self.config.get("answer")
            return {
                "enabled": bool(settings.get("enabled"))
                if isinstance(settings, dict)
                else False,
                "configured": False,
                "error": {"type": type(error).__name__, "message": str(error)},
            }

    def _answer_evidence(self, hits):
        evidence = []
        seen = set()
        for hit in hits[:2]:
            page = hit.get("page_start")
            source = hit.get("pdf_url")
            if source:
                route = urlsplit(source).path
                if not route.startswith("/api/assets/"):
                    raise ValueError("Evidence PDF must be a registered local asset")
                path = self.asset(route.removeprefix("/api/assets/"))
                if path.suffix.lower() != ".pdf":
                    raise ValueError("Evidence asset must be a PDF")
                identity = (str(path), page)
                if identity in seen:
                    continue
                seen.add(identity)
                text = _page_text(path, page)
            else:
                text = str(hit.get("content") or "")[:6000]
                identity = (hit.get("source_label"), page)
                if identity in seen:
                    continue
                seen.add(identity)
            image = None
            settings = self.config.get("answer")
            if (
                isinstance(settings, dict)
                and settings.get("send_images") is True
                and hit.get("thumbnail_url")
            ):
                image_route = urlsplit(hit["thumbnail_url"]).path
                if not image_route.startswith("/api/assets/"):
                    raise ValueError("Evidence image must be a registered local asset")
                image_path = self.asset(image_route.removeprefix("/api/assets/"))
                if image_path.suffix.lower() == ".pdf":
                    raise ValueError("Evidence thumbnail must be an image")
                image = _image_data_url(image_path)
            if not text.strip() and image is None:
                continue
            item = {
                "id": f"e{len(evidence) + 1}",
                "text": text[:6000],
                "source_label": hit["source_label"],
                "page_start": page,
                "page_end": page,
                "pdf_url": source,
            }
            if image is not None:
                item["image_data_url"] = image
            evidence.append(item)
        if not evidence:
            raise ValueError(
                "Selected pages contain no extractable text or enabled image evidence for answer generation"
            )
        return evidence

    def answer(self, body):
        if not isinstance(body, dict):
            raise ValueError("Answer request must be an object")
        service = self._answer_component()
        if service is None:
            raise HttpError(503, "Answer generation is not configured")
        status = service.status()
        if not status.get("enabled") or not status.get("configured"):
            raise HttpError(503, "Answer generation is not configured")
        with self.lock:
            result = self._searches.get(body.get("search_id"))
            if result is None:
                raise HttpError(
                    404, "Search result is unknown or expired; run the query again"
                )
            method = next(
                (
                    item
                    for item in result["methods"]
                    if item["name"] == body.get("method")
                ),
                None,
            )
            if method is None:
                raise ValueError(
                    "Answer method must name a method in the cached search result"
                )
            evidence = self._answer_evidence(method["results"])
            self._ensure_data_dir()
            query = result["query"]
        response = service.answer(query, evidence)
        if isinstance(response, dict) and isinstance(response.get("citations"), list):
            response = {
                **response,
                "citations": [
                    {
                        key: value
                        for key, value in citation.items()
                        if key != "image_data_url"
                    }
                    if isinstance(citation, dict)
                    else citation
                    for citation in response["citations"]
                ],
            }
        return response

    def _upload_model(self):
        if self.settings.get("allow_upload", True) is False:
            return None
        models = self.config.get("models", {})
        requested = self.settings.get("upload_model")
        candidates = [requested] if requested is not None else ["colqwen2", "colpali"]
        return next(
            (
                name
                for name in candidates
                if name in {"colqwen2", "colpali"}
                and isinstance(models.get(name), dict)
            ),
            None,
        )

    def _ensure_data_dir(self):
        if self.data_dir.exists() and (
            not self.data_dir.is_dir()
            or (
                any(self.data_dir.iterdir())
                and not (self.data_dir / ".multivector-demo").is_file()
            )
        ):
            raise FileExistsError(
                f"Refuse to write a non-demo data directory: {self.data_dir}"
            )
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / ".multivector-demo").touch()

    def upload(self, data, filename=None):
        if self._upload_model() is None:
            raise HttpError(403, "PDF uploads are not enabled")
        if not isinstance(data, bytes) or not data.startswith(b"%PDF-"):
            raise ValueError("Upload must contain PDF bytes")
        if len(data) > self.max_upload_bytes:
            raise HttpError(413, f"PDF exceeds {self.max_upload_bytes} bytes")
        filename = str(filename or "uploaded.pdf").replace("\\", "/").split("/")[-1]
        if not filename.lower().endswith(".pdf") or any(
            ord(character) < 32 for character in filename
        ):
            raise ValueError(
                "Filename must be a PDF basename without control characters"
            )
        with self.lock:
            self._ensure_data_dir()
            folder = self.data_dir / "uploads"
            folder.mkdir(exist_ok=True)
            identity = uuid.uuid4().hex
            path = folder / f"{identity}.pdf"
            with path.open("xb") as stream:
                stream.write(data)
            self._uploads[identity] = {
                "upload_id": identity,
                "filename": filename,
                "path": str(path),
            }
            return {"upload_id": identity, "filename": filename, "bytes": len(data)}

    def _restore_uploaded(self):
        pointer = self.data_dir / "uploaded-dataset.json"
        if not pointer.is_file() or not (self.data_dir / ".multivector-demo").is_file():
            return
        try:
            state = json.loads(pointer.read_text(encoding="utf-8"))
            entries = state["entries"]
            if not isinstance(entries, list) or len(entries) != 3:
                raise ValueError("Invalid saved uploaded dataset")
            available = self._entries()
            for entry in entries:
                if (
                    entry.get("name") in available
                    or not entry.get("name", "").startswith("demo-uploaded-")
                    or entry.get("model") not in {"colqwen2", "colpali"}
                ):
                    raise ValueError("Invalid saved uploaded index")
                path = self._path(entry["path"])
                if (
                    not path.is_relative_to(self.data_dir)
                    or not (path / "CURRENT").is_file()
                ):
                    raise ValueError("Uploaded index must be an owned native index")
            upload = state["upload"]
            if not re.fullmatch("[a-f0-9]{32}", upload["upload_id"]) or not self._path(
                upload["path"]
            ).is_relative_to(self.data_dir):
                raise ValueError("Invalid saved upload path")
            self.runtime.entries.extend(entries)
            self.datasets["uploaded"] = {
                "id": "uploaded",
                "label": str(upload["filename"]),
                "index_names": [entry["name"] for entry in entries],
            }
            self._uploads[upload["upload_id"]] = upload
        except Exception as error:
            self._startup_diagnostics.append(
                {
                    "stage": "restore_upload",
                    "type": type(error).__name__,
                    "message": str(error),
                }
            )

    def refresh(self, body):
        if not isinstance(body, dict):
            raise ValueError("Refresh request must be an object")
        identity = body.get("upload_id")
        if not isinstance(identity, str) or not re.fullmatch("[a-f0-9]{32}", identity):
            raise HttpError(404, "Unknown upload")
        with self.lock:
            upload = self._uploads.get(identity)
            if upload is None:
                raise HttpError(404, "Unknown upload")
            model = self._upload_model()
            if model is None:
                raise HttpError(403, "PDF refresh is not enabled")
            entry = next(
                (
                    entry
                    for entry in self.runtime.entries
                    if entry["model"] == model
                    and not entry["name"].startswith("demo-uploaded-")
                ),
                None,
            )
            if entry is None:
                raise ValueError(
                    "A configured visual index is required for PDF refresh"
                )
            self._prepare_gpu([entry["name"]])
            spec = self.runtime._spec(entry)
            encoder, _, _ = self.runtime._encoder(spec)
            folder = self.data_dir / "indexes" / identity
            records, coverage = collect_source_records(
                [upload["path"]], model, folder / "rendered"
            )
            if not records:
                raise ValueError("Uploaded PDF contains no indexable pages")
            for record in records:
                record["source_label"] = upload["filename"]
            full_path = folder / "full"
            initial = refresh_records(
                records,
                full_path,
                encoder,
                source_root=self.runtime.source_root,
                compression={"enabled": False, "method": "full", "max_vectors": 128},
                batch_size=1,
                coverage=coverage,
            )
            full = EmbeddingStore(full_path)
            paths = {"full": full_path}
            for method in ("cosine", "clustering"):
                path = folder / method
                arrays = [
                    compress_document(full.vectors(index), method, 128)
                    for index in range(len(full))
                ]
                metadata = {
                    **full.metadata,
                    "parent_store": str(full_path),
                    "compression": {
                        "enabled": True,
                        "method": method,
                        "max_vectors": 128,
                        "prompt_policy": "include",
                        "document_side_only": True,
                        "scoring": "MaxSim",
                    },
                }
                write_store(
                    path,
                    full.records,
                    arrays,
                    metadata,
                    overwrite=(path / "CURRENT").is_file(),
                )
                paths[method] = path
            entries = [
                {
                    "name": f"demo-uploaded-{method}",
                    "path": str(path),
                    "model": model,
                    "model_path": str(spec["model_path"]),
                    "revision": spec["revision"],
                    "device": spec["device"],
                    "attention_layers": spec["attention_layers"],
                }
                for method, path in paths.items()
            ]
            state = {"upload": upload, "entries": entries}
            pointer = self.data_dir / "uploaded-dataset.json"
            temporary = self.data_dir / f".uploaded-dataset-{uuid.uuid4().hex}.json"
            temporary.write_text(
                json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            temporary.replace(pointer)
            self.runtime.entries[:] = [
                entry
                for entry in self.runtime.entries
                if not entry["name"].startswith("demo-uploaded-")
            ] + entries
            for generated in entries:
                self.runtime._indexes.pop(generated["name"], None)
                self.runtime._ready_indexes.discard(generated["name"])
            self.datasets["uploaded"] = {
                "id": "uploaded",
                "label": upload["filename"],
                "index_names": [entry["name"] for entry in entries],
            }
            return {
                "dataset": "uploaded",
                "filename": upload["filename"],
                "items": len(full),
                "coverage": coverage,
                "encoded": initial["encoded"],
                "reused": initial["reused"],
                "variants": [self._summary(entry) for entry in entries],
            }


class DemoRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        return

    def _reply(
        self,
        status,
        body,
        content_type="application/json; charset=utf-8",
        headers=None,
        head=False,
    ):
        data = (
            json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            if not isinstance(body, bytes)
            else body
        )
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'self'; frame-src 'self'; connect-src 'self'",
        )
        for key, value in (headers or {}).items():
            self.send_header(key, str(value))
        self.end_headers()
        if not head and data:
            self.wfile.write(data)

    def _check_origin(self):
        host = self.headers.get("Host", "")
        parsed = urlsplit("http://" + host)
        application = self.server.application
        if (
            self.server.server_address[0] not in {"0.0.0.0", "::"}
            and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
            and host.lower() not in application.allowed_hosts
        ):
            raise HttpError(403, "Unexpected request host")
        origin = self.headers.get("Origin")
        if (
            origin is not None
            and urlsplit(origin).netloc.lower() != host.lower()
            and origin.lower() not in application.allowed_origins
        ):
            raise HttpError(403, "Cross-origin request denied")

    def _body(self, maximum):
        if self.headers.get("Transfer-Encoding"):
            raise HttpError(400, "Transfer-Encoding is not supported")
        raw = self.headers.get("Content-Length")
        if raw is None:
            raise HttpError(411, "Content-Length is required")
        if not raw.isdigit():
            raise HttpError(400, "Invalid Content-Length")
        length = int(raw)
        if length > maximum:
            self.close_connection = True
            raise HttpError(413, f"Request exceeds {maximum} bytes")
        self.connection.settimeout(30)
        data = self.rfile.read(length)
        if len(data) != length:
            raise HttpError(400, "Incomplete request body")
        return data

    def _file(self, path, head=False):
        size = path.stat().st_size
        start, end = 0, size - 1
        ranged = self.headers.get("Range")
        if ranged is not None:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", ranged.strip())
            try:
                if match is None or not any(match.groups()) or size == 0:
                    raise ValueError()
                left, right = match.groups()
                if not left:
                    suffix = int(right)
                    if suffix < 1:
                        raise ValueError()
                    start = max(0, size - suffix)
                else:
                    start = int(left)
                    end = min(int(right), size - 1) if right else size - 1
                if start >= size or start > end:
                    raise ValueError()
            except ValueError:
                return self._reply(
                    416, b"", headers={"Content-Range": f"bytes */{size}"}, head=head
                )
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(206 if ranged is not None else 200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(max(0, end - start + 1)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "private, max-age=3600")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Disposition", f"inline; filename*=UTF-8''{quote(path.name)}"
        )
        if ranged is not None:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if head:
            return
        with path.open("rb") as stream:
            stream.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                block = stream.read(min(remaining, 1024 * 1024))
                if not block:
                    break
                self.wfile.write(block)
                remaining -= len(block)

    def _get(self, head=False):
        path = unquote(urlsplit(self.path).path)
        if path == "/api/overview":
            return self._reply(200, self.server.application.overview(), head=head)
        if path.startswith("/api/assets/"):
            return self._file(
                self.server.application.asset(path.removeprefix("/api/assets/")),
                head=head,
            )
        static = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/demo.js": ("demo.js", "text/javascript; charset=utf-8"),
            "/demo.css": ("demo.css", "text/css; charset=utf-8"),
        }
        if path in static:
            name, mime = static[path]
            file = self.server.application.web_root / name
            if not file.is_file():
                raise HttpError(404, f"Static asset is not installed: {name}")
            return self._reply(200, file.read_bytes(), mime, head=head)
        raise HttpError(404, "Unknown route")

    def _dispatch(self, head=False):
        try:
            self._check_origin()
            if self.command in {"GET", "HEAD"}:
                return self._get(head=head)
            path = unquote(urlsplit(self.path).path)
            content_type = (
                self.headers.get("Content-Type", "").split(";")[0].strip().lower()
            )
            if path == "/api/upload":
                if content_type != "application/pdf":
                    raise HttpError(415, "Content-Type must be application/pdf")
                return self._reply(
                    200,
                    self.server.application.upload(
                        self._body(self.server.application.max_upload_bytes),
                        self.headers.get("X-Filename"),
                    ),
                )
            if path not in {"/api/search", "/api/refresh", "/api/answer"}:
                raise HttpError(404, "Unknown route")
            if content_type != "application/json":
                raise HttpError(415, "Content-Type must be application/json")
            data = json.loads(self._body(64 * 1024))
            action = {
                "/api/search": self.server.application.search,
                "/api/refresh": self.server.application.refresh,
                "/api/answer": self.server.application.answer,
            }[path]
            return self._reply(200, action(data))
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as error:
            quota_error = (
                isinstance(error, ValueError)
                and "quota" in str(error).lower()
                and urlsplit(self.path).path == "/api/answer"
            )
            status = (
                error.status
                if isinstance(error, HttpError)
                else 429
                if quota_error
                else 400
                if isinstance(error, (ValueError, TypeError))
                else 500
            )
            return self._reply(
                status,
                {"error": {"type": type(error).__name__, "message": str(error)}},
                head=head,
            )

    def do_GET(self):
        self._dispatch()

    def do_HEAD(self):
        self._dispatch(head=True)

    def do_POST(self):
        self._dispatch()


class DemoHttpServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False


def create_server(application, host="127.0.0.1", port=8765):
    server = DemoHttpServer((host, port), DemoRequestHandler)
    server.application = application
    return server


def serve(config_path, host="127.0.0.1", port=8765):
    path = Path(config_path).expanduser().resolve()
    application = DemoApplication(
        json.loads(path.read_text(encoding="utf-8")), base_path=path.parent
    )
    server = create_server(application, host=host, port=port)
    print(
        json.dumps(
            {"url": f"http://{host}:{server.server_port}", "model_loading": "lazy"}
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
