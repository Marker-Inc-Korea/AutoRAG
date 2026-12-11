import json
import math
import time
from copy import deepcopy
from pathlib import Path

from .encoders import ModelEncoder
from .fusion import reciprocal_rank_fusion
from .ingest import collect_source_records, encoder_identity, refresh_records
from .query_cache import QueryEmbeddingCache
from .retrieval import MaxSimIndex, result_identity
from .store import EmbeddingStore, read_jsonl


class RetrievalRuntime:
    def __init__(self, config: dict, base_path: Path | None = None):
        if not isinstance(config, dict):
            raise ValueError("Runtime configuration must be an object")
        self.config = deepcopy(config)
        self.base_path = Path(base_path or ".").expanduser().resolve()
        self.source_root = self._path(config.get("source_root", "."))
        self.unit = config.get("unit", "page")
        result_identity({"id": "validation", "metadata": {}}, self.unit)
        self.candidate_budget = self._positive(
            config.get("candidate_budget", 100), "candidate_budget"
        )
        fusion = config.get("fusion", {})
        if not isinstance(fusion, dict):
            raise ValueError("fusion must be an object")
        self.rank_constant = fusion.get("rank_constant", 60)
        if (
            isinstance(self.rank_constant, bool)
            or not isinstance(self.rank_constant, (int, float))
            or not math.isfinite(self.rank_constant)
            or self.rank_constant <= 0
        ):
            raise ValueError("fusion.rank_constant must be positive and finite")
        self.entries = self.config.get("indexes", [])
        if not isinstance(self.entries, list) or any(
            not isinstance(entry, dict) for entry in self.entries
        ):
            raise ValueError("indexes must be an array of objects")
        names = [entry.get("name") for entry in self.entries]
        if any(not isinstance(name, str) or not name for name in names) or len(
            names
        ) != len(set(names)):
            raise ValueError("Index names must be unique nonempty strings")
        for entry in self.entries:
            self._path(entry.get("path"))
            if entry.get("model") not in {"colbert", "colpali", "colqwen2"}:
                raise ValueError(f"Unsupported index model: {entry.get('model')}")
            if "enabled" in entry and not isinstance(entry["enabled"], bool):
                raise ValueError("Index enabled must be a boolean")
        self._indexes = {}
        self._encoders = {}
        self._encoder_identities = {}
        self._ready_indexes = set()
        cache = self.config.get("query_cache", {})
        if not isinstance(cache, dict):
            raise ValueError("query_cache must be an object")
        self._query_cache = QueryEmbeddingCache(
            max_sessions=cache.get("max_sessions", 32),
            ttl_seconds=cache.get("ttl_seconds", 300),
            max_entries_per_session=cache.get("max_entries_per_session", 16),
        )

    def _positive(self, value, name):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
        return value

    def _path(self, value):
        if not isinstance(value, (str, Path)) or not str(value):
            raise ValueError("A nonempty local path is required")
        path = Path(value).expanduser()
        return (path if path.is_absolute() else self.base_path / path).resolve()

    def _spec(self, entry):
        model = entry["model"]
        models = self.config.get("models", {})
        if not isinstance(models, dict):
            raise ValueError("models must be an object")
        settings = models.get(model, {})
        if not isinstance(settings, dict):
            raise ValueError(f"Model configuration must be an object: {model}")
        path = self._path(entry.get("model_path", settings.get("path")))
        revision = entry.get("revision", settings.get("revision"))
        if revision is not None and not isinstance(revision, str):
            raise ValueError("Model revision must be a string or null")
        device = entry.get(
            "device", settings.get("device", self.config.get("device", "cpu"))
        )
        if not isinstance(device, str) or not device:
            raise ValueError("Model device must be a nonempty string")
        layers = entry.get("attention_layers", settings.get("attention_layers"))
        return {
            "model": model,
            "model_path": path,
            "revision": revision,
            "device": device,
            "attention_layers": layers,
        }

    def _encoder(self, spec):
        layers = (
            None
            if spec["attention_layers"] is None
            else tuple(spec["attention_layers"])
        )
        key = (
            spec["model"],
            str(spec["model_path"]),
            spec["revision"],
            spec["device"],
            layers,
        )
        cached = self._encoders.get(key)
        if cached is not None:
            identity = encoder_identity(cached)
            if identity == self._encoder_identities[key]:
                return cached, key, False
        encoder = ModelEncoder(**spec)
        self._encoders[key] = encoder
        self._encoder_identities[key] = encoder_identity(encoder)
        return encoder, key, True

    def _index(self, entry):
        name = entry["name"]
        if name in self._indexes:
            return self._indexes[name], False
        store = EmbeddingStore(self._path(entry["path"]))
        if store.metadata.get("kind") != "documents":
            raise ValueError(
                f"Index {name} must contain documents, received kind={store.metadata.get('kind')}"
            )
        if store.metadata.get("model") != entry["model"]:
            raise ValueError(
                f"Configured model {entry['model']} differs from index model {store.metadata.get('model')}"
            )
        index = MaxSimIndex(
            store, device=self._spec(entry)["device"], source_root=self.source_root
        )
        self._indexes[name] = index
        return index, True

    def _canonical(self, hit):
        result = {**hit, "metadata": dict(hit.get("metadata", {}))}
        metadata = result["metadata"]
        for field in ("pdf_path", "source_path", "image_path"):
            value = metadata.get(field)
            if isinstance(value, str) and value and "://" not in value:
                path = Path(value).expanduser()
                metadata[field] = str(
                    (path if path.is_absolute() else self.source_root / path).resolve()
                )
        result["source"] = (
            metadata.get("pdf_path")
            or metadata.get("source_path")
            or result.get("source", "")
        )
        return result

    def search(
        self,
        query: str,
        top_k=10,
        unit=None,
        scope=None,
        index_names=None,
        query_session=None,
    ) -> dict:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a nonempty string")
        if query_session is not None:
            self._query_cache.validate_session(query_session)
        top_k = self._positive(top_k, "top_k")
        unit = self.unit if unit is None else unit
        result_identity({"id": "validation", "metadata": {}}, unit)
        if scope is not None and not isinstance(scope, (str, Path)):
            raise ValueError("Scope must be a path or null")
        if scope is not None:
            scope_path = Path(scope).expanduser()
            scope = str(
                (
                    scope_path
                    if scope_path.is_absolute()
                    else self.source_root / scope_path
                ).resolve()
            )
        selected = None
        if index_names is not None:
            if (
                not isinstance(index_names, (list, tuple))
                or not index_names
                or any(not isinstance(name, str) or not name for name in index_names)
            ):
                raise ValueError(
                    "index_names must be a nonempty sequence of index names"
                )
            if len(index_names) != len(set(index_names)):
                raise ValueError("index_names must not contain duplicates")
            selected = set(index_names)
            available = {
                entry["name"] for entry in self.entries if entry.get("enabled", True)
            }
            if not selected <= available:
                raise ValueError(
                    f"Unknown or disabled retrieval indexes: {sorted(selected - available)}"
                )
        enabled = [
            entry
            for entry in self.entries
            if entry.get("enabled", True)
            and (selected is None or entry["name"] in selected)
        ]
        if not enabled:
            raise RuntimeError("No enabled retrieval indexes are configured")
        started = time.perf_counter()
        warm = all(
            entry["name"] in self._indexes and entry["name"] in self._ready_indexes
            for entry in enabled
        )
        rankings, diagnostics, queries, query_errors, method_stats = {}, [], {}, {}, {}
        query_ms, search_ms, load_ms = 0.0, 0.0, 0.0
        encoded_query_count, cached_query_count = 0, 0
        for entry in enabled:
            name, stage = entry["name"], "index_load"
            try:
                tick = time.perf_counter()
                index, loaded = self._index(entry)
                load_ms += (time.perf_counter() - tick) * 1000
                if loaded:
                    warm = False
                spec = self._spec(entry)
                actual_revision = index.store.metadata.get("revision")
                if actual_revision != spec["revision"]:
                    raise ValueError(
                        f"Query revision {spec['revision']} differs from index revision {actual_revision}"
                    )
                stage = "encoder_identity"
                encoder, key, created = self._encoder(spec)
                if created:
                    warm = False
                stored_identity = index.store.metadata.get("encoder_identity")
                if (
                    stored_identity is not None
                    and stored_identity != self._encoder_identities[key]
                ):
                    raise ValueError(
                        f"Query encoder identity differs from native index identity: {stored_identity}"
                    )
                query_key = (
                    key[0],
                    key[1],
                    key[2],
                    key[3],
                    json.dumps(self._encoder_identities[key], sort_keys=True),
                )
                session_key = (*key, query_key[-1])
                stage = "query_encoding"
                if query_key in query_errors:
                    raise query_errors[query_key]
                if query_key not in queries and query_session is not None:
                    cached = self._query_cache.get(query_session, query, session_key)
                    if cached is not None:
                        queries[query_key] = cached
                        cached_query_count += 1
                if query_key not in queries:
                    tick = time.perf_counter()
                    try:
                        encoded = encoder.encode_queries([query])
                        if len(encoded) != 1:
                            raise ValueError(
                                "Query encoder must return exactly one query representation"
                            )
                        queries[query_key] = encoded[0]
                        encoded_query_count += 1
                        if query_session is not None:
                            self._query_cache.put(
                                query_session, query, session_key, encoded[0]
                            )
                    except Exception as error:
                        query_errors[query_key] = error
                        raise
                    finally:
                        query_ms += (time.perf_counter() - tick) * 1000
                stage = "search"
                tick = time.perf_counter()
                hits = index.search(
                    queries[query_key],
                    top_k=max(top_k, self.candidate_budget),
                    unit=unit,
                    scope=scope,
                    model=spec["model"],
                    revision=spec["revision"],
                )
                search_ms += (time.perf_counter() - tick) * 1000
                rankings[name] = [self._canonical(hit) for hit in hits]
                method_stats[name] = dict(index.last_statistics)
                self._ready_indexes.add(name)
            except Exception as error:
                diagnostics.append(
                    {
                        "index": name,
                        "stage": stage,
                        "type": type(error).__name__,
                        "message": str(error),
                    }
                )
        if not rankings:
            details = "; ".join(
                f"{failure['index']}: {failure['type']}: {failure['message']}"
                for failure in diagnostics
            )
            raise RuntimeError(f"All retrieval indexes failed: {details}")
        results = reciprocal_rank_fusion(
            rankings, top_k=top_k, unit=unit, rank_constant=self.rank_constant
        )
        return {
            "results": results,
            "by_method": rankings,
            "diagnostics": diagnostics,
            "statistics": {
                "total_ms": (time.perf_counter() - started) * 1000,
                "query_encoding_ms": query_ms,
                "search_ms": search_ms,
                "index_load_ms": load_ms,
                "index_count": len(rankings),
                "configured_index_count": len(enabled),
                "encoded_query_count": encoded_query_count,
                "cached_query_count": cached_query_count,
                "cache_warm_start": warm,
                "load_included": not warm,
                "query_cache_scope": "session"
                if query_session is not None
                else "request",
                "scoring": "reciprocal_rank_fusion",
                "unit": unit,
                "methods": method_stats,
            },
        }

    def clear_query_cache(self) -> None:
        self._query_cache.clear()

    def status(self) -> dict:
        indexes = []
        for entry in self.entries:
            item = {
                "name": entry["name"],
                "path": str(self._path(entry["path"])),
                "model": entry["model"],
                "enabled": entry.get("enabled", True),
                "loaded": entry["name"] in self._indexes,
            }
            try:
                spec = self._spec(entry)
                item.update(
                    model_path=str(spec["model_path"]),
                    revision=spec["revision"],
                    device=spec["device"],
                )
            except Exception as error:
                item["configuration_error"] = str(error)
            indexes.append(item)
        return {
            "status": "configured",
            "source_root": str(self.source_root),
            "unit": self.unit,
            "indexes": indexes,
            "loaded_index_count": len(self._indexes),
            "encoder_cache_count": len(self._encoders),
        }

    def refresh(self, request: dict) -> dict:
        if not isinstance(request, dict):
            raise ValueError("Refresh request must be an object")
        name = request.get("name", request.get("index"))
        entry = next((entry for entry in self.entries if entry["name"] == name), None)
        if entry is None:
            raise ValueError(f"Unknown configured refresh index: {name}")
        old_path = self._path(entry["path"])
        output = self._path(request.get("output", entry.get("output", entry["path"])))
        has_input = bool(entry.get("input_manifest")) or entry.get("paths") is not None
        different_output = "output" in request and output != old_path
        if output != old_path and output.is_relative_to(old_path):
            raise ValueError("Refresh output must be outside the read-only input index")
        if not has_input and not different_output:
            raise ValueError(
                "Read-only index requires an explicit different output path for refresh"
            )
        if output.exists() and (
            not output.is_dir()
            or (any(output.iterdir()) and not (output / ".multivector-store").is_file())
        ):
            raise FileExistsError(
                f"Refuse to refresh a non-native/prepared store: {output}"
            )
        if "input_manifest" in request or "paths" in request:
            manifest, paths = request.get("input_manifest"), request.get("paths")
        else:
            manifest, paths = entry.get("input_manifest"), entry.get("paths")
        if bool(manifest) == (paths is not None):
            raise ValueError("Refresh requires exactly one of input_manifest or paths")
        coverage = []
        if manifest:
            manifest = self._path(manifest)
            records = read_jsonl(manifest)
        else:
            if not isinstance(paths, list) or not paths:
                raise ValueError("Refresh paths must be a nonempty array")
            paths = [self._path(path) for path in paths]
            records, coverage = collect_source_records(
                paths,
                entry["model"],
                output.parent / f"{output.name}.assets",
                render_width=request.get(
                    "render_width", entry.get("render_width", 1024)
                ),
                chunk_chars=request.get("chunk_chars", entry.get("chunk_chars", 1600)),
            )
        spec = self._spec(entry)
        encoder, _, _ = self._encoder(spec)
        compression = request.get("compression", entry.get("compression"))
        if compression is not None and not isinstance(compression, dict):
            raise ValueError("Compression settings must be an object")
        force = request.get("force", False)
        save_attention = request.get(
            "save_attention", entry.get("save_attention", False)
        )
        if not isinstance(force, bool) or not isinstance(save_attention, bool):
            raise ValueError("force and save_attention must be booleans")
        result = refresh_records(
            records,
            output,
            encoder,
            source_root=self.source_root,
            compression=compression,
            batch_size=request.get("batch_size", entry.get("batch_size", 4)),
            force=force,
            coverage=coverage,
            save_attention=save_attention,
        )
        entry["path"] = str(output)
        if "output" in entry:
            entry["output"] = str(output)
        if manifest:
            entry["input_manifest"] = str(manifest)
            entry.pop("paths", None)
        else:
            entry["paths"] = [str(path) for path in paths]
            entry.pop("input_manifest", None)
        self._indexes.clear()
        self._ready_indexes.clear()
        self.clear_query_cache()
        return {
            **result,
            "index": name,
            "active_path": str(output),
            "previous_path": str(old_path),
        }
