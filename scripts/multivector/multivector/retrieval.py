import time
from pathlib import Path

import numpy as np

from .store import EmbeddingStore


def result_identity(hit, unit="item"):
    metadata = hit.get("metadata", {})
    if unit in {"document", "doc"}:
        for value in (
            metadata.get("doc_id"),
            hit.get("doc_id"),
            hit.get("source"),
            hit["id"],
        ):
            if value is not None and str(value).strip():
                return str(value)
    if unit == "page":
        page = next(
            (
                metadata.get(field)
                for field in ("pageStart", "page_number_1based", "agent_page_number")
                if metadata.get(field) is not None
            ),
            None,
        )
        end = metadata.get("pageEnd") if metadata.get("pageEnd") is not None else page
        base = (
            hit.get("source")
            or metadata.get("source_path")
            or metadata.get("pdf_path")
            or metadata.get("doc_id")
        )
        if page is not None and base is not None:
            return (
                f"{base}#page={page}" if page == end else f"{base}#pages={page}-{end}"
            )
        if metadata.get("page_id") is not None:
            return str(metadata["page_id"])
        return str(hit["id"])
    if unit != "item":
        raise ValueError(f"Unknown retrieval unit: {unit}")
    return str(hit["id"])


def source_hit(record, score, model, root=None):
    metadata = dict(record)
    source = next(
        (
            record.get(field)
            for field in (
                "source_path",
                "pdf_path",
                "source",
                "image_path",
                "virtual_path",
                "doc_id",
                "id",
            )
            if record.get(field) is not None and str(record.get(field)).strip()
        ),
        str(record["id"]),
    )
    source = str(source)
    if (
        root is not None
        and not str(source).startswith("/")
        and (
            record.get("source_path")
            or record.get("pdf_path")
            or record.get("image_path")
        )
    ):
        source = str((Path(root) / source).resolve())
    page = next(
        (
            record.get(field)
            for field in ("page_number_1based", "agent_page_number", "pageStart")
            if record.get(field) is not None
        ),
        None,
    )
    if page is None and record.get("pdf_page_index") is not None:
        page = int(record["pdf_page_index"]) + 1
    if page is None and record.get("page_number_in_doc") is not None:
        page = int(record["page_number_in_doc"]) + 1
    if page is not None:
        if int(page) < 1:
            raise ValueError(f"Invalid 1-based page for {record['id']}: {page}")
        end = int(record.get("pageEnd") if record.get("pageEnd") is not None else page)
        if end < int(page):
            raise ValueError(f"Reversed page range for {record['id']}")
        metadata.update(pageStart=int(page), pageEnd=end)
    content = record.get("text") or record.get("content") or ""
    if not isinstance(content, str):
        raise ValueError(f"Text content must be a string or null: {record['id']}")
    if not content and isinstance(record.get("official_minsync_chunk"), dict):
        content = record["official_minsync_chunk"].get("text") or ""
    metadata.update(retrievalMethod=f"multivector-{model}", model=model)
    if model in {"colpali", "colqwen2"}:
        metadata.update(mirrorKind="image", hasVisualComplement=False)
    return {
        "id": str(record["id"]),
        "content": content,
        "source": str(source),
        "score": float(score),
        "metadata": metadata,
    }


class MaxSimIndex:
    def __init__(self, store, device="cpu", block_vectors=32768, source_root=None):
        self.store = (
            store if isinstance(store, EmbeddingStore) else EmbeddingStore(store)
        )
        if not isinstance(block_vectors, int) or block_vectors < 1:
            raise ValueError("block_vectors must be positive")
        self.device = device
        self.block_vectors = block_vectors
        self.source_root = source_root
        self.last_statistics = {}

    def search(
        self,
        query_vectors,
        top_k=10,
        unit="item",
        scope=None,
        model=None,
        revision=None,
    ):
        query = np.asarray(query_vectors, dtype=np.float32)
        if (
            query.ndim != 2
            or query.shape[1] != self.store.dimension
            or not len(query)
            or not np.isfinite(query).all()
        ):
            raise ValueError(
                f"Query must contain finite Nx{self.store.dimension} vectors"
            )
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be positive")
        actual_model = self.store.metadata.get("model")
        if model is not None and actual_model != model:
            raise ValueError(
                f"Query model {model} differs from index model {actual_model}"
            )
        actual_revision = self.store.metadata.get("revision")
        if revision is not None and actual_revision and revision != actual_revision:
            raise ValueError(
                f"Query revision {revision} differs from index revision {actual_revision}"
            )
        result_identity({"id": "validation", "metadata": {}}, unit)
        started = time.perf_counter()
        scores = np.full(len(self.store), -np.inf, dtype=np.float32)
        torch = None
        if self.device != "cpu":
            import torch

            device_query = torch.as_tensor(query, device=self.device)
        selected = []
        for i, record in enumerate(self.store.records):
            if scope is not None:
                hit = source_hit(record, 0, actual_model, self.source_root)
                source = hit["source"]
                prefix = str(scope).rstrip("/")
                if source != prefix and not source.startswith(prefix + "/"):
                    continue
            selected.append(i)
        vector_count = 0
        cursor = 0
        while cursor < len(selected):
            batch, budget = [], 0
            while cursor < len(selected):
                i = selected[cursor]
                length = int(self.store.lengths[i])
                if batch and budget + length > self.block_vectors:
                    break
                batch.append(i)
                budget += length
                cursor += 1
            lengths = self.store.lengths[batch]
            flat = np.concatenate([self.store.vectors(i) for i in batch]).astype(
                np.float32
            )
            offsets = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(lengths)])
            if torch is None:
                similarities = query @ flat.T
                maximum = np.maximum.reduceat(similarities, offsets[:-1], axis=1)
                block_scores = maximum.sum(axis=0)
            else:
                values = torch.as_tensor(flat, device=self.device)
                similarities = (device_query @ values.T).T.contiguous()
                maxima = torch.segment_reduce(
                    similarities,
                    reduce="max",
                    lengths=torch.as_tensor(lengths, device=self.device),
                    axis=0,
                )
                block_scores = maxima.sum(dim=1).detach().cpu().numpy()
            scores[batch] = block_scores
            vector_count += len(flat)
        ranked = sorted(
            selected,
            key=lambda i: (-float(scores[i]), str(self.store.records[i]["id"])),
        )
        hits, seen = [], set()
        for i in ranked:
            hit = source_hit(
                self.store.records[i], scores[i], actual_model, self.source_root
            )
            identity = result_identity(hit, unit)
            if identity in seen:
                continue
            seen.add(identity)
            hits.append(hit)
            if len(hits) == top_k:
                break
        self.last_statistics = {
            "search_ms": (time.perf_counter() - started) * 1000,
            "query_vectors": len(query),
            "document_vectors": vector_count,
            "dot_products": vector_count * len(query),
            "multiply_accumulate_operations": vector_count
            * len(query)
            * self.store.dimension,
            "device": self.device,
            "scanned_items": len(selected),
        }
        return hits
