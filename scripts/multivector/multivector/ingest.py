import hashlib
import json
from pathlib import Path

from .compression import compress_document
from .store import EmbeddingStore, write_store


def _file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_records(records, model, source_root=None):
    base = Path(source_root or ".").expanduser().resolve()
    prepared, ids = [], set()
    for original in records:
        row = dict(original)
        value = row.get("id", row.get("_id", row.get("passage_id")))
        if value is None:
            raise ValueError("Each source record requires an id")
        row["id"] = str(value)
        if row["id"] in ids:
            raise ValueError(f"Duplicate source record ID: {value}")
        ids.add(row["id"])
        if model == "colbert":
            text = row.get("text", row.get("content"))
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Missing nonempty text for ColBERT record: {value}")
            row["text"] = text
            row["input_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        else:
            if not row.get("image_path"):
                raise ValueError(f"Missing image_path for image record: {value}")
            image = Path(row["image_path"]).expanduser()
            image = image if image.is_absolute() else base / image
            if not image.is_file():
                raise FileNotFoundError(image)
            row["image_path"] = str(image.resolve())
            row["input_sha256"] = _file_digest(image)
        if row.get("pdf_path") and not Path(row["pdf_path"]).is_absolute():
            row["pdf_path"] = str((base / row["pdf_path"]).resolve())
        for field in (
            "page_number_1based",
            "agent_page_number",
            "pageStart",
            "pageEnd",
            "pdf_page_index",
            "page_number_in_doc",
        ):
            if row.get(field) is not None:
                value = row[field]
                minimum = 0 if field in {"pdf_page_index", "page_number_in_doc"} else 1
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < minimum
                ):
                    raise ValueError(
                        f"Invalid page metadata {field}={value} for {row['id']}"
                    )
        starts = [
            row[field]
            for field in ("page_number_1based", "agent_page_number", "pageStart")
            if row.get(field) is not None
        ]
        starts.extend(
            row[field] + 1
            for field in ("pdf_page_index", "page_number_in_doc")
            if row.get(field) is not None
        )
        if len(set(starts)) > 1:
            raise ValueError(f"Conflicting page number conventions for {row['id']}")
        if starts and row.get("pageEnd") is not None and row["pageEnd"] < starts[0]:
            raise ValueError(f"Reversed page range for {row['id']}")
        prepared.append(row)
    return prepared


def collect_source_records(
    paths, model, assets_dir, render_width=1024, chunk_chars=1600
):
    if render_width < 1 or chunk_chars < 1:
        raise ValueError("render_width and chunk_chars must be positive")
    assets = Path(assets_dir).expanduser().resolve()
    records, coverage = [], []
    files = []
    for original in paths:
        path = Path(original).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        files.extend(
            sorted(p for p in path.rglob("*") if p.is_file())
            if path.is_dir()
            else [path]
        )
    files = sorted(p for p in set(files) if not p.is_relative_to(assets))
    for source in files:
        extension = source.suffix.lower()
        if extension not in {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".txt", ".md"}:
            continue
        doc_id = hashlib.sha256(str(source).encode()).hexdigest()
        if extension == ".pdf":
            import pypdfium2 as pdfium

            document = pdfium.PdfDocument(source)
            processed, empty = [], []
            try:
                for index in range(len(document)):
                    page = document[index]
                    try:
                        row = {
                            "id": f"{doc_id}#page={index + 1}",
                            "doc_id": doc_id,
                            "source_path": str(source),
                            "pdf_path": str(source),
                            "pdf_page_index": index,
                            "page_number_1based": index + 1,
                            "pdf_page_count": len(document),
                        }
                        row["page_id"] = row["id"]
                        if model == "colbert":
                            text_page = page.get_textpage()
                            try:
                                text = text_page.get_text_range()
                            finally:
                                text_page.close()
                            if not text.strip():
                                empty.append(index + 1)
                                processed.append(index + 1)
                                continue
                            for start in range(0, len(text), chunk_chars):
                                records.append(
                                    {
                                        **row,
                                        "id": f"{row['id']}#chars={start}",
                                        "text": text[start : start + chunk_chars],
                                        "char_start": start,
                                        "char_end": min(start + chunk_chars, len(text)),
                                    }
                                )
                        else:
                            image_dir = (
                                assets
                                / doc_id
                                / _file_digest(source)
                                / f"width-{render_width}"
                            )
                            image_dir.mkdir(parents=True, exist_ok=True)
                            image_path = image_dir / f"page-{index + 1:06d}.png"
                            bitmap = page.render(
                                scale=render_width / page.get_size()[0]
                            )
                            try:
                                temporary_image = image_path.with_suffix(".png.tmp")
                                bitmap.to_pil().save(temporary_image, format="PNG")
                                temporary_image.replace(image_path)
                            finally:
                                bitmap.close()
                            records.append({**row, "image_path": str(image_path)})
                        processed.append(index + 1)
                    finally:
                        page.close()
                coverage.append(
                    {
                        "source": str(source),
                        "total_pages": len(document),
                        "processed_pages": processed,
                        "empty_text_pages": empty,
                        "all_pages_processed": len(processed) == len(document),
                    }
                )
            finally:
                document.close()
        elif model == "colbert" and extension in {".txt", ".md"}:
            text = source.read_text(encoding="utf-8")
            for start in range(0, len(text), chunk_chars):
                chunk = text[start : start + chunk_chars]
                if chunk.strip():
                    records.append(
                        {
                            "id": f"{doc_id}#chars={start}",
                            "doc_id": doc_id,
                            "source_path": str(source),
                            "text": chunk,
                            "char_start": start,
                            "char_end": min(start + chunk_chars, len(text)),
                        }
                    )
        elif model != "colbert" and extension in {".png", ".jpg", ".jpeg", ".webp"}:
            records.append(
                {
                    "id": doc_id,
                    "doc_id": doc_id,
                    "source_path": str(source),
                    "image_path": str(source),
                }
            )
    return records, coverage


def encoder_identity(encoder):
    model_path = getattr(encoder, "model_path", None)
    identity = {
        "model": encoder.model,
        "revision": encoder.revision,
        "model_path": str(Path(model_path).resolve()) if model_path else None,
    }
    if encoder.revision is None and model_path:
        model_path = Path(model_path)
        files = sorted(
            set(model_path.glob("*.safetensors"))
            | set(model_path.glob("*.bin"))
            | set(model_path.glob("*.json"))
        )
        signature = [
            (str(p.relative_to(model_path)), p.stat().st_size, p.stat().st_mtime_ns)
            for p in files
        ]
        identity["local_file_fingerprint"] = hashlib.sha256(
            json.dumps(signature).encode()
        ).hexdigest()
    return identity


def refresh_records(
    records,
    output,
    encoder,
    source_root=None,
    compression=None,
    batch_size=4,
    force=False,
    coverage=None,
    save_attention=False,
):
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be positive")
    rows = prepare_records(records, encoder.model, source_root)
    options = {
        "enabled": False,
        "method": "full",
        "max_vectors": 64,
        "prompt_policy": "include",
        **(compression or {}),
    }
    method = options["method"] if options["enabled"] else "full"
    need_attention = method == "attention" or save_attention
    identity = {
        **encoder_identity(encoder),
        "attention_layers": encoder.attention_layers if need_attention else None,
        "compression": {**options, "method": method},
        "save_attention": bool(save_attention),
    }
    policy = json.dumps(identity, sort_keys=True)
    for row in rows:
        row["encoding_fingerprint"] = hashlib.sha256(
            (policy + row["input_sha256"]).encode()
        ).hexdigest()
    output = Path(output).expanduser().resolve()
    old = EmbeddingStore(output) if (output / "CURRENT").exists() else None
    previous = (
        {r["id"]: i for i, r in enumerate(old.records)} if old is not None else {}
    )
    encoded = [None] * len(rows)
    attention_cache, visual_cache = [None] * len(rows), [None] * len(rows)
    pending, reused = [], 0
    for i, row in enumerate(rows):
        prior = previous.get(row["id"])
        if (
            old is not None
            and prior is not None
            and not force
            and old.records[prior].get("encoding_fingerprint")
            == row["encoding_fingerprint"]
        ):
            encoded[i] = old.vectors(prior)
            attention_cache[i], visual_cache[i] = (
                old.attention(prior),
                old.visual_mask(prior),
            )
            reused += 1
        else:
            pending.append(i)
    for first in range(0, len(pending), batch_size):
        selected = pending[first : first + batch_size]
        outputs = encoder.encode_documents(
            [rows[i] for i in selected], attention=need_attention
        )
        if len(outputs) != len(selected):
            raise ValueError("Encoder returned a different number of documents")
        for i, document in zip(selected, outputs):
            if save_attention and method == "full":
                attention_cache[i], visual_cache[i] = (
                    document.attention_scores,
                    document.visual_mask,
                )
            encoded[i] = compress_document(
                document.vectors,
                method,
                options["max_vectors"],
                attention_scores=document.attention_scores,
                visual_mask=document.visual_mask,
                prompt_policy=options["prompt_policy"],
                iterations=options.get("iterations", 12),
            )
    metadata = {
        "model": encoder.model,
        "revision": encoder.revision,
        "dimension": 128,
        "kind": "documents",
        "encoder_identity": encoder_identity(encoder),
        "compression": {**options, "method": method},
        "source_root": str(Path(source_root or ".").resolve()),
        "coverage": coverage or [],
        "attention_policy": "published intermediate layer windows"
        if need_attention and encoder.attention_layers is None
        else encoder.attention_layers,
    }
    if (
        save_attention
        and method == "full"
        and any(
            score is None or mask is None
            for score, mask in zip(attention_cache, visual_cache)
        )
    ):
        raise ValueError(
            "Encoder did not return attention scores and visual masks for every document"
        )
    write_store(
        output,
        rows,
        encoded,
        metadata,
        attention_scores=attention_cache
        if save_attention and method == "full"
        else None,
        visual_masks=visual_cache if save_attention and method == "full" else None,
        overwrite=old is not None,
    )
    return {
        "output": str(output),
        "items": len(rows),
        "encoded": len(pending),
        "reused": reused,
        "removed": len(set(previous) - {r["id"] for r in rows}),
        "model": encoder.model,
        "compression": metadata["compression"],
        "coverage": coverage or [],
    }
