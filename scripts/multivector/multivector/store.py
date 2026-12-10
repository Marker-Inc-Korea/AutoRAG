import hashlib
import json
import os
import uuid
from pathlib import Path

import numpy as np


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _hash(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _array(values, dimension):
    result = np.asarray(values)
    if result.ndim != 2 or result.shape[1] != dimension or not len(result):
        raise ValueError(
            f"Expected nonempty Nx{dimension} vectors, received {result.shape}"
        )
    if result.dtype.kind != "f" or not np.isfinite(result).all():
        raise ValueError("Vectors must be finite floating point numbers")
    return result


class EmbeddingStore:
    def __init__(self, path, verify_checksums=True):
        self.path = Path(path).expanduser().resolve()
        self.data_path = self.path
        current = self.path / "CURRENT"
        if current.exists():
            version = current.read_text(encoding="utf-8").strip()
            if len(version) != 32 or any(c not in "0123456789abcdef" for c in version):
                raise ValueError(f"Invalid store version pointer: {current}")
            if not (self.path / ".multivector-store").is_file():
                raise ValueError(f"Missing native store marker: {self.path}")
            self.data_path = self.path / "versions" / version
        self.metadata = json.loads(
            (self.data_path / "metadata.json").read_text(encoding="utf-8")
        )
        self.dimension = int(self.metadata.get("dimension", 128))
        if self.dimension != 128:
            raise ValueError(
                f"Expected 128-dimensional Col-style index, received {self.dimension}"
            )
        self.records = read_jsonl(self.data_path / "manifest.jsonl")
        ids = [str(r["id"]) for r in self.records]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate item IDs in embedding manifest")
        if "item_count" in self.metadata and int(self.metadata["item_count"]) != len(
            ids
        ):
            raise ValueError("Manifest item count differs from metadata")
        checksums = {
            s.get("file"): s.get("sha256")
            for s in self.metadata.get("shards", [])
            if isinstance(s, dict)
        }
        shards = {}
        arrays, scores, masks = [], [], []
        for row in self.records:
            name = row["shard"]
            shard_path = (self.data_path / name).resolve()
            if not shard_path.is_relative_to(self.data_path.resolve()):
                raise ValueError(f"Shard path escapes index directory: {name}")
            if name not in shards:
                if (
                    verify_checksums
                    and checksums.get(name)
                    and _hash(shard_path) != checksums[name]
                ):
                    raise ValueError(f"Shard checksum mismatch: {shard_path}")
                with np.load(shard_path, allow_pickle=False) as data:
                    vectors = data["vectors"].copy()
                    lengths = data["lengths"].copy()
                    offsets = data["offsets"].copy()
                    attention = (
                        data["attention_scores"].copy()
                        if "attention_scores" in data
                        else None
                    )
                    visual = (
                        data["visual_mask"].copy() if "visual_mask" in data else None
                    )
                _array(vectors, self.dimension)
                if (
                    lengths.ndim != 1
                    or offsets.ndim != 1
                    or lengths.dtype.kind not in "iu"
                    or offsets.dtype.kind not in "iu"
                ):
                    raise ValueError(f"Invalid lengths/offsets in {shard_path}")
                if (
                    len(offsets) != len(lengths) + 1
                    or offsets[0] != 0
                    or np.any(lengths <= 0)
                ):
                    raise ValueError(f"Invalid lengths/offsets in {shard_path}")
                if not np.array_equal(np.diff(offsets), lengths) or int(
                    offsets[-1]
                ) != len(vectors):
                    raise ValueError(f"Corrupt shard offsets: {shard_path}")
                if attention is not None and (
                    attention.shape != (len(vectors),)
                    or not np.isfinite(attention).all()
                ):
                    raise ValueError(f"Invalid attention scores: {shard_path}")
                if visual is not None and (
                    visual.shape != (len(vectors),) or visual.dtype.kind != "b"
                ):
                    raise ValueError(f"Invalid visual mask: {shard_path}")
                shards[name] = (vectors, lengths, offsets, attention, visual)
            vectors, lengths, offsets, attention, visual = shards[name]
            index = int(row["row_in_shard"])
            if index < 0 or index >= len(lengths):
                raise ValueError(f"Manifest row is outside shard: {row['id']}")
            start, end = int(offsets[index]), int(offsets[index + 1])
            if int(row["offset"]) != start or int(row["length"]) != end - start:
                raise ValueError(f"Manifest offset/length mismatch: {row['id']}")
            record_revision = row.get("model_revision")
            if record_revision and record_revision != self.metadata.get("revision"):
                raise ValueError(f"Model revision mismatch: {row['id']}")
            arrays.append(vectors[start:end])
            scores.append(None if attention is None else attention[start:end])
            masks.append(None if visual is None else visual[start:end])
        self.lengths = np.asarray([len(a) for a in arrays], dtype=np.int64)
        self.offsets = np.concatenate(
            [np.zeros(1, dtype=np.int64), np.cumsum(self.lengths)]
        )
        self.flat_vectors = (
            np.concatenate(arrays)
            if arrays
            else np.empty((0, self.dimension), dtype=np.float16)
        )
        self._attention = scores
        self._visual = masks
        source_manifest = self.metadata.get("source_manifest")
        if (
            source_manifest
            and self.metadata.get("model") == "colbert"
            and any(not r.get("text") for r in self.records)
        ):
            source_path = Path(source_manifest).expanduser()
            if source_path.is_file():
                if (
                    verify_checksums
                    and self.metadata.get("source_sha256")
                    and _hash(source_path) != self.metadata["source_sha256"]
                ):
                    raise ValueError(
                        f"Source manifest checksum mismatch: {source_path}"
                    )
                originals = {
                    str(r.get("id", r.get("_id", r.get("passage_id")))): r
                    for r in read_jsonl(source_path)
                }
                for record in self.records:
                    source_record = originals.get(str(record["id"]), {})
                    if not record.get("text") and isinstance(
                        source_record.get("text"), str
                    ):
                        record["text"] = source_record["text"]

    def __len__(self):
        return len(self.records)

    def vectors(self, index):
        return self.flat_vectors[self.offsets[index] : self.offsets[index + 1]]

    def attention(self, index):
        return self._attention[index]

    def visual_mask(self, index):
        return self._visual[index]

    @property
    def size_bytes(self):
        return sum(p.stat().st_size for p in self.data_path.rglob("*") if p.is_file())


def write_store(
    path,
    records,
    vectors,
    metadata,
    attention_scores=None,
    visual_masks=None,
    overwrite=False,
    shard_items=32,
):
    path = Path(path).expanduser().resolve()
    records, vectors = list(records), list(vectors)
    if not isinstance(shard_items, int) or shard_items < 1:
        raise ValueError("shard_items must be positive")
    if len(records) != len(vectors):
        raise ValueError("Record and vector counts differ")
    ids = [str(r["id"]) for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate item IDs")
    dimension = int(metadata.get("dimension", 128))
    if dimension != 128:
        raise ValueError("Production stores require 128-dimensional vectors")
    for record in records:
        if record.get("model_revision") and record["model_revision"] != metadata.get(
            "revision"
        ):
            raise ValueError(
                f"Record model revision differs from output metadata: {record['id']}"
            )
    vectors = [_array(v, dimension) for v in vectors]
    stored = [v.astype(np.float16) for v in vectors]
    if any(not np.isfinite(v).all() for v in stored):
        raise ValueError("Vectors overflow float16 storage")
    if attention_scores is not None:
        attention_scores = [np.asarray(a, dtype=np.float32) for a in attention_scores]
        if len(attention_scores) != len(records) or any(
            a.shape != (len(v),) or not np.isfinite(a).all() or np.any(a < 0)
            for a, v in zip(attention_scores, vectors)
        ):
            raise ValueError("Attention scores must align with document vectors")
    if visual_masks is not None:
        visual_masks = [np.asarray(a, dtype=bool) for a in visual_masks]
        if len(visual_masks) != len(records) or any(
            a.shape != (len(v),) for a, v in zip(visual_masks, vectors)
        ):
            raise ValueError("Visual masks must align with document vectors")
    if path.exists() and any(path.iterdir()):
        if not (path / ".multivector-store").is_file():
            raise FileExistsError(
                f"Refuse to overwrite non-native/prepared store: {path}"
            )
        if (path / "CURRENT").exists() and not overwrite:
            raise FileExistsError(f"Store already exists: {path}")
    path.mkdir(parents=True, exist_ok=True)
    (path / ".multivector-store").touch()
    version = uuid.uuid4().hex
    destination = path / "versions" / version
    destination.mkdir(parents=True)
    manifest, shards = [], []
    for first in range(0, len(records), shard_items):
        batch = stored[first : first + shard_items]
        lengths = np.asarray([len(v) for v in batch], dtype=np.int32)
        offsets = np.concatenate(
            [np.zeros(1, dtype=np.int64), np.cumsum(lengths, dtype=np.int64)]
        )
        name = f"shard-{first // shard_items:06d}.npz"
        payload = {
            "vectors": np.concatenate(batch),
            "lengths": lengths,
            "offsets": offsets,
        }
        if attention_scores is not None:
            payload["attention_scores"] = np.concatenate(
                attention_scores[first : first + shard_items]
            )
        if visual_masks is not None:
            payload["visual_mask"] = np.concatenate(
                visual_masks[first : first + shard_items]
            )
        np.savez(destination / name, **payload)
        shards.append(
            {
                "file": name,
                "sha256": _hash(destination / name),
                "items": len(batch),
                "vectors": int(offsets[-1]),
            }
        )
        for i in range(len(batch)):
            item = {
                k: v
                for k, v in records[first + i].items()
                if k not in {"shard", "row_in_shard", "offset", "length", "index"}
            }
            item.update(
                id=ids[first + i],
                index=first + i,
                shard=name,
                row_in_shard=i,
                offset=int(offsets[i]),
                length=int(lengths[i]),
            )
            if metadata.get("revision"):
                item["model_revision"] = metadata["revision"]
            manifest.append(item)
    (destination / "manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in manifest),
        encoding="utf-8",
    )
    output_metadata = {
        **metadata,
        "dimension": 128,
        "stored_dtype": "float16",
        "format_version": 1,
        "item_count": len(records),
        "total_valid_vectors": sum(len(v) for v in vectors),
        "shards": shards,
    }
    (destination / "metadata.json").write_text(
        json.dumps(output_metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    EmbeddingStore(destination)
    temporary_pointer = path / f".CURRENT-{version}"
    temporary_pointer.write_text(version + "\n", encoding="utf-8")
    os.replace(temporary_pointer, path / "CURRENT")
    return path
