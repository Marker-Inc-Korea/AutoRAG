---
title: "Query-LoRA adaptation"
description: "Fine-tune an opt-in zero-reembed Query-LoRA adapter over frozen MinSync LanceDB vectors using your local search log."
---

# Query-LoRA adaptation

Standard vector search uses one frozen general-purpose embedding model for every workspace. AutoRAG can optionally adapt vector retrieval to **your own documents and query phrasing** via **zero-reembed Query-LoRA** (`autorag htmem`), powered by the Apache-2.0 [`ht-mem`](https://github.com/vkehfdl1/ht-mem) runtime and trainer.

Unlike full embedding fine-tuning, Query-LoRA trains a lightweight adapter on the **query encoder only** while keeping your existing MinSync LanceDB document embeddings frozen. You never have to re-embed your corpus.

## How it works

1. **Frozen document keys.** MinSync stores dense chunk embeddings in LanceDB beside your workspace (`minSync.embedder.id` must be an active vector embedder, not `"none"`).
2. **Local supervision from your searches.** `autorag htmem train` exports verified query-to-evidence pairs from `<memoryPath>.ranking.db` and `memory.json` (minimum LTR label `2` by default, deduplicated so validation queries never leak into training).
3. **Query-only LoRA fine-tuning.** `ht_mem.train_lancedb` trains a single-vector `query_lora` adapter (top-9 layers, `mix_4qhard_4kmeans` dual-space negative mining, `8` epochs by default) against your frozen document vectors.
4. **Validation-gate rollback.** The trainer checks validation nDCG@10 with a minimum gain gate (`val_gate_min_gain = 0.002`). If the adapted query encoder does not beat the frozen cold embeddings, it rolls back to cold mode automatically.
5. **Opt-in serving with fallback.** When `htmem.enabled` is `true` and a valid `.htmem` bundle and `ht-mem` binary are present, AutoRAG routes unscoped local vector retrieval through `HtMemRetrievalMethod` and transparently falls back to standard MinSync vectors whenever a query is scoped or if `ht-mem` returns no hits.

## Prerequisites

- An initialized MinSync dense vector index (`autorag refresh`).
- The standalone `ht-mem` Rust binary (`ht-mem-cli` crate on crates.io):

```bash
cargo install ht-mem-cli --features accelerate,metal
```

- A Python environment with `ht_mem` and `lancedb` installed for training (set `HT_MEM_PYTHON` or configure `htmem.pythonPath`).

## CLI commands

```bash
# Inspect prerequisites, logged runs, binary, and bundle readiness
autorag htmem status

# Train a zero-reembed Query-LoRA bundle from your ranking log, then enable it
autorag htmem train
autorag htmem enable

# Or export training JSONL separately for offline experiments
autorag htmem export-train --output ./htmem-data --valid-fraction 0.2 --min-label 2

# Toggle serving or point to an existing bundle
autorag htmem enable
autorag htmem disable
autorag htmem use /path/to/bundle.htmem --binary /path/to/ht-mem

# Query a trained bundle directly
autorag htmem search "refund approval clause" --top-k 10
```

Training is strictly opt-in: AutoRAG runs no automatic background Query-LoRA training. To adapt multi-channel fusion weights automatically as searches accumulate, combine Query-LoRA with [Learning to rank](learning-to-rank.md) (`autorag ltr auto-train on`).

## Configuration

`htmem` is off by default (`enabled: false`). When enabled in `config.json`:

```jsonc
{
  "htmem": {
    "enabled": true,
    "bundlePath": "/path/to/workspace/.autorag/htmem/bundle",
    "binaryPath": "/path/to/ht-mem",
    "pythonPath": "/path/to/python3",
    "device": "auto",
    "topK": 10
  }
}
```

| Field | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Route unscoped local vector search through the trained `.htmem` bundle when ready |
| `bundlePath` | `<workspace>/.autorag/htmem/bundle` | Directory containing the trained `.htmem` bundle |
| `binaryPath` | `HT_MEM_BIN` or `PATH` | Path to the `ht-mem` executable |
| `pythonPath` | `HT_MEM_PYTHON` or `python3` | Python executable used by `autorag htmem train` |
| `device` | `"auto"` | Runtime device (`auto`, `cpu`, `metal`, `cuda`) |
| `topK` | `10` | Default candidate limit returned by `ht-mem` search |
| `beams` | bundle default | Optional comma-separated beam widths for hierarchical tree search |
| `pureDocMix` | `true` | Keep pure document-level negative mixing during training export |
