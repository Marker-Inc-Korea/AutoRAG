---
title: "Overview"
description: "How AutoRAG turns configured search roots into parsed mirrors and local indexes, and what state it writes under your workspace and home."
---

# Overview

This page shows how `autorag refresh` moves documents from your search roots into the local indexes an agent searches, and what each index is for. It lists the refresh methods, the workspace state directory, and the fields `autorag status` reports.

## The indexing pipeline

Bulk indexing is model-free and runs only through `autorag refresh` or `autorag watch` — you can start asking in `autorag tui`, `autorag search`, or `autorag-mcp` immediately after `init` without waiting for indexing to finish (unindexed roots fall back to `filename_search` OS/walk search, dual-surface `grep`, and on-demand single-file binary `read` with write-through mirror caching, while background `autorag refresh` progressively unlocks BM25 → SPLADE → dense hybrid search).

1. **Search roots.** The configured `searchPaths` are walked. Files that no parser claims, files that exceed the parse-size cap, and byte-identical exact duplicates (size + streaming SHA-256) are skipped before parsing.
2. **Parsed mirrors (single-parse).** Every parseable source is parsed **once** into Markdown under `<workspace>/.autorag/parsed/files/<sha256>.md`, keyed by the SHA-256 of its virtual path. Exact canonical-text duplicates are also deduplicated in-process and recorded in `<workspace>/.autorag/parsed/exact-duplicates.json`, so `autorag duplicates` (`dupey scan-mirrors`) clusters exact and near-duplicate document families directly from mirrors without re-parsing source files. Parsing is incremental and durable: unchanged, verified mirrors are never read or parsed again, and the recording of completed work is owned by MinSync's stage protocol.
3. **MinSync workspace (hardware-tiered & progressive).** Parsed mirrors are staged into `<workspace>/.autorag/minsync/files/`, and MinSync performs Change Data Capture over the active hardware tier:
   - **`bm25-only`** (RAM < 16 GiB, or Windows/Linux without a discrete GPU): multilingual BM25 only, zero ML models downloaded or executed.
   - **`sparse+bm25`** (RAM ≥ 16 GiB with hardware accelerator — Apple Silicon 16–23 GiB or CUDA < 8 GB VRAM): `KURE-Sparse-nano` SPLADE + multilingual BM25.
   - **`full`** (Apple Silicon ≥ 24 GiB unified RAM, or CUDA ≥ 8 GB VRAM + ≥ 16 GiB RAM): Dense (`EmbeddingGemma-2`) + SPLADE + BM25.
   On a fresh workspace with `sparse+bm25` or `full` hardware, `autorag refresh` builds **Stage 1 (`bm25-only`)** first so search works immediately, then runs **Stage 2** (`minsync`-only) to download/build SPLADE and Dense vectors without re-parsing any documents. Pass `--background-upgrade` to return right after Stage 1 while Stage 2 runs in the background.
4. **Local indexes.** Retrieval reads these indexes: MinSync `bm25`, `sparse`, `vector`, and `hybrid` modes over the CDC chunks, and a cross-platform file-name index (`lightfind`).

The MinSync datasource is the semantic core. Memory, the chat-crawler sidecars, the GitHub Gist vector index, and the endpoint external CLIs are pointed at share one embedder with MinSync. See [Embedding backends](embedding-backends.md) and [Sparse index and chunking](sparse-and-chunking.md).

Direct `bash` reading of source files remains available. See [Retrieval overview](../retrieval/overview.md).

## The workspace state directory

`workspacePath` is the directory that owns AutoRAG's local state; it defaults to the current directory. Indexing writes only under `<workspace>/.autorag/` and the home directory — never into source documents.

| Path | Contents |
| --- | --- |
| `<workspace>/.autorag/parsed/files/` | Parsed Markdown mirrors, one `<sha256>.md` per source. |
| `<workspace>/.autorag/parsed/exact-duplicates.json` | Exact byte/text duplicate pairs recorded during single-parse sync for `dupey scan-mirrors`. |
| `<workspace>/.autorag/parsed/stage/` | MinSync's durable parse-stage lock, verified completions, journal, and snapshot. |
| `<workspace>/.autorag/parsed/pages/` | Per-mirror page index sidecars (`.json`), keyed to the Markdown they were measured on. |
| `<workspace>/.autorag/minsync/` | MinSync workspace: staged `files/` and MinSync's own `.minsync/` state. |
| `<workspace>/.autorag/datasources/` | Per-skill chunk stores and connector mirrors. |
| `<workspace>/.autorag/bin/` | Auto-installed MinSync binary. |
| `<workspace>/.autorag/lightfind/` | Cross-platform `lightfind` database (`lightfind.lfdb`) and socket state. |
| `<workspace>/.autorag/models/tessdata/` | Tesseract traineddata cache, only when OCR selects Tesseract. |
| `<workspace>/.autorag/refresh-progress.json` | Live refresh progress and owner pid (display and liveness, not the engine's recovery checkpoint). |
| `<workspace>/.autorag/refresh-complete.json` | Marker that a parsed-mirror refresh has completed at least once. |
| `<workspace>/.autorag/cloud-fingerprints.json` | dupey fingerprints for cloud and network files. |

The global home (`~/.autorag`, moved by `$AUTORAG_HOME`) holds `config.json`, `memory.json`, `attachments/`, `automations.json`, and TUI sessions. `AUTORAG_CONFIG` overrides the config path.

## Refresh methods

`autorag refresh` runs every method by default. `--method` takes a comma-separated list of `minsync`, `parsed`, `datasources`, `lightfind`, or `all`.

| Method | What it does |
| --- | --- |
| `parsed` | Parses changed sources into the parsed mirror and runs the exact-duplicate scan. |
| `minsync` | Runs `parsed`, then stages mirrors into the MinSync workspace and syncs the dense and SPLADE indexes. |
| `datasources` | Runs each configured datasource skill's indexing hook. |
| `lightfind` | Cross-platform (macOS/Linux/Windows): rebuilds the `lightfind` name index. |
| `all` | Every method above (the default when `--method` is omitted). |

Selecting `minsync` implies `parsed`. A `parsed` or `minsync` run also refreshes the platform file-name index. See [Refresh operations](refresh-operations.md) for diagnostics and failure behavior.

To drop and rebuild: `autorag index reset --method minsync,parsed --yes` removes the parsed mirror and MinSync indexes (keeping `bin`, `datasources`, and memory), and `autorag index rebuild --method minsync` resets then re-runs a forced refresh. Without `--method`, both targets are reset.

## Status fields

`autorag status` is a path-opaque, model-free snapshot. It runs a cheap stat-only staleness scan plus the cached last-refresh outcome, and never prints filesystem paths.

| Field | Meaning |
| --- | --- |
| `state` | `idle`, `indexing`, `success`, or `failed`. |
| `inFlight` | A refresh is running in this process. |
| `stale` | The index is missing, an engine is unavailable, or a source changed since the last refresh. |
| `lastStartedAt` / `lastFinishedAt` | Timestamps of the last refresh, when known. |
| `counts` | `scanned`, `written`, `deleted`, `skipped` for the last run. |
| `progress.phase` | Current phase: `parsed`, `minsync`, `datasources`, `lightfind`, or `finalizing`. |
| `progress.sourceFiles.total` | Total sources in the current parse pass. |
| `progress.minsync` | `synced`, `total`, and `filesSkipped` counters. |
| `progress.ownerAlive` | Whether the recorded owner pid is still alive. |
| `components` | Per-component readiness: `minsync`, `datasources`, `lightfind`. |
| `diagnostics` | The diagnostic codes from the last run (see [Refresh operations](refresh-operations.md)). |
| `lastError` | A path-free summary when the last refresh failed. |

## Next steps

Start from [Installation](../guide/installation.md), then read [Refresh operations](refresh-operations.md) before pointing AutoRAG at a large or partially-available collection.
