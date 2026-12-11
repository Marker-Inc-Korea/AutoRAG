---
title: "Multi-vector retrieval"
description: "Configure optional local Col-style primary retrieval, explicit refresh, page-image evidence and Python worker lifecycle."
---

# Multi-vector retrieval

Multi-vector retrieval is optional and disabled by default. It adds a local Col-style MaxSim primary retriever to the shared retrieval engine and the Agent's separate first-answer prefetch. Existing MinSync/Hybrid configuration continues to work without it.

The Node package includes the Python backend in `scripts/multivector` and locates it from the installed package automatically. Prepare its Python dependencies and models explicitly in the chosen Python environment. Set `workspace` to override that module root with a directory containing another `multivector/` module. Use absolute interpreter and workspace paths in deployed services. The same configuration works from a built or installed Node distribution because no repository-relative Python path is assumed.

Add this object to the Agent configuration, substituting your own paths:

```json
{
  "multiVector": {
    "python": "/path/to/environment/bin/python",
    "workspace": "/path/to/multivector-project",
    "config": "configs/local-native.json",
    "refreshIndex": "local-pages",
    "attachImages": true,
    "maxImages": 3,
    "timeoutMs": 300000
  }
}
```

`workspace` is relative to the Agent config file; `config` is relative to that workspace. The programmatic `AutoRAGAgent` option resolves `workspace` relative to the current working directory. `python` and `config` are required when enabled; omitting `workspace` selects the bundled backend. Use an absolute backend config path when omitting `workspace`. Set `multiVector` to `false` or omit it to disable the backend. This configuration is trusted local process configuration.

Prepare models, dependencies and indexes explicitly before searching. The worker is started with Hugging Face offline flags. Retrieval sends only `search` or explicitly configured `search_progressive` requests and never refreshes or installs an index. Backend failures and partial-index diagnostics appear in the Agent's routing diagnostics while healthy retrieval sources remain available. The worker stays warm between requests; pending calls support abort and timeout, and an idle worker does not prevent CLI exit. Every termination path retains the worker until it exits and escalates to SIGKILL after two seconds when needed. Programmatic owners should call `await agent.dispose()` or `await lite.dispose()` at shutdown. MCP configuration reload waits for active requests before disposing a retired runtime, and MCP shutdown and per-ask Agents also release their workers.

The backend configuration selects the Full or compressed indexes and their models. Preserve each hit's original `source`, `metadata.pageStart`, `metadata.pageEnd`, `metadata.image_path` and `metadata.mirrorKind: "image"` for page-image evidence. Distinct blank-content pages receive distinct evidence IDs and final citations. Shared retrieval surfaces use the same registered `multivector` method.

`attachImages` defaults to `false`. Enabling it reads selected page image bytes into the model request, so configure a model that accepts image input and a provider you intend to receive those images. Reads are limited to the configured backend workspace or Agent search roots, regular PNG/JPEG/WebP files, at most 2 MiB per image and `maxImages` images. The default automatic fast phase waits for image retrieval or configured progressive assessment before its first model request. An explicit `parallelFastPhase: true` overrides that scheduling choice and can draft before image retrieval completes.

To ingest added or changed PDFs explicitly, configure a writable native index in the Python backend with the matching `name`, `paths` and output path. Set `refreshIndex` to that name, then run:

```sh
autorag refresh --method multivector
```

The regular all-method/parsed refresh also refreshes that named backend when opted in. The backend receives the Agent's configured search paths and force flag. Prepared evaluation indexes are read-only and must not be used as refresh outputs. Omitting both `refreshIndex` and `refreshIndexes` keeps this method retrieval-only. The Python CLI's own explicit `refresh` command remains available for preparing a native store.

The patch tests real local child-process transport and a local faux vision provider, including actual image bytes in the first model request and original PDF page citations in the final Agent result. They do not establish answer quality for a live remote model. That requires an explicitly configured vision provider and separate live validation.

## Progressive text and visual retrieval

Set `multiVector.progressive` to `true` to use the backend's configured text and visual stages. It defaults to `false`. The backend uses page evaluation units so text and image hits can be fused by the same original PDF page. A backend plan names existing prebuilt indexes:

```json
{
  "unit": "page",
  "progressive": {
    "text_indexes": ["text"],
    "visual_stages": [
      { "k": 32, "index_names": ["visual32"], "min_score_gap": 0.10 },
      { "k": 64, "index_names": ["visual64"], "min_score_gap": 0.08 },
      { "k": 128, "index_names": ["visual128"] }
    ]
  }
}
```

Set `min_score_gap` on any K32 or K64 stage where early stopping is allowed. A gap of `0.10` requires the top visual page to lead the next distinct page by more than 10%, using their score difference divided by the larger absolute MaxSim score. Each visual index must pass its gap check and agree with the top fused page. A missing ranking, missing runner-up, disagreement, or gap at or below the threshold advances to the next stage. K128 is the final fallback. The example values are illustrative. Tune each stage on a validation set for your corpus and models. The gap measures ranking separation. It does not verify the evidence needed to answer the question.

Set `text_indexes` to `[]` to run the visual stages without ColBERT. This also works with `min_score_gap`. Calibrate the gaps again when changing modalities. For fixed visual search, keep only the desired visual index in the backend `indexes` list and set `multiVector.progressive` to `false`. To refresh visual stores only, list only their names in `multiVector.refreshIndexes`. The Agent's MinSync retrieval has its own configuration.

Omit `min_score_gap` from both stages to always proceed to K128 within the budget. For API evidence judging, omit the gaps and configure `progressive.sufficiency` with `mode: "evidence"`, `enabled: true`, a model and explicit `api_key_env`/`base_url_env` references. Keep credentials in those environment variables. The judge decomposes the question once and assesses the evidence in each reached stage. Code validates cited evidence IDs and text quotations. API or parsing failures advance to the next stage within the time budget. Log probabilities are available for analysis.

The backend records the selected K, stop reason and unresolved requirements in `metadata.progressiveAssessment`. The Agent supplies one structured assessment note to the answer model, including when `attachImages` is false. It marks that assessment as unverified retrieval data and asks the answer to state unresolved requirements as limitations. Page-image attachment to the answer model remains controlled by `multiVector.attachImages`; sending images to the separate sufficiency judge requires its own `progressive.sufficiency.send_images` opt-in.

Programmatic `MultiVectorMethod.retrieve` accepts `MultiVectorRetrievalOptions`: `indexNames` selects an explicit subset and overrides progressive routing; `querySessionId` identifies a bounded query-encoding cache session. Index selections contain 1–64 unique nonblank names of at most 256 characters. Session IDs are nonblank and at most 128 characters. The JSONL protocol uses `index_names` and `query_session`; omitting either preserves ordinary retrieval defaults.

## Batch refresh and partial results

Use `multiVector.refreshIndexes` to refresh text and visual stages in one explicit request:

```json
{
  "multiVector": {
    "python": "/path/to/environment/bin/python",
    "config": "/path/to/backend.json",
    "progressive": true,
    "refreshIndexes": ["text", "visual32", "visual64", "visual128"]
  }
}
```

`refreshIndexes` and the legacy `refreshIndex` are mutually exclusive. Each named index must have a writable native refresh configuration. The backend returns an `indexes` array with each index's `ok`, counts or typed underlying error, plus available numeric aggregate counts. A failure retains healthy index outcomes and makes the CLI JSON envelope's `ok` false. A batch refresh does not provide an atomic transaction across all indexes: successfully refreshed indexes remain updated when another index fails.
