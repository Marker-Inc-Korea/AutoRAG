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

Prepare models, dependencies and indexes explicitly before searching. The worker is started with Hugging Face offline flags. Retrieval sends only `search` requests and never refreshes or installs an index. Backend failures and partial-index diagnostics appear in the Agent's routing diagnostics while healthy retrieval sources remain available. The worker stays warm between requests; pending calls support abort and timeout, and an idle worker does not prevent CLI exit. Every termination path retains the worker until it exits and escalates to SIGKILL after two seconds when needed. Programmatic owners should call `await agent.dispose()` or `await lite.dispose()` at shutdown. MCP configuration reload waits for active requests before disposing a retired runtime, and MCP shutdown and per-ask Agents also release their workers.

The backend configuration selects the Full or compressed indexes and their models. Preserve each hit's original `source`, `metadata.pageStart`, `metadata.pageEnd`, `metadata.image_path` and `metadata.mirrorKind: "image"` for page-image evidence. Distinct blank-content pages receive distinct evidence IDs and final citations. Shared retrieval surfaces use the same registered `multivector` method.

`attachImages` defaults to `false`. Enabling it reads selected page image bytes into the model request, so configure a model that accepts image input and a provider you intend to receive those images. Reads are limited to the configured backend workspace or Agent search roots, regular PNG/JPEG/WebP files, at most 2 MiB per image and `maxImages` images. The default automatic fast phase waits for image retrieval before its first model request. An explicit `parallelFastPhase: true` overrides that scheduling choice and can draft before image retrieval completes.

To ingest added or changed PDFs explicitly, configure a writable native index in the Python backend with the matching `name`, `paths` and output path. Set `refreshIndex` to that name, then run:

```sh
autorag refresh --method multivector
```

The regular all-method/parsed refresh also refreshes that named backend when opted in. The backend receives the Agent's configured search paths and force flag. Prepared evaluation indexes are read-only and must not be used as refresh outputs. Omitting `refreshIndex` keeps this method retrieval-only. The Python CLI's own explicit `refresh` command remains available for preparing a native store.

The patch tests real local child-process transport and a local faux vision provider, including actual image bytes in the first model request and original PDF page citations in the final Agent result. They do not establish answer quality for a live remote model. That requires an explicitly configured vision provider and separate live validation.
