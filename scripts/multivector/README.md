# Local multi-vector backend

This optional Python backend provides token-level MaxSim retrieval for ColBERTv2 text passages and ColPali or ColQwen2 page images. The Agent launches it over a local JSON-lines subprocess connection. Models load from local directories; search never downloads weights or builds indexes.

## Setup

Use a separate Python environment with Python 3.10 or later and install the package from the repository root:

```sh
python -m pip install -e scripts/multivector
```

Prepare a local checkpoint, including its tokenizer or processor. Record the exact model revision used to build the index. Supported checkpoint families are:

| Encoder | Checkpoint | Model terms |
| --- | --- | --- |
| ColBERT | [colbert-ir/colbertv2.0](https://huggingface.co/colbert-ir/colbertv2.0) | MIT |
| ColPali | [vidore/colpali-v1.3-merged](https://huggingface.co/vidore/colpali-v1.3-merged) | Gemma terms for merged weights |
| ColQwen2 | [vidore/colqwen2-v1.0-merged](https://huggingface.co/vidore/colqwen2-v1.0-merged) | Apache 2.0 backbone; MIT adapters |

Weights and datasets are not included. Check the linked model cards and their terms before downloading or redistributing a checkpoint. Python dependencies are separate from the Agent's Node installation.

Copy `config.example.json` into a working directory, place PDFs under its `documents` directory, and set the local model path and revision. Backend configuration paths resolve relative to the configuration file. `cuda:0` is an example device; set `cpu` when appropriate.

Check local files without loading a model:

```sh
python -m multivector doctor --config /absolute/path/backend.json
```

Before the first refresh, a missing index is reported by `doctor`; this command does not create it.

## Index and search

To build an uncompressed image index directly:

```sh
python -m multivector refresh \
  --paths /absolute/path/documents \
  --output /absolute/path/indexes/full \
  --model colqwen2 \
  --model-path /absolute/path/models/colqwen2 \
  --revision 8076c402380ee60b54663fbfdea2f6a9feb8ee03 \
  --device cuda:0 --batch-size 1 --method full

python -m multivector inspect --store /absolute/path/indexes/full
```

Use `--model colbert` with a local ColBERTv2 checkpoint for text. A JSON-lines manifest passed through `--input` can reuse existing parsed text and source metadata. Each record needs a unique `id` and either `text` or `image_path`. Keep `source_path` or `pdf_path` and `page_number_1based` when available. PDF page rendering preserves one-based original page numbers.

To generate a compressed index while keeping the Full store intact:

```sh
python -m multivector compress \
  --store /absolute/path/indexes/full \
  --output /absolute/path/indexes/clustering-128 \
  --method clustering --max-vectors 128
```

The methods are:

- `full`: retain every valid document vector.
- `cosine`: initialize representatives with cosine farthest-point selection, then refine normalized cluster means with spherical Lloyd iterations.
- `clustering`: Ward clustering on normalized vectors, followed by normalized cluster means.
- `attention`: select vectors with the largest intermediate-layer visual attention scores. These scores must be saved during image encoding with `--save-attention`, or extracted while refreshing directly with `--method attention`. ColBERT attention compression is unsupported.

All methods retain the query encoder and MaxSim scoring. `max_vectors` includes prompt vectors. With `--prompt-policy preserve`, prompt vectors consume part of that budget. Compression never uses evaluation queries or qrels.

Point a backend configuration entry at the resulting index, then run:

```sh
python -m multivector search --config /absolute/path/backend.json --query "What does the chart show?"
```

To let the Agent refresh an index, configure its `paths` or `input_manifest`, and set the Agent's `multiVector.refreshIndex` to that entry's name. The example configuration builds a writable Ward-compressed index through this path. See [Agent configuration](../../docs/retrieval/multivector.md) for registration, image attachments, and citation behavior.

## Progressive Hybrid retrieval

Copy `progressive-config.example.json` to a working directory and set the local ColBERT and ColQwen2 checkpoint paths. It indexes the same documents as text and as three separate Ward-compressed visual stores with 32, 64, and 128 vectors per page. The `progressive` configuration selects text first and visual stages in increasing budget order. Every compressed entry explicitly sets `compression.enabled` to `true`; specifying only a compression method and vector budget leaves compression disabled.

Set `progressive.text_indexes` to `[]` for visual-only search. You can remove the ColBERT index and model entries from that backend configuration and omit the text index from `refreshIndexes`. The visual stages and local score-gap rules still apply.

Configure the Agent to refresh all four stores in one explicit operation:

```json
{
  "multiVector": {
    "python": "/absolute/path/environment/bin/python",
    "config": "/absolute/path/progressive-backend.json",
    "progressive": true,
    "refreshIndexes": ["text", "visual32", "visual64", "visual128"],
    "attachImages": false
  }
}
```

Then run `autorag refresh --method multivector`. The batch validates the complete list of configured index names before starting, refreshes them sequentially, and returns one outcome per index. An index failure does not prevent later indexes from refreshing. Each writable index publishes its own atomic snapshot; the batch is not atomic across indexes. A single shared `output` override is rejected for a batch containing multiple indexes. The existing `refreshIndex` option still selects a single index.

The example enables local early stopping. The K32 stage's `"min_score_gap": 0.10` allows an exit when the top visual page agrees with the top fused page and beats the next distinct visual page by more than the relative gap. Configure K64 independently. Omit a stage's gap to always advance to the next K from that stage. K128 is the fallback. The example values are illustrative. Calibrate them on validation queries for your own models and index.

For remote evidence judging, remove `min_score_gap` from every stage and set `progressive.sufficiency` to an explicitly enabled configuration like this:

```json
{
  "mode": "evidence",
  "enabled": true,
  "model": "<your configured model>",
  "api_key_env": "AUTORAG_QWEN_API_KEY",
  "base_url_env": "AUTORAG_QWEN_BASE_URL",
  "send_images": true,
  "state_path": "demo-data/qwen-usage.json",
  "max_requests": 20,
  "max_total_tokens": 100000,
  "max_output_tokens": 256,
  "max_evidence_pages": 2
}
```

This opt-in sends the question and selected evidence to the configured endpoint. Set `send_images` to send selected page images as evidence. Keep credentials in the named environment variables. The judge extracts the question's requirements once and assesses the retrieved evidence after each stage. Text citations must quote the cited page. Visual requirements need citations to attached images. Missing or conflicting requirements remain unresolved. The default `progressive.time_budget_ms` is 30000 and covers requirement extraction, judgments, encoding, and search. The budget is checked between stages and caps each judge request's socket timeout. A local encoding or search already in progress can finish after the deadline. The response records the stop reason and unresolved requirements. Token log probabilities and their coverage are available for analysis.

## Store and evaluation

Stores contain numeric FP16 vector shards, lengths, records, model identity, and checksums. New writable snapshots become visible through an atomic `CURRENT` pointer; an interrupted refresh leaves the preceding snapshot active. Existing prepared stores are read-only, and compression requires a separate output path.

`evaluate` accepts qrels and either original query text with `--live` or a compatible query-vector store. Live timings include query encoding and retrieval after configured warm-up; cached-query timings explicitly exclude encoding. Reports include Recall, nDCG, MRR, p95 latency, active index bytes, and MaxSim operation counts. Use `--unit document` for document qrels or `--unit page` for page qrels. `fuse` combines saved rankings through reciprocal-rank fusion.

Compare measured progressive responses with a fixed K128 run using:

```sh
python -m multivector compare-progressive \
  --adaptive /absolute/path/adaptive-responses.json \
  --fixed128 /absolute/path/fixed128-responses.json \
  --qrels /absolute/path/qrels.tsv \
  --output /absolute/path/progressive-comparison.json --unit page
```

Each response file maps the same query IDs to full responses with `results` and measured `statistics.total_ms`. Adaptive responses also need `statistics.selected_k` equal to 32, 64, or 128 and measured `statistics.judge_ms`. Record zero when no judge ran. Text-only results use `selected_k: null` with `stop_reason: "time_budget"` if the deadline expires or `"visual_unavailable"` if every visual stage fails. The evaluator also accepts the older `"max_k"` failure label. These queries still contribute to recall and total latency. End-to-end totals must include query encoding, model and index loading, and every API judgment. Every compared query needs qrels. Unused qrels are reported as excluded from the measured subset.

The report includes Recall, nDCG, MRR, total and judge p95 latency, and the selected-K distribution. A false early stop means an adaptive K32/K64 result retrieved no relevant page while fixed K128 retrieved at least one. A harmful early stop means it lost any relevant page found by fixed K128, including partial recall losses. Both report query IDs and rates over all compared queries and over eligible K32/K64 queries. A K128 failure can retain a prior K32/K64 ranking with `stop_reason: "visual_unavailable"`; this is an attempted larger-stage failure rather than an early stop and is excluded from early-stop eligibility. Legacy `"max_k"` failures are treated the same way. Time-budget returns at K32/K64 remain eligible. Lost relevant pages are deduplicated at the selected evaluation unit.

Run the CPU tests from this directory:

```sh
python -m unittest discover -s tests -v
```

Tests use generated local fixtures and fake encoders. They require no model download, API credentials, or GPU.

## Browser demo

The optional browser demo compares Full, cosine, and Ward indexes, previews the original PDF page, and can index an uploaded PDF after an explicit refresh. It shares a query encoding across matching model configurations. Local processing and remote answer generation are separate actions.

For a self-contained sample, the quickstart creates a public two-page synthetic PDF, builds three indexes with a local ColQwen2 checkpoint, and writes a demo configuration:

```sh
python scripts/multivector/quickstart.py \
  --model-path /absolute/path/models/colqwen2 \
  --revision 8076c402380ee60b54663fbfdea2f6a9feb8ee03 \
  --device cuda:0 --output /absolute/path/sample-demo

python -m multivector demo --config /absolute/path/sample-demo/demo-config.json
```

Open `http://127.0.0.1:8765/`. To create only the synthetic PDF without a model, use `python scripts/multivector/quickstart.py --sample-only --output /absolute/path/sample`.

For existing indexes, adapt `demo-config.example.json` instead. Paths resolve relative to that file. No GPU allocation limit is imposed by default; `demo.gpu_memory_fraction` can set a process-local fraction explicitly. Keep the default loopback binding. A trusted reverse proxy can be configured with explicit `demo.allowed_hosts` and `demo.allowed_origins` values.

Answer generation is disabled by default. To enable it, set `answer.enabled`, an explicit compatible `answer.model`, and the endpoint and key through `AUTORAG_QWEN_BASE_URL` and `AUTORAG_QWEN_API_KEY`. An owner-only credential file can also be loaded through `--qwen-key-file`; no credential value belongs in JSON or command arguments. Pressing the answer button sends selected evidence to the configured remote endpoint. `answer.send_images` separately opts into sending page images.

The answer service caches responses and records application request and token limits in the demo data directory. Its counters cover this application rather than every user of a shared provider key. Redirects are rejected, and only evidence registered by the server can be submitted through the demo. The initial example permits at most 20 attempts and 100,000 budgeted tokens; adjust those limits explicitly for the intended deployment.
