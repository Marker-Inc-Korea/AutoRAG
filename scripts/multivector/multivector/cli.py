import argparse
import json
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from .compression import METHODS, compress_document
from .encoders import ModelEncoder
from .evaluation import compare_runs, evaluate_rankings, load_qrels
from .fusion import reciprocal_rank_fusion
from .ingest import collect_source_records, encoder_identity, refresh_records
from .retrieval import MaxSimIndex
from .store import EmbeddingStore, read_jsonl, write_store


def _emit(value, stream=None):
    print(
        json.dumps(value, ensure_ascii=False, allow_nan=False),
        file=stream or sys.stdout,
        flush=True,
    )


def _model_encoder(args, store=None):
    model = args.model or (store.metadata.get("model") if store is not None else None)
    if (
        store is not None
        and args.model is not None
        and args.model != store.metadata.get("model")
    ):
        raise ValueError("Configured query model differs from index model")
    if (
        store is not None
        and args.revision is not None
        and args.revision != store.metadata.get("revision")
    ):
        raise ValueError("Configured query revision differs from index revision")
    if model is None:
        raise ValueError("A model must be specified")
    path = args.model_path
    revision = args.revision
    if not path:
        raise ValueError("A local --model-path is required for encoding")
    encoder = ModelEncoder(
        model,
        path,
        device=args.device,
        revision=revision,
        attention_layers=getattr(args, "attention_layers", None),
    )
    if store is not None:
        _validate_encoder(encoder, store)
    return encoder


def _validate_encoder(encoder, store):
    if encoder.model != store.metadata.get(
        "model"
    ) or encoder.revision != store.metadata.get("revision"):
        raise ValueError(
            f"Actual query encoder model/revision {(encoder.model, encoder.revision)} differs from index {(store.metadata.get('model'), store.metadata.get('revision'))}"
        )
    stored_identity = store.metadata.get("encoder_identity")
    if stored_identity is not None and stored_identity != encoder_identity(encoder):
        raise ValueError(
            "Actual query encoder identity differs from native index identity"
        )


def _query_from_store(path, query_id, document_store):
    queries = EmbeddingStore(path)
    if queries.metadata.get("kind") != "queries":
        raise ValueError("Query cache must be a queries store")
    for field in ("model", "revision"):
        if queries.metadata.get(field) != document_store.metadata.get(field):
            raise ValueError(f"Query/document {field} mismatch")
    lookup = {str(row["id"]): i for i, row in enumerate(queries.records)}
    if str(query_id) not in lookup:
        raise ValueError(f"Query ID not found: {query_id}")
    return queries.vectors(lookup[str(query_id)])


def _separate_output(output, *stores):
    destination = Path(output).expanduser().resolve()
    for store in stores:
        source = (
            store.path
            if isinstance(store, EmbeddingStore)
            else Path(store).expanduser().resolve()
        )
        if destination == source or destination.is_relative_to(source):
            raise ValueError(
                f"Output must be outside the read-only input store: {source}"
            )
    return destination


def _inspect(args):
    store = EmbeddingStore(args.store)
    return {
        "path": str(store.path),
        "snapshot": str(store.data_path),
        "items": len(store),
        "vectors": len(store.flat_vectors),
        "dimension": store.dimension,
        "length_min": int(store.lengths.min()) if len(store) else 0,
        "length_max": int(store.lengths.max()) if len(store) else 0,
        "index_bytes": store.size_bytes,
        "metadata": store.metadata,
    }


def _search(args):
    if args.config:
        from .runtime import RetrievalRuntime

        path = Path(args.config).expanduser().resolve()
        runtime = RetrievalRuntime(json.loads(path.read_text()), base_path=path.parent)
        if args.progressive:
            from .progressive import search_progressive

            if args.index_name:
                raise ValueError("--progressive uses the configured stage indexes")
            return search_progressive(
                runtime,
                args.query,
                top_k=args.top_k,
                unit=args.unit,
                scope=args.scope,
                query_session=args.query_session,
            )
        return runtime.search(
            args.query,
            top_k=args.top_k,
            unit=args.unit,
            scope=args.scope,
            index_names=args.index_name,
            query_session=args.query_session,
        )
    if args.progressive or args.index_name or args.query_session:
        raise ValueError(
            "Progressive, index selection and query sessions require --config"
        )
    if not args.store:
        raise ValueError("search requires --store or --config")
    store = EmbeddingStore(args.store)
    index = MaxSimIndex(
        store, device=args.device, source_root=args.source_root or Path.cwd()
    )
    encoding_ms, included = 0.0, False
    if args.query_store:
        vectors = _query_from_store(args.query_store, args.query_id, store)
    elif args.query_vectors:
        vectors = np.load(args.query_vectors, allow_pickle=False)
    elif args.query:
        encoder = _model_encoder(args, store)
        _validate_encoder(encoder, store)
        started = time.perf_counter()
        vectors = encoder.encode_queries([args.query])[0]
        encoding_ms = (time.perf_counter() - started) * 1000
        included = True
    else:
        raise ValueError(
            "Supply --query, --query-store with --query-id, or --query-vectors"
        )
    hits = index.search(
        vectors,
        top_k=args.top_k,
        unit=args.unit or "item",
        scope=args.scope,
        model=args.model,
        revision=args.revision,
    )
    return {
        "results": hits,
        "statistics": {
            **index.last_statistics,
            "query_encoding_ms": encoding_ms,
            "query_encoding_included": included,
            "total_ms": encoding_ms + index.last_statistics["search_ms"],
            "query_representation": "live"
            if included
            else "cached_or_external_auxiliary",
        },
    }


def _compress(args):
    store = EmbeddingStore(args.store)
    if store.metadata.get("kind") == "queries":
        raise ValueError(
            "Compression is document-side only; query caches remain unchanged"
        )
    _separate_output(args.output, store)
    arrays = []
    started = time.perf_counter()
    for i in range(len(store)):
        arrays.append(
            compress_document(
                store.vectors(i),
                args.method,
                args.max_vectors,
                attention_scores=store.attention(i),
                visual_mask=store.visual_mask(i),
                prompt_policy=args.prompt_policy,
                iterations=args.iterations,
            )
        )
    compression = {
        "enabled": args.method != "full",
        "method": args.method,
        "max_vectors": args.max_vectors,
        "prompt_policy": args.prompt_policy,
        "iterations": args.iterations,
        "document_side_only": True,
        "query_encoder_changed": False,
        "scoring": "MaxSim",
        "selection_uses_evaluation_queries": False,
    }
    meta = {
        **store.metadata,
        "compression": compression,
        "parent_store": str(store.path),
        "kind": "documents",
    }
    write_store(args.output, store.records, arrays, meta, overwrite=args.overwrite)
    saved = EmbeddingStore(args.output)
    return {
        "output": str(saved.path),
        "items": len(saved),
        "input_vectors": len(store.flat_vectors),
        "output_vectors": len(saved.flat_vectors),
        "input_index_bytes": store.size_bytes,
        "output_index_bytes": saved.size_bytes,
        "elapsed_seconds": time.perf_counter() - started,
        "compression": compression,
    }


def _refresh(args):
    encoder = _model_encoder(args)
    coverage = []
    if args.input:
        rows = read_jsonl(args.input)
    elif args.paths:
        rows, coverage = collect_source_records(
            args.paths,
            encoder.model,
            Path(args.output).parent / "rendered-pages",
            render_width=args.render_width,
        )
    else:
        raise ValueError("refresh requires --input JSONL or --paths")
    compression = {
        "enabled": args.method != "full",
        "method": args.method,
        "max_vectors": args.max_vectors,
        "prompt_policy": args.prompt_policy,
    }
    return refresh_records(
        rows,
        args.output,
        encoder,
        source_root=args.source_root or Path.cwd(),
        compression=compression,
        batch_size=args.batch_size,
        force=args.force,
        coverage=coverage,
        save_attention=args.save_attention,
    )


def _rankings_file(path):
    result = {}
    for row in read_jsonl(path):
        query = str(row.get("query_id", row.get("qid", row.get("id"))))
        result[query] = row.get("results", row.get("top10", row.get("top_k", [])))
    return result


def _evaluate(args):
    store = EmbeddingStore(args.store)
    index = MaxSimIndex(
        store, device=args.device, source_root=args.source_root or Path.cwd()
    )
    qrels = load_qrels(args.qrels)
    query_ids = list(qrels)
    if args.limit:
        if args.limit < 1:
            raise ValueError("limit must be positive")
        query_ids = query_ids[: args.limit]
        qrels = {query: qrels[query] for query in query_ids}
    if args.live:
        if not args.queries:
            raise ValueError(
                "Live evaluation requires --queries with original query text"
            )
        texts = {
            str(row.get("id", row.get("_id", row.get("query_id")))): row.get(
                "text", row.get("query")
            )
            for row in read_jsonl(args.queries)
        }
        encoder = _model_encoder(args, store)
        _validate_encoder(encoder, store)
        for _ in range(args.warmup):
            warm = encoder.encode_queries(
                ["What information does this document contain?"]
            )[0]
            index.search(warm, top_k=args.top_k, unit=args.unit)
        queries, lookup = None, None
    else:
        if not args.query_store:
            raise ValueError(
                "Cached evaluation requires --query-store; use --live to include query encoding"
            )
        queries = EmbeddingStore(args.query_store)
        if queries.metadata.get("kind") != "queries":
            raise ValueError("Evaluation query cache must be a queries store")
        for field in ("model", "revision"):
            if queries.metadata.get(field) != store.metadata.get(field):
                raise ValueError(f"Query/document {field} mismatch")
        lookup = {str(row["id"]): i for i, row in enumerate(queries.records)}
    output = _separate_output(
        args.output, store, *([queries] if queries is not None else [])
    )
    if (output / "metrics.json").exists() and not args.overwrite:
        raise FileExistsError(
            f"Evaluation output exists: {output}; choose a new path or --overwrite"
        )
    output.mkdir(parents=True, exist_ok=True)
    rankings, latencies, errors, operations = {}, {}, {}, {}
    started_all = time.perf_counter()
    with (output / "results.jsonl").open("w", encoding="utf-8") as stream:
        for query_id in query_ids:
            started = time.perf_counter()
            try:
                vector = (
                    encoder.encode_queries([texts[query_id]])[0]
                    if args.live
                    else queries.vectors(lookup[query_id])
                )
                hits = index.search(
                    vector,
                    top_k=args.top_k,
                    unit=args.unit,
                    model=encoder.model if args.live else queries.metadata.get("model"),
                    revision=encoder.revision
                    if args.live
                    else queries.metadata.get("revision"),
                )
                latencies[query_id] = (time.perf_counter() - started) * 1000
                rankings[query_id] = hits
                operations[query_id] = index.last_statistics
                row = {
                    "query_id": query_id,
                    "results": hits,
                    "latency_ms": latencies[query_id],
                    "statistics": operations[query_id],
                }
            except Exception as error:
                errors[query_id] = f"{type(error).__name__}: {error}"
                rankings[query_id] = []
                row = {"query_id": query_id, "results": [], "error": errors[query_id]}
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
    report = evaluate_rankings(
        rankings, qrels, k=args.top_k, latencies_ms=latencies, unit=args.unit
    )
    report.update(
        errors=errors,
        index={
            "path": str(store.path),
            "bytes": store.size_bytes,
            "items": len(store),
            "vectors": len(store.flat_vectors),
            "model": store.metadata.get("model"),
            "revision": store.metadata.get("revision"),
            "compression": store.metadata.get("compression", {"method": "full"}),
        },
        measurement={
            "query_encoding_included": bool(args.live),
            "latency_scope": "warm query encoding + MaxSim + source mapping"
            if args.live
            else "auxiliary cached query vectors + MaxSim + source mapping; query encoding excluded",
            "model_load_included": False
            if args.live and args.warmup
            else bool(args.live),
            "warmup_queries": args.warmup if args.live else 0,
            "repeats": 1,
            "device": args.device,
            "query_set": "subset" if args.limit else "all qrels queries",
            "elapsed_seconds": time.perf_counter() - started_all,
            "dot_products": sum(s["dot_products"] for s in operations.values()),
            "multiply_accumulate_operations": sum(
                s["multiply_accumulate_operations"] for s in operations.values()
            ),
        },
    )
    if args.baseline:
        report["baseline_comparison"] = compare_runs(
            _rankings_file(args.baseline), rankings, qrels, k=args.top_k, unit=args.unit
        )
    (output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "output": str(output),
        "aggregate": report["aggregate"],
        "errors": len(errors),
        "measurement": report["measurement"],
    }


def _fuse(args):
    runs = {}
    for item in args.run:
        name, separator, path = item.partition("=")
        if not separator or not name or not path or name in runs:
            raise ValueError("Each --run must be a unique name=results.jsonl")
        rankings = _rankings_file(path)
        for hits in rankings.values():
            for hit in hits:
                hit.setdefault("content", "")
                hit.setdefault("source", str(hit.get("doc_id", hit["id"])))
                hit.setdefault("metadata", {})
                if hit.get("doc_id") is not None:
                    hit["metadata"].setdefault("doc_id", hit["doc_id"])
        runs[name] = rankings
    queries = set().union(*(set(run) for run in runs.values()))
    rankings = {
        query: reciprocal_rank_fusion(
            {name: run.get(query, []) for name, run in runs.items()},
            top_k=args.top_k,
            unit=args.unit,
            rank_constant=args.rank_constant,
        )
        for query in sorted(queries)
    }
    output = Path(args.output).expanduser().resolve()
    if (output / "results.jsonl").exists() and not args.overwrite:
        raise FileExistsError(f"Fusion output exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.jsonl").write_text(
        "".join(
            json.dumps({"query_id": query, "results": hits}, ensure_ascii=False) + "\n"
            for query, hits in rankings.items()
        ),
        encoding="utf-8",
    )
    report = {
        "method": "reciprocal_rank_fusion",
        "rank_constant": args.rank_constant,
        "unit": args.unit,
        "queries": len(queries),
        "runs": list(runs),
    }
    if args.qrels:
        report.update(
            evaluate_rankings(
                rankings, load_qrels(args.qrels), k=args.top_k, unit=args.unit
            )
        )
    (output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "output": str(output),
        "queries": len(queries),
        "aggregate": report.get("aggregate"),
    }


def _compare_progressive(args):
    from .adaptive_evaluation import evaluate_progressive_runs

    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Comparison output exists: {output}")
    adaptive = json.loads(Path(args.adaptive).read_text())
    fixed = json.loads(Path(args.fixed128).read_text())
    report = evaluate_progressive_runs(
        adaptive, fixed, load_qrels(args.qrels), k=args.top_k, unit=args.unit
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def _doctor(args):
    from .doctor import check_environment

    return check_environment(args.config, check_gpu=args.gpu, deep=args.deep)


def _parser():
    parser = argparse.ArgumentParser(prog="multivector")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("--store", required=True)
    search = commands.add_parser("search")
    search.add_argument("--store")
    search.add_argument("--config")
    search.add_argument("--query")
    search.add_argument("--query-store")
    search.add_argument("--query-id")
    search.add_argument("--query-vectors")
    search.add_argument("--top-k", type=int, default=10)
    search.add_argument("--unit", choices=["item", "document", "page"])
    search.add_argument("--scope")
    search.add_argument("--progressive", action="store_true")
    search.add_argument("--index-name", action="append")
    search.add_argument("--query-session")
    compress = commands.add_parser("compress")
    compress.add_argument("--store", required=True)
    compress.add_argument("--output", required=True)
    compress.add_argument("--iterations", type=int, default=12)
    compress.add_argument("--overwrite", action="store_true")
    refresh = commands.add_parser("refresh")
    refresh.add_argument("--input")
    refresh.add_argument("--paths", nargs="+")
    refresh.add_argument("--output", required=True)
    refresh.add_argument("--batch-size", type=int, default=4)
    refresh.add_argument("--force", action="store_true")
    refresh.add_argument("--save-attention", action="store_true")
    refresh.add_argument("--attention-layers", nargs="+", type=int)
    refresh.add_argument("--render-width", type=int, default=1024)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--store", required=True)
    evaluate.add_argument("--query-store")
    evaluate.add_argument("--queries")
    evaluate.add_argument("--qrels", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--baseline")
    evaluate.add_argument("--live", action="store_true")
    evaluate.add_argument("--warmup", type=int, default=2)
    evaluate.add_argument("--top-k", type=int, default=10)
    evaluate.add_argument(
        "--unit", choices=["item", "document", "page"], default="item"
    )
    evaluate.add_argument("--limit", type=int)
    evaluate.add_argument("--overwrite", action="store_true")
    fuse = commands.add_parser("fuse")
    fuse.add_argument("--run", action="append", required=True)
    fuse.add_argument("--output", required=True)
    fuse.add_argument("--qrels")
    fuse.add_argument("--unit", choices=["item", "document", "page"], default="page")
    fuse.add_argument("--top-k", type=int, default=10)
    fuse.add_argument("--rank-constant", type=float, default=60)
    fuse.add_argument("--overwrite", action="store_true")
    compare = commands.add_parser("compare-progressive")
    compare.add_argument("--adaptive", required=True)
    compare.add_argument("--fixed128", required=True)
    compare.add_argument("--qrels", required=True)
    compare.add_argument("--output", required=True)
    compare.add_argument("--unit", choices=["item", "document", "page"], default="page")
    compare.add_argument("--top-k", type=int, default=10)
    doctor = commands.add_parser("doctor")
    doctor.add_argument("--config", required=True)
    doctor.add_argument("--gpu", action="store_true")
    doctor.add_argument("--deep", action="store_true")
    demo = commands.add_parser("demo")
    demo.add_argument("--config", required=True)
    demo.add_argument("--host", default="127.0.0.1")
    demo.add_argument("--port", type=int, default=8765)
    demo.add_argument("--qwen-key-file")
    demo.add_argument("--qwen-base-url")
    serve = commands.add_parser("serve")
    serve.add_argument("--config", required=True)
    for command in [search, refresh, evaluate]:
        command.add_argument("--device", default="cpu")
        command.add_argument("--model", choices=["colbert", "colpali", "colqwen2"])
        command.add_argument("--model-path")
        command.add_argument("--revision")
        command.add_argument("--source-root")
    for command in [compress, refresh]:
        command.add_argument("--method", choices=METHODS, default="full")
        command.add_argument("--max-vectors", type=int, default=64)
        command.add_argument(
            "--prompt-policy", choices=["include", "preserve"], default="include"
        )
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.command == "demo":
            import os

            from .demo import serve as serve_demo

            if args.qwen_key_file:
                key_path = Path(args.qwen_key_file).expanduser().resolve()
                if os.name == "posix" and key_path.stat().st_mode & 0o077:
                    raise ValueError(
                        f"Credential file must be owner-only (chmod 600): {key_path}"
                    )
                os.environ["AUTORAG_QWEN_API_KEY"] = key_path.read_text().strip()
            if args.qwen_base_url:
                os.environ["AUTORAG_QWEN_BASE_URL"] = args.qwen_base_url
            serve_demo(args.config, host=args.host, port=args.port)
            return 0
        if args.command == "serve":
            from .rpc import serve
            from .runtime import RetrievalRuntime

            path = Path(args.config).expanduser().resolve()
            runtime = RetrievalRuntime(
                json.loads(path.read_text()), base_path=path.parent
            )
            serve(runtime)
            return 0
        with redirect_stdout(sys.stderr):
            result = {
                "inspect": _inspect,
                "search": _search,
                "compress": _compress,
                "refresh": _refresh,
                "evaluate": _evaluate,
                "fuse": _fuse,
                "doctor": _doctor,
                "compare-progressive": _compare_progressive,
            }[args.command](args)
        _emit(result)
        return (
            1
            if (args.command == "evaluate" and result["errors"])
            or (args.command == "doctor" and not result["ok"])
            else 0
        )
    except Exception as error:
        _emit(
            {"error": {"type": type(error).__name__, "message": str(error)}}, sys.stderr
        )
        return 1
