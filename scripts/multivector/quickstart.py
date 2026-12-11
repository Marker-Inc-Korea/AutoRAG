import argparse
import json
import time
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path")
    parser.add_argument("--revision")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="runs/quickstart-demo")
    parser.add_argument("--sample-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.sample_only and not args.model_path:
        parser.error("--model-path is required unless --sample-only is selected")
    from multivector.sample import create_sample_pdf

    destination = Path(args.output).expanduser().resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(
            f"Choose a new quickstart output directory: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    sample = create_sample_pdf(destination / "northstar-report.pdf")
    if args.sample_only:
        print(json.dumps(sample, indent=2))
        return 0
    from multivector.compression import compress_document
    from multivector.encoders import ModelEncoder
    from multivector.ingest import collect_source_records, refresh_records
    from multivector.retrieval import MaxSimIndex
    from multivector.store import EmbeddingStore, write_store

    revision = args.revision
    encoder = ModelEncoder(
        "colqwen2", args.model_path, device=args.device, revision=revision
    )
    started = time.perf_counter()
    records, coverage = collect_source_records(
        [sample["path"]], "colqwen2", destination / "rendered"
    )
    refresh = refresh_records(
        records,
        destination / "full",
        encoder,
        coverage=coverage,
        source_root=destination,
        batch_size=1,
    )
    full = EmbeddingStore(destination / "full")
    query = encoder.encode_queries([sample["question"]])[0]
    result = {**sample, "device": args.device, "refresh": refresh, "results": {}}
    for method in ("full", "cosine", "clustering"):
        store = full
        if method != "full":
            arrays = [
                compress_document(full.vectors(index), method, 128)
                for index in range(len(full))
            ]
            write_store(
                destination / method,
                full.records,
                arrays,
                {
                    **full.metadata,
                    "compression": {
                        "enabled": True,
                        "method": method,
                        "max_vectors": 128,
                        "prompt_policy": "include",
                    },
                },
            )
            store = EmbeddingStore(destination / method)
        hits = MaxSimIndex(store, device=args.device, source_root=destination).search(
            query, top_k=2, unit="page", model="colqwen2", revision=revision
        )
        for hit in hits:
            if hit["source"] != sample["path"] or hit["metadata"]["pageStart"] not in (
                1,
                2,
            ):
                raise AssertionError(
                    "Quickstart result lost original PDF/page identity"
                )
        rank = next(
            (
                index + 1
                for index, hit in enumerate(hits)
                if hit["metadata"]["pageStart"] == sample["expected_page"]
            ),
            None,
        )
        result["results"][method] = {
            "expected_page_rank": rank,
            "index_bytes": store.size_bytes,
            "hits": hits,
        }
    model_path = str(Path(args.model_path).expanduser().resolve())
    config = {
        "source_root": ".",
        "device": args.device,
        "unit": "page",
        "models": {"colqwen2": {"path": model_path, "revision": revision}},
        "indexes": [
            {"name": method, "model": "colqwen2", "path": method}
            for method in ("full", "cosine", "clustering")
        ],
        "demo": {
            "data_dir": "demo-data",
            "datasets": [
                {
                    "id": "sample",
                    "label": "Northstar · 샘플 PDF 2페이지",
                    "index_names": ["full", "cosine", "clustering"],
                }
            ],
            "examples_path": "examples.json",
        },
        "answer": {"enabled": False},
    }
    (destination / "demo-config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n"
    )
    expected_ids = [
        row["page_id"] for row in full.records if row.get("page_number_1based") == 2
    ]
    (destination / "examples.json").write_text(
        json.dumps(
            {
                "examples": [
                    {
                        "id": "funding",
                        "query": sample["question"],
                        "label": "표: 가장 큰 지원금",
                        "dataset": "sample",
                        "relevant_page_ids": expected_ids,
                    }
                ]
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    result["demo_config"] = str(destination / "demo-config.json")
    result["elapsed_seconds"] = time.perf_counter() - started
    (destination / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "output": str(destination),
                "question": sample["question"],
                "expected_page": 2,
                "ranks": {
                    method: value["expected_page_rank"]
                    for method, value in result["results"].items()
                },
                "elapsed_seconds": result["elapsed_seconds"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
