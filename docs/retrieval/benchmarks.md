---
title: "Benchmarks"
description: "Verified evaluation results for AutoRAG Learning-to-Rank (LTR), Zero-Reembed Query-LoRA (ht-mem), and HippoCamp end-to-end retrieval."
---

# Benchmarks

This page records the full benchmark methodology, dataset splits, and verified results referenced from the AutoRAG README for **in-process Learning-to-Rank (`autorag ltr`)**, **Zero-Reembed Query-LoRA (`autorag htmem`)**, and **HippoCamp** end-to-end local retrieval.

## 1. Learning-to-Rank (`autorag ltr`, WASM XGBoost)

Evaluated end-to-end across **3 real-file RAG benchmarks** (`3,835` live AutoRAG agent queries: `2,835` training-log runs + `1,467` held-out paired A/B test queries) using strict zero-leakage protocol:

- Every evaluation query runs in an isolated fresh memory directory (zero cross-query retrieval memory leak).
- LTR models train strictly on `ranking.db` collected from disjoint train splits (`5`-seed WASM XGBoost ensemble in `src/ltr/wasm-trainer.ts`).
- Statistical significance uses paired bootstrap resampling (`5,000` samples).

### Salesforce HERB (8 unseen enterprise products, `n=418` held-out queries)

1,361 real materialized files across Slack channels, internal docs, meeting transcripts, GitHub PRs, shared URLs, and directories (`22` train products / `1,096` queries → `8` completely unseen test products / `418` queries; `0` product overlap, `0` gold-file overlap). Model trained in **5.92 seconds** in-process via WebAssembly.

| Stack | Metric | Baseline (LTR Off) | + AutoRAG LTR (On) | Delta | Relative | p-value |
|---|---|---:|---:|---:|---:|---:|
| **Isolated (`MinSync+Rerank`)** | Content Synthesis Accuracy (Likert 0–100, `n=66`) | 22.98 | **30.36** | +7.38 pts | **+32.11%** | **0.0272** |
| | HERB Official Macro-Avg (`n=418`) | 37.63 | **40.92** | +3.29 pts | **+8.74%** | 0.1536 |
| | Same-Pool Chunk `nDCG@10` | 0.4640 | **0.4779** | +0.0139 | **+3.00%** | **0.0048** |
| | False Abstentions (`cited=0`) | 66 / 211 | **57 / 211** | -9 | **-13.64%** | — |
| **Full Local Stack** | E2E Chunk `nDCG@10` | 0.4618 | **0.4800** | +0.0182 | **+3.94%** | **0.0016** |
| | E2E Chunk `Recall@10` | 0.4332 | **0.4542** | +0.0210 | **+4.85%** | **0.0172** |
| | Cited / Supported `nDCG@10` | 0.6200 | **0.6517** | +0.0317 | **+5.11%** | **<0.0001** |
| | Content Synthesis Accuracy (`n=66`) | 24.71 | **30.17** | +5.45 pts | **+22.06%** | 0.1360 |
| | Cited `F1` | 0.338 | **0.368** | +0.029 | **+8.6%** | 0.08–0.10 |
| | False Abstentions (`cited=0`) | 62 / 211 | **52 / 211** | -10 | **-16.13%** | — |

### MultiHop-RAG (`609` news files, `n=300` held-out queries)

Trained on `1,000` disjoint train queries (`867` usable runs); passed AutoRAG's strict holdout gate (`MRR 0.912 → 0.938`, `+2.63pp`).

| Metric | Baseline (LTR Off) | + AutoRAG LTR (On) | Delta | Relative |
|---|---:|---:|---:|---:|
| Temporal Query Accuracy (`n=69`) | 55.07% | **62.32%** | +7.25 pp | **+13.16%** |
| Overall Answer Accuracy (`n=300`) | 74.67% | **76.67%** | +2.00 pp | +2.68% |
| Non-Null Answer Accuracy (`n=265`) | 72.08% | **74.34%** | +2.26 pp | +3.14% |
| Cited `F1` | 76.83% | **78.47%** | +1.64 pp | +2.13% |
| Chunk `nDCG@10` | 77.97 | **78.40** | +0.43 pp | +0.56% |

### ViDoRe V3 (5 English raw-PDF domains, `101` PDFs / `12,969` pages, `n=749` held-out queries)

Stratified 50/50 split (`739` train logged / `714` usable runs). On saturated PDF retrieval where the baseline reranker already hits `0.9526` internal MRR, AutoRAG's holdout gate (`holdoutPasses`) correctly rejects noisy models while unified 5-domain training still lifts Recall@10 (`67.47 → 67.92`), Cited Page F1 (`40.20 → 41.00`), and Answer Accuracy (`65.82% → 66.62%`, HR domain `61.88% → 66.88%`).

## 2. Zero-Reembed Query-LoRA (`autorag htmem`)

Powered by the open-source [`ht-mem`](https://github.com/vkehfdl1/ht-mem) runtime and trainer. Document embeddings in MinSync LanceDB remain **100% frozen** (`0s` corpus re-embedding); only the lightweight query-side adapter is trained from logged search supervision under strict zero-leakage splits.

### Dense `nDCG@10` vs Frozen Embeddings (`0s` document re-embedding)

| Benchmark | Corpus Size | Frozen Dense | Zero-Reembed Adapted (`0s`) | Absolute Gain | Relative | Full Raw Evidence |
|---|---:|---:|---:|---:|---:|---|
| **HERB 3B** (`bge-small`, 3-seed) | 38.5k docs | 0.1541 | **0.3885** | +23.44 pp | **2.52× (+152%)** | [Track 19 Unified Report](https://github.com/vkehfdl1/ht-mem/blob/main/docs/TRACK19_UNIFIED_V5_BENCHMARK.md) |
| **MultiHop-RAG** (`bge-small`, 3-seed) | 609 docs | 0.6292 | **0.8720** | +24.28 pp | **+38.6%** | [Track 19 Unified Report](https://github.com/vkehfdl1/ht-mem/blob/main/docs/TRACK19_UNIFIED_V5_BENCHMARK.md) |
| **HERB 3A** (unseen products, 3-seed) | 38.5k docs | 0.1314 | **0.2657** | +13.43 pp | **2.02× (+102%)** | [Track 19 Unified Report](https://github.com/vkehfdl1/ht-mem/blob/main/docs/TRACK19_UNIFIED_V5_BENCHMARK.md) |
| **LegalBench-RAG** (`EG2`, matched LoRA) | 18.3k docs | 0.4328 | **0.6162** | +18.34 pp | **+42.4%** | [Track 11 Domain Benchmarks](https://github.com/vkehfdl1/ht-mem/blob/main/docs/TRACK11_DOMAIN_BENCHMARKS.md) |
| **HippoCamp** (`bge-small`, 3-seed) | 1.5k chunks | 0.5598 | **0.6352** *(Dual: 0.6883)* | +7.54 pp | +13.5% | [Track 19 Unified Report](https://github.com/vkehfdl1/ht-mem/blob/main/docs/TRACK19_UNIFIED_V5_BENCHMARK.md) |

Across the 4 unified suites (`MultiHop`, `HippoCamp`, `HERB 3A`, `HERB 3B`), zero-reembed adaptation (`0.5404` 4-suite mean pure / `0.5641` dual) outperforms full-corpus re-embedded 12-layer `Sym-LoRA` (`0.5147`) on 3/4 suites in pure-dense mode and 4/4 suites in dual mode with **zero document re-embedding**.

### Why Dual-Space / Index-Cluster Negative Mining Matters (Track 27–30, HERB 3A, 5-seed)

Standard query-space hard negative mining (`nv_margin`) collapses under domain shift because misaligned frozen queries surface false negatives. Reusing frozen index clusters (`plain_kmeans` / `mix_4qhard_4kmeans`) lifts plain `Query-LoRA` (`332K` params) by **`+9.71 pp`** over standard `nv_margin` (`0.3972 → 0.4943` nDCG@10, [SIGIR Synthesis](https://github.com/vkehfdl1/ht-mem/blob/main/docs/FINAL_CONCLUSION_SIGIR.md)).

## 3. HippoCamp End-to-End Local File Benchmark

Evaluated on **42.4 GB** of real local files across `.pdf`, `.docx`, `.pptx`, `.xlsx`, `.mp3`, and `.mp4`. Every system ran on the same LLM (`qwen4-35b`) with `$0` local indexing for AutoRAG.

| System | Median Latency (P50) | Tail Latency (P90) | Total Cost | Overall Accuracy |
|---|---:|---:|---:|---:|
| **AutoRAG** | **18.8s** (`3.6×` faster) | **71s** (`6.2×` faster) | **$1.36** (`2.2×` cheaper) | **82.6%** |
| **Claude Code** | 67.2s | 7.4m | $3.04 | 80.6% |
| **PageIndex** | 18.5s | 51.7s | $5.91 | 52.7% |
| **RAG-Anything** | 15.7s | 25.9s | $0.60 | 46.0% |

## Related pages

- [Learning to rank](learning-to-rank.md) for the local ranking log, WASM XGBoost trainer, and holdout gate.
- [Query-LoRA adaptation](query-lora.md) for zero-reembed `autorag htmem` setup and CLI usage.
