<p align="center">
  <strong>English</strong> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <img src="assets/autorag-agent-social-preview.png" alt="AutoRAG — Give your AI agent eyes for your files, emails & chats" width="100%" />
</p>

<p align="center">
  <strong>Local RAG that overfits to your files, emails &amp; chats via on-device small-model fine-tuning.</strong><br/>
  Search PDFs, Office/HWP, audio, Gmail, Slack, Discord &amp; coding sessions standalone or plugged into <strong>Claude Code, Claude Duet, OpenCode, Codex, Cursor, Gemini CLI, Hermes</strong>, and any MCP client.
</p>

<p align="center">
  <a href="https://www.npmjs.com/package/@autorag/librarian"><img src="https://img.shields.io/npm/v/@autorag/librarian.svg?style=flat-square&color=111216&labelColor=F3EB71" alt="npm version" /></a>
  <a href="https://github.com/Marker-Inc-Korea/AutoRAG/stargazers"><img src="https://img.shields.io/github/stars/Marker-Inc-Korea/AutoRAG?style=flat-square&logo=github&color=111216&labelColor=F3EB71" alt="GitHub stars" /></a>
  <a href="https://github.com/Marker-Inc-Korea/AutoRAG/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Marker-Inc-Korea/AutoRAG/ci.yml?branch=main&label=CI&style=flat-square&color=111216" alt="CI Status" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-111216.svg?style=flat-square" alt="License: Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/platforms-macOS%20%7C%20Linux%20%7C%20Windows-111216.svg?style=flat-square" alt="Platforms: macOS | Linux | Windows" />
  <a href="https://autorag-docs.nomadamas.org"><img src="https://img.shields.io/badge/docs-autorag--docs.nomadamas.org-111216.svg?style=flat-square" alt="Documentation" /></a>
  <a href="https://discord.gg/P4DYXfmSAs"><img src="https://img.shields.io/badge/Discord-AutoRAG-111216.svg?style=flat-square&logo=discord&logoColor=white" alt="AutoRAG Discord" /></a>
  <a href="https://www.reddit.com/r/autorag"><img src="https://img.shields.io/badge/Reddit-r%2Fautorag-111216.svg?style=flat-square&logo=reddit&logoColor=white" alt="r/autorag Subreddit" /></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> &nbsp;·&nbsp;
  <a href="#corpus-overfitting">Self-Adapting RAG</a> &nbsp;·&nbsp;
  <a href="#finetuning-benchmark">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#why-autorag">Why AutoRAG</a> &nbsp;·&nbsp;
  <a href="#under-the-hood">Under the Hood</a> &nbsp;·&nbsp;
  <a href="#desktop-app-dazzi">Desktop App (Dazzi)</a> &nbsp;·&nbsp;
  <a href="legacy/README.md">Legacy v1</a>
</p>

---

## Overview

Most local search and "second-brain" tools treat every user's laptop the same: one frozen generic embedding model and one hand-tuned ranking formula that never learns from how you work. Meanwhile, coding agents brute-force binary folders with `ls` and `grep`, burning time and tokens.

**AutoRAG is self-evolving RAG built to intentionally overfit retrieval to *your* documents and *your* queries.** As you search across PDFs, Office/HWP docs, audio, video, emails, chats, and coding sessions, it learns from your own usage and fine-tunes lightweight models directly on your machine — so retrieval keeps getting sharper on your terms, files, and habits over time.

### What It Sees

<p align="center">
  <img src="assets/autorag-agent-datasources.png" alt="Searches everywhere your work lives, in place: PDF & Office, Audio & Video, Gmail & Mail, Google Drive, iCloud Drive, Dropbox, Slack, Discord, Telegram, WhatsApp, KakaoTalk, Teams & iMessage, Coding Sessions, Notion, Obsidian, GitHub, Browser, RSS & Notes" width="100%" />
</p>

| Category | Supported Formats &amp; Sources |
|---|---|
| **Documents** | `.pdf`, `.docx`, `.hwp`, `.hwpx` |
| **Spreadsheets &amp; Presentations** | `.xlsx`, `.xlsm`, `.xlsb`, `.xls`, `.ods`, `.csv`, `.tsv`, `.pptx`, `.eml` |
| **Text, Code &amp; Images** | `.md`, `.txt`, source code, `.png`, `.jpg`, `.webp` |
| **Audio &amp; Video** | `.mp3`, `.m4a`, `.wav`, `.flac`, `.ogg`, `.mp4`, `.mov`, `.mkv`, `.webm` |
| **Mail &amp; Cloud Drives** | Gmail / IMAP mail, Google Drive, iCloud Drive, Dropbox |
| **Messengers** | Slack, Discord, Teams, Telegram, WhatsApp, KakaoTalk *(macOS)*, iMessage *(macOS)*, Lark / Feishu |
| **Knowledge &amp; Coding Sessions** | Notion, Obsidian, Apple Notes *(macOS)*, GitHub / Gists, Browser history, RSS, Claude Code &amp; Codex session history (via [`wombat`](docs/datasources/wombat.md)) |

See [datasource setup](docs/datasources/overview.md) for per-source configuration and macOS Finder tag tools.

---

<a id="corpus-overfitting"></a>
## Built to Overfit Your Corpus

In general ML, overfitting is a bug. For personal and team document search, **overfitting to your own corpus is the goal**: you don't want an average retriever across the open web — you want one specialized to your project codenames, contract templates, internal acronyms, and recurring questions.

<p align="center">
  <img src="assets/autorag-self-adapting-architecture.png" alt="How AutoRAG overfits to your data: everyday searches feed a private local SQLite signal log, which trains in-process WASM XGBoost Learning-to-Rank and zero-reembed Query-LoRA adapters on-device, looping sharper retrieval back into every search." width="100%" />
</p>

```bash
# Train an in-process WASM XGBoost LTR ranker from your search log & enable automatic retraining
autorag ltr train
autorag ltr enable && autorag ltr auto-train on

# Opt-in: fine-tune a zero-reembed Query-LoRA adapter over frozen MinSync document vectors
autorag htmem train --enable
```

Deep dives: [Learning to Rank](docs/retrieval/learning-to-rank.md) · [Query-LoRA Adaptation](docs/retrieval/query-lora.md) · [Retrieval Memory](docs/retrieval/memory.md)

---

<a id="finetuning-benchmark"></a>
## Fine-Tuning Benchmark

<p align="center">
  <a href="docs/retrieval/benchmarks.md"><img src="assets/autorag-benchmark-adaptation.png" alt="AutoRAG small-model fine-tuning benchmark: Learning-to-Rank lifts HERB synthesis accuracy +32.1% (23.0 to 30.4) and MultiHop-RAG temporal accuracy +13.2% (55.1% to 62.3%); Zero-Reembed Query-LoRA lifts dense nDCG@10 2.5x on HERB 3B (0.154 to 0.389) and +38.6% on MultiHop-RAG (0.629 to 0.872) with 0s document re-embedding." width="100%" /></a>
</p>

Evaluated under strict zero-leakage train/test splits — **5.9s** in-process WASM LTR training and **0s** document re-embedding for Query-LoRA. [**Full benchmark tables, p-values &amp; raw results →**](docs/retrieval/benchmarks.md)

---

<a id="hippocamp-benchmark"></a>
## Benchmark Results

Evaluated on the **HippoCamp benchmark** (**42.4 GB** of real local files across `.pdf`, `.docx`, `.pptx`, `.xlsx`, `.mp3`, `.mp4`). Every system ran on the same LLM (`qwen4-35b`) with `$0` local indexing for AutoRAG.

<p align="center">
  <img src="assets/autorag-benchmark-speed-cost.png" alt="HippoCamp speed and cost: AutoRAG 18.8s median latency (3.6x faster) and $1.36 total cost (2.2x cheaper) vs Claude Code 67.2s and $3.04" width="100%" />
</p>

<p align="center">
  <img src="assets/autorag-benchmark-accuracy.png" alt="HippoCamp overall accuracy: AutoRAG 82.6%, Claude Code 80.6%, PageIndex 52.7%, RAG-Anything 46.0%" width="100%" />
</p>

| System | Median Latency | Tail Latency (P90) | Total Cost | Accuracy |
|---|---:|---:|---:|---:|
| **AutoRAG** | **18.8s** (`3.6×` faster) | **71s** (`6.2×` faster) | **\$1.36** (`2.2×` cheaper) | **82.6%** |
| **Claude Code** | 67.2s | 7.4m | \$3.04 | 80.6% |
| **PageIndex** | 18.5s | 51.7s | \$5.91 | 52.7% |
| **RAG-Anything** | 15.7s | 25.9s | \$0.60 | 46.0% |

---

<a id="quick-start"></a>
## Quick Start

Works on **macOS, Linux, and Windows** (`>= 8 GB RAM`, Node `>= 24` or Bun `>= 1.2`). **No Docker. No cloud upload.** Runs fully local with Ollama / llama.cpp or with your own API key.

### 1. Plug into almost any AI agent (1 prompt)

Works with **Claude Code, Claude Duet, OpenCode, Codex, Cursor, Gemini CLI, Hermes**, and any MCP-compatible client. Paste this prompt into your agent — it reads [`skills/autorag-lite-setup/SKILL.md`](skills/autorag-lite-setup/SKILL.md), indexes the folders you approve, and registers the **AutoRAG Lite MCP server**:

```text
Install and register the AutoRAG Lite MCP server for this agent by following
https://raw.githubusercontent.com/Marker-Inc-Korea/AutoRAG/main/skills/autorag-lite-setup/SKILL.md
Ask me which folders to index, build the index, then verify with a real search.
Never move, rename, edit, or delete my documents.
```

<details>
<summary>Want the full autonomous librarian agent instead?</summary>

**Full librarian setup** ([`autorag-setup`](skills/autorag-setup/SKILL.md)):

```text
Install and configure AutoRAG Agent on this computer by following
https://raw.githubusercontent.com/Marker-Inc-Korea/AutoRAG/main/skills/autorag-setup/SKILL.md
Ask me which folders to index and how to sign in to a model before you change anything.
When it is set up, run a test search and show me the result.
Never move, rename, edit, or delete my documents while setting up.
```

</details>

### 2. Run standalone from the terminal

```bash
bun install -g @autorag/librarian   # or: npm install -g @autorag/librarian

# Configure existing folders in place (no Docker, $0 local embeddings)
autorag lite init --search-paths "$HOME/Documents" --workspace "$HOME/.autorag/workspace"

# Works right away — launch TUI / CLI / MCP immediately, or build full hybrid indexes in parallel
autorag tui
autorag-mcp

# Build/refresh hybrid indexes (progressive Stage 1 BM25 -> Stage 2 SPLADE + local vectors)
autorag refresh --background-upgrade --json
autorag lite retrieve "refund approval policy" --top-k 5 --json
```

---

## Why AutoRAG?

| What people try today | What breaks on real files, emails &amp; chats |
|---|---|
| **`ripgrep`** (`rg`) | Blazing fast on code and plain text — cannot search inside `.docx`, `.pptx`, `.pdf`, `.xlsx`, `.hwp`, audio, video, email, chats, or by semantic meaning. |
| **`Claude Code` / `OpenCode`** | Built for codebases — brute-forcing large binary/Office/audio folders is slow and expensive (**3.6× slower** and **2.2× costlier** on HippoCamp). |
| **`MarkItDown` + `Whisper`** | Great one-off converters — no incremental sync, no hybrid search index, no reranking, no duplicate/latest-version awareness, no federated mail/chat search. |
| **`RAGFlow` / `AnythingLLM` / Second-brain apps** | Heavy Docker stacks or separate vaults you have to migrate into — and they rely on static, generic embeddings/rankers that never adapt to your own corpus or query patterns. |
| **AutoRAG** | **One install, in place, zero Docker — and self-adapting.** Pre-parses Office/PDF/HWP/audio/video/mail/chats into local mirrors, runs `$0` hybrid RAG + mirror `grep`, and **fine-tunes small local models (WASM XGBoost LTR + zero-reembed Query-LoRA)** to overfit search to your documents — **3.6× faster and 2.2× cheaper than Claude Code**. |

---

## Under the Hood

Most RAG stacks ship a naive `split → embed → top-k` loop inside 6 Docker containers. Most coding agents brute-force directories with `ls` and `grep`. AutoRAG combines **battle-tested local retrieval engineering** with an agent loop built for real personal and enterprise corpora:

1. **Zero migration, zero Docker.** Indexes stay beside each source — local folders, synced cloud drives, email ([`mailcrawl`](docs/datasources/mailcrawl.md)), Slack, Teams, Discord, Telegram, WhatsApp, iMessage, KakaoTalk, Notion, Obsidian, GitHub, and coding-agent sessions ([`wombat`](docs/datasources/wombat.md)). No central ETL pipeline, no Postgres/Redis containers.
2. **Pre-parsed mirrors + `grep` + `$0` hybrid retrieval.** Documents (`.pdf`, `.docx`, `.pptx`, `.xlsx`, `.hwp`/`.hwpx` via [`kordoc`](https://github.com/chrisryugj/kordoc)) and media (audio/video time windows) are incrementally indexed by [MinSync](https://github.com/Marker-Inc-Korea/minsync) + [im-not-llm](https://github.com/NomaDamas/im-not-llm). The agent combines **SPLADE sparse retrieval**, **local `EmbeddingGemma 2` vectors**, **reranking**, **instant filename prefetch** ([`lightfind`](https://github.com/NomaDamas/lightfind)), and **transparent `grep` over parsed mirrors**.
3. **Corpus-overfitted small-model fine-tuning (`LTR` + `Query-LoRA`).** Every search logs candidate pools, channel ranks, exposure positions, and verified citation support into local SQLite (`ranking.db`). AutoRAG trains an in-process WASM `XGBoost rank:ndcg` ranker with a 95% bootstrap CI holdout gate and optional background auto-retraining ([LTR docs](docs/retrieval/learning-to-rank.md)), and supports opt-in **zero-reembed Query-LoRA** adaptation (`autorag htmem`) over frozen MinSync vectors with automatic validation rollback ([Query-LoRA docs](docs/retrieval/query-lora.md)).
4. **Latest-version & duplicate awareness ([`dupey`](https://github.com/NomaDamas/dupey)).** Collapses `proposal-final`, `proposal-v3`, and `proposal (1)` so your agent surfaces the actual latest revision instead of citing a stale copy.
5. **Fast two-phase verified answers in an OS kernel read-only sandbox.** Streams an initial answer quickly, verifies claims in place against `EvidenceLedger`, and runs inside OS sandboxes (`sandbox-exec` on macOS, `bwrap` on Linux, Win32 Low Integrity on Windows) with writes disabled by default. Connect Ollama / llama.cpp for 100% offline execution, or BYOK with any provider.

---

## Desktop App (Dazzi)

[**Dazzi**](https://dazziapp.com) is the official **Mac Finder alternative** (Apple Silicon, macOS 13+) and **Windows File Explorer alternative** (64-bit) built on the Apache-2.0 engine in this repository — combining tabbed/split-pane folder browsing with on-device hybrid semantic search across files, mail, Slack, Discord, and Obsidian.

<p align="center">
  <a href="https://dazziapp.com"><img src="assets/app/hero.webp" alt="Dazzi desktop app: folders on the left, AutoRAG cited conversation on the right" width="100%" /></a>
</p>

- **Tabbed &amp; split-pane file manager + local AI search** — browse folders natively alongside citation-backed Q&amp;A over PDFs, Office docs, mail, and chats in an OS kernel read-only sandbox by default.
- **Instant Quick Look** — press Space to preview PDF, Office, HWP, audio, video, Markdown, and code natively.
- **Exact &amp; near-duplicate document stacking (`dupey`)** — automatically collapses `final_v2` / `final_v3` drafts into one row, highlights the latest version, and summarizes diffs. [**Download Dazzi →**](https://dazziapp.com/download/) · [**Technical Fact Sheet**](https://dazziapp.com/facts/)

---

## One Engine, Every Surface

| Surface | Use it for | Start here |
|---|---|---|
| **MCP Server** | Give Claude Code, Claude Duet, OpenCode, Codex, Cursor, Gemini CLI &amp; Hermes eyes on your files, emails &amp; chats | [`autorag-mcp`](docs/agents/mcp-server.md) · [Glama directory](https://glama.ai/mcp/servers/Marker-Inc-Korea/AutoRAG) |
| **CLI &amp; Lite** | Scripts, indexing, retrieval, duplicate scans, LTR &amp; Query-LoRA fine-tuning | [CLI Reference](docs/reference/cli.md) |
| **Terminal UI** | Interactive, steerable search with numbered sources in your terminal | [`autorag tui`](docs/agents/librarian.md) |
| **TypeScript SDK** | Embed the librarian or custom `RetrievalMethod`s in your app | [TypeScript API](docs/reference/typescript-api.md) |
| **Messengers** | Ask your computer from Telegram, Discord, or WhatsApp | [Messenger Bridges](docs/agents/messengers.md) |
| **Desktop App** | Native AI file manager for macOS &amp; Windows | [**dazziapp.com**](https://dazziapp.com) |

[![Marker-Inc-Korea/AutoRAG MCP server](https://glama.ai/mcp/servers/Marker-Inc-Korea/AutoRAG/badges/score.svg)](https://glama.ai/mcp/servers/Marker-Inc-Korea/AutoRAG)

---

### Starred by builders from

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/stargazers/stargazer-affiliations.png" />
    <img src="assets/stargazers/stargazer-affiliations.gif" width="840" alt="Selected companies and universities from self-reported AutoRAG stargazer affiliations on GitHub. Stars are personal." />
  </picture>
</p>

> [!NOTE]
> **Looking for the original Python AutoRAG (RAG AutoML / pipeline optimization tool)?**
> It lives in [`legacy/`](legacy/) and remains maintained (`pip install AutoRAG`, bug fixes, and PyPI releases). See [`legacy/README.md`](legacy/README.md).

## Docs & Community

- **Architecture & RAG:** [how it works](docs/contributing/architecture.md) · [indexing](docs/indexing/overview.md) · [retrieval methods](docs/retrieval/overview.md) · [Jev decisions](docs/retrieval/jev.md) · [retrieval memory](docs/retrieval/memory.md) · [learning to rank](docs/retrieval/learning-to-rank.md) · [Query-LoRA adaptation](docs/retrieval/query-lora.md) · [benchmarks](docs/retrieval/benchmarks.md) · [permissions](docs/agents/permissions.md)
- **Reference:** [installation](docs/guide/installation.md) · [CLI](docs/reference/cli.md) · [configuration](docs/reference/configuration.md) · [MCP & Lite](docs/agents/mcp-server.md) · [datasources](docs/datasources/overview.md) · [models](docs/guide/models.md) · [troubleshooting](docs/guide/troubleshooting.md)
- **Contributing & Security:** [CONTRIBUTING.md](CONTRIBUTING.md) · [MAINTAINERS](MAINTAINERS) · [AI_POLICY.md](AI_POLICY.md) · [SECURITY.md](SECURITY.md) · [SBOM & supply chain](docs/contributing/supply-chain.md) · [Discussions](https://github.com/Marker-Inc-Korea/AutoRAG/discussions) · [Discord](https://discord.gg/P4DYXfmSAs) · [r/autorag (Reddit)](https://www.reddit.com/r/autorag)

Built on [Pi](https://github.com/earendil-works/pi-mono), [MinSync](https://github.com/Marker-Inc-Korea/minsync), [im-not-llm](https://github.com/NomaDamas/im-not-llm), [lightfind](https://github.com/NomaDamas/lightfind), [dupey](https://github.com/NomaDamas/dupey), [kordoc](https://github.com/chrisryugj/kordoc), and more ([notices](docs/contributing/supply-chain.md#licenses-and-notices)).

## License

AutoRAG Agent is [Apache-2.0](LICENSE); legacy `legacy/` is [Apache-2.0](legacy/LICENSE). Third-party notices: [`NOTICE`](NOTICE).
