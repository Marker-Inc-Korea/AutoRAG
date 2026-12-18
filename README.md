<p align="center">
  <img src="assets/autorag-agent-social-preview.png" alt="AutoRAG — Give your AI agent eyes for your files, emails & chats" width="100%" />
</p>

<p align="center">
  <strong>Search PDFs, PPTs, Word, audio, Gmail, Slack, Discord, coding sessions, etc. — locally, no Docker.</strong><br/>
  No data migration · <code>$0</code> local embeddings · <strong>3.6× faster, 2.3× cheaper, and more accurate than Claude Code.</strong><br/>
  Run standalone or plug straight into <strong>Claude Code, OpenCode, Codex, Cursor &amp; Hermes</strong>.
</p>

<p align="center">
  <a href="https://www.npmjs.com/package/@autorag/librarian"><img src="https://img.shields.io/npm/v/@autorag/librarian.svg?style=flat-square&color=111216&labelColor=F3EB71" alt="npm version" /></a>
  <a href="https://github.com/Marker-Inc-Korea/AutoRAG/stargazers"><img src="https://img.shields.io/github/stars/Marker-Inc-Korea/AutoRAG?style=flat-square&logo=github&color=111216&labelColor=F3EB71" alt="GitHub stars" /></a>
  <a href="https://github.com/Marker-Inc-Korea/AutoRAG/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Marker-Inc-Korea/AutoRAG/ci.yml?branch=main&label=CI&style=flat-square&color=111216" alt="CI Status" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-111216.svg?style=flat-square" alt="License: Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/platforms-macOS%20%7C%20Linux%20%7C%20Windows-111216.svg?style=flat-square" alt="Platforms: macOS | Linux | Windows" />
  <a href="https://autorag-docs.nomadamas.org"><img src="https://img.shields.io/badge/docs-autorag--docs.nomadamas.org-111216.svg?style=flat-square" alt="Documentation" /></a>
</p>

<p align="center">
  <a href="#what-your-agent-can-suddenly-find">What It Sees</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#hippocamp-benchmark">Benchmark (82.6%)</a> &nbsp;·&nbsp;
  <a href="#why-autorag">Why AutoRAG</a> &nbsp;·&nbsp;
  <a href="#under-the-hood">Under the Hood</a> &nbsp;·&nbsp;
  <a href="#desktop-app-dazzi">Desktop App (Dazzi)</a> &nbsp;·&nbsp;
  <a href="legacy/README.md">Legacy v1</a>
</p>

---

## What Your Agent Can Suddenly Find

Coding agents already see your codebase. Web search sees the public internet. **AutoRAG gives your AI agent eyes for everything else you own** — without uploading a single byte or spinning up Docker.

- **Documents & latest versions:** *"What changed in the refund clause between `proposal_v2.docx` and the final PDF?"* → collapses duplicate drafts via [`dupey`](https://github.com/NomaDamas/dupey) and cites the actual latest revision.
- **Files + email + chat together:** *"Find the Q3 pricing slide and the Slack or email thread where we approved the discount."* → cross-searches local PPTs, Gmail, and Slack in one query.
- **Audio & video:** *"Jump to where they talked about enterprise security in `customer-call.mp3`."* → local multimodal time-window search (`EmbeddingGemma 2`).
- **Past coding sessions + Discord:** *"What did my Claude Code session last Tuesday change in auth, and did anyone flag it on Discord?"* → indexes agent history ([`wombat`](docs/datasources/wombat.md)) alongside Discord.

### What It Sees

| Source | Formats & Platforms | How It Runs |
|---|---|---|
| **Documents & Office** | `.pdf`, `.docx`, `.pptx`, `.xlsx`, `.hwp`/`.hwpx`, `.eml`, `.md`, code, images | Pre-parsed mirrors (`kordoc` + SheetJS + opt-in local OCR), zero file moves |
| **Audio & Video** | `.mp3`, `.m4a`, `.wav`, `.flac`, `.ogg`, `.mp4`, `.mov`, `.mkv`, `.webm` | Multimodal time-window embeddings (`EmbeddingGemma 2` + `ffmpeg`, `$0` local) |
| **Mail & Cloud Drives** | Gmail / IMAP ([`mailcrawl`](docs/datasources/mailcrawl.md)), Google Drive, iCloud Drive, Dropbox | Local federated index beside each synced folder |
| **Chats & Agent Sessions** | Slack, Discord, Teams, Telegram, WhatsApp, KakaoTalk *(macOS)*, iMessage *(macOS)*, Notion, Obsidian, coding sessions ([`wombat`](docs/datasources/wombat.md)) | Read-only local federation ([full setup](docs/datasources/overview.md)) |

<details>
<summary>Full datasource map, supported extensions &amp; macOS Finder tags</summary>

<p align="center">
  <img src="assets/autorag-agent-datasources.png" alt="Supported sources: KakaoTalk, Slack, Discord, Telegram, WhatsApp, Mail, Notion, GitHub, Obsidian, browser history, RSS, Google Drive, iCloud Drive, Dropbox" width="100%" />
</p>

| Category | Extensions / Sources | Engine |
|---|---|---|
| **Documents** | `.pdf`, `.docx`, `.hwp`, `.hwpx` | [`kordoc`](https://github.com/chrisryugj/kordoc) (preserves nested tables, no Java required) |
| **Spreadsheets & Presentations** | `.xlsx`, `.xlsm`, `.xlsb`, `.xls`, `.ods`, `.csv`, `.tsv`, `.pptx`, `.eml` | Built-in SheetJS, CSV/TSV, PPTX & EML parsers |
| **Text, Code & Images** | `.md`, `.txt`, source code, `.png`, `.jpg`, `.webp` | Plain-text mirror + opt-in local OCR (PP-OCRv5 / Tesseract) or multimodal embedding |
| **Audio & Video** *(optional)* | `.mp3`, `.m4a`, `.wav`, `.flac`, `.ogg`, `.mp4`, `.mov`, `.mkv`, `.webm` | Multimodal time-window embedding (`google/embeddinggemma-2` + `ffmpeg`) |
| **Messengers & Mail** | Slack, Teams, Discord, Telegram, WhatsApp, iMessage *(macOS)*, Lark/Feishu, KakaoTalk *(macOS)*, local/IMAP mail | Federated local DBs + [`mailcrawl`](docs/datasources/mailcrawl.md) |
| **Knowledge & Sessions** | Obsidian, Notion, Apple Notes *(macOS)*, RSS, GitHub/Gists, coding-agent sessions ([`wombat`](docs/datasources/wombat.md)), synced cloud drives | Zero-copy federation ([full setup](docs/datasources/overview.md)) |

**macOS Finder tags:** AutoRAG includes read-only `finder_tags_list` / `finder_tags_search` tools and opt-in `finder_tags_assign` (blocked in `readonly` mode and bridge sessions; requires explicit opt-in in `full` mode).

</details>

---

## Quick Start

Works on **macOS, Linux, and Windows** (`>= 8 GB RAM`, Node `>= 24` or Bun `>= 1.2`). **No Docker. No cloud upload.** Runs fully local with Ollama / llama.cpp or with your own API key.

### 1. Plug into Claude Code, OpenCode, Codex, Cursor, or Hermes (1 prompt)

Paste this into your coding agent — it reads [`skills/autorag-lite-setup/SKILL.md`](skills/autorag-lite-setup/SKILL.md), indexes the folders you approve, and registers the **AutoRAG Lite MCP server** (model-free hybrid search + parsed-mirror grep/read):

```text
Install and register the AutoRAG Lite MCP server for this agent by following
https://raw.githubusercontent.com/Marker-Inc-Korea/AutoRAG/main/skills/autorag-lite-setup/SKILL.md
Ask me which folders to index, build the index, then verify with a real search.
Never move, rename, edit, or delete my documents.
```

<details>
<summary>Want the full autonomous librarian agent or health check instead?</summary>

**Full librarian setup** ([`autorag-setup`](skills/autorag-setup/SKILL.md)):

```text
Install and configure AutoRAG Agent on this computer by following
https://raw.githubusercontent.com/Marker-Inc-Korea/AutoRAG/main/skills/autorag-setup/SKILL.md
Ask me which folders to index and how to sign in to a model before you change anything.
When it is set up, run a health check and a test search, and show me the result.
Never move, rename, edit, or delete my documents while setting up.
```

**Diagnostics** ([`autorag-doctor`](skills/autorag-doctor/SKILL.md)):

```text
Check AutoRAG by following https://raw.githubusercontent.com/Marker-Inc-Korea/AutoRAG/main/skills/autorag-doctor/SKILL.md
and finish with the per-datasource status table.
```

</details>

### 2. Run standalone from the terminal

```bash
bun install -g @autorag/librarian   # or: npm install -g @autorag/librarian

# Index existing folders in place (no Docker, $0 local embeddings)
autorag lite init --search-paths "$HOME/Documents" --workspace "$HOME/.autorag/workspace"
autorag refresh --json

# Hybrid search (SPLADE + local vectors + reranker) with exact passage citations
autorag lite retrieve "refund approval policy" --top-k 5 --json

# Or launch the interactive TUI / MCP server
autorag tui
autorag-mcp
```

---

## HippoCamp Benchmark

Evaluated on the full **HippoCamp 581-query benchmark** (**42.4 GB** of real-world local files across legal, financial, and creator personas: `.pdf`, `.docx`, `.pptx`, `.xlsx`, `.mp3`, `.mp4`). Every system ran on the **exact same LLM (`qwen4-35b`)** and was graded by the official judge (`claude-sonnet-5.5`, pass `>= 3/5`).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/autorag-hippocamp-benchmark-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/autorag-hippocamp-benchmark-light.png" />
    <img src="assets/autorag-hippocamp-benchmark-light.png" alt="HippoCamp 581-query benchmark: AutoRAG 82.6% accuracy, 18.8s median latency (3.6x faster than Claude Code), $1.36 total cost (2.2x cheaper)" width="100%" />
  </picture>
</p>

| System | Accuracy (581q) | Multimodal (221q) | Median (P50) | Tail (P90) | Total Cost (581q) | Cost / 1k Wins |
|---|---:|---:|---:|---:|---:|---:|
| **AutoRAG Agent** *(FullMM)* | **82.6%** (`480/581`) | **76.0%** (`168/221`) | **18.8s** *(Stage 3: 15.3s)* | **71s** (`0` timeouts) | **\$1.36** (`$0` index) | **\$2.83** |
| **Claude Code** *(uncapped, up to 30m)* | 80.6% (`468/581`) | 69.2% (`153/221`) | 67.2s (`3.6×` slower) | 7.4m (`6.2×` slower) | \$3.04 (`2.2×` more) | \$6.50 (`2.3×` more) |
| **Claude Code** *(10-min cap)* | 71.1% (`413/581`) | 50.2% (`111/221`) | 69.6s | **80 timeouts** | — | — |
| **PageIndex** | 52.7% (`306/581`) | — | 18.5s\* | 51.7s | \$5.91 (incl. \$3.58 idx) | \$19.31 |
| **RAG-Anything** | 46.0% (`267/581`) | 39.8% (`88/221`) | 15.7s | 25.9s | \$0.60 | \$2.24 |

<details>
<summary>Per-extension pass rates &amp; benchmark notes</summary>

- **Per-format AutoRAG pass rate:** `.xlsx` **88.9%** · `.pdf` **85.5%** · `.pptx` **80.0%** · `.mp3` **75.3%** · `.mp4` **72.3%** · `.docx` **71.8%**.
- **Stage 3 speed update** (`main` + LightFind filename prefetch): median latency drops further to **15.3s** (**4.4× faster** than Claude Code), P90 to **65.8s**, with File F1 **69.6%** vs Claude Code **67.2%**.
- \*PageIndex median latency is skewed lower by fast refusals (`15.3s`) on 254 non-PDF/multimodal queries.
- All local indexing, parsing, SPLADE, and `EmbeddingGemma 2` embeddings ran locally at **`$0` API cost**.

</details>

---

## Why AutoRAG?

You already know the tools below. None of them let an AI agent search across your Word, PPT, PDF, Excel, HWP, audio, email, chat, and coding-session folders without blowing up latency, token cost, or setup overhead.

| What people try today | What breaks on real files, emails & chats |
|---|---|
| **`ripgrep`** (`rg`) | Blazing fast on code and plain text — blind to `.docx`, `.pptx`, `.pdf`, `.xlsx`, `.hwp`, audio, video, email, chats, and semantic meaning. |
| **`Claude Code` / `OpenCode`** | Built for codebases — brute-forcing large binary/Office/audio folders takes minutes, burns tokens, and hits timeouts (**80 timeouts at 10m cap** on HippoCamp). |
| **`MarkItDown` + `Whisper`** | Great one-off converters — no incremental sync, no hybrid search index, no reranking, no duplicate/latest-version awareness, no federated mail/chat search. |
| **`RAGFlow` / `AnythingLLM`** | Heavy Docker / centralized upload stacks — you have to copy files into a separate workspace instead of searching where they live or plugging into your coding agent. |
| **AutoRAG** | **One install, in place, zero Docker.** Pre-parses Office/PDF/audio/video/mail/chats into local mirrors, runs `$0` hybrid RAG + mirror `grep`, and returns cited answers — **3.6× faster and 2.3× cheaper than Claude Code**. |

---

## Under the Hood

Most RAG stacks ship a naive `split → embed → top-k` loop inside 6 Docker containers. Most coding agents brute-force directories with `ls` and `grep`. AutoRAG combines **battle-tested local retrieval engineering** with an agent loop built for real personal and enterprise corpora:

1. **Zero migration, zero Docker.** Indexes stay beside each source — local folders, synced cloud drives, email ([`mailcrawl`](docs/datasources/mailcrawl.md)), Slack, Teams, Discord, Telegram, WhatsApp, iMessage, KakaoTalk, Notion, Obsidian, GitHub, and coding-agent sessions ([`wombat`](docs/datasources/wombat.md)). No central ETL pipeline, no Postgres/Redis containers.
2. **Pre-parsed mirrors + `grep` + `$0` hybrid retrieval.** Documents (`.pdf`, `.docx`, `.pptx`, `.xlsx`, `.hwp`/`.hwpx` via [`kordoc`](https://github.com/chrisryugj/kordoc)) and media (audio/video time windows) are incrementally indexed by [MinSync](https://github.com/Marker-Inc-Korea/minsync) + [im-not-llm](https://github.com/NomaDamas/im-not-llm). The agent combines **SPLADE sparse retrieval**, **local `EmbeddingGemma 2` vectors**, **reranking**, **instant filename prefetch** ([`lightfind`](https://github.com/NomaDamas/lightfind)), and **transparent `grep` over parsed mirrors**.
3. **Self-improving retrieval (`ranking.db`).** Logs candidate pools, channel ranks, and exposure positions so hybrid retrieval adapts to your corpus and exports LightGBM / XGBoost Learning-to-Rank models ([docs](docs/retrieval/learning-to-rank.md)).
4. **Latest-version & duplicate awareness ([`dupey`](https://github.com/NomaDamas/dupey)).** Collapses `proposal-final`, `proposal-v3`, and `proposal (1)` so your agent surfaces the actual latest revision instead of citing a stale copy.
5. **Fast two-phase verified answers in an OS kernel read-only sandbox.** Streams an initial answer quickly, verifies claims in place against `EvidenceLedger`, and runs inside OS sandboxes (`sandbox-exec` on macOS, `bwrap` on Linux, Win32 Low Integrity on Windows) with writes disabled by default. Connect Ollama / llama.cpp for 100% offline execution, or BYOK with any provider.

---

## Desktop App (Dazzi)

Want AutoRAG built into a native desktop file manager? [**Dazzi**](https://dazziapp.com) is the official macOS (Apple silicon) and Windows (64-bit) app powered by the exact Apache-2.0 engine in this repository ([specs & privacy](https://dazziapp.com/facts/)).

<p align="center">
  <a href="https://dazziapp.com"><img src="assets/app/hero.webp" alt="Dazzi desktop app: folders on the left, AutoRAG cited conversation on the right" width="100%" /></a>
</p>

- **Ask with inline citations** — drag files, folders, or links into a question; click any citation to jump straight to the passage.
- **Quick Look for everything** — press Space to preview PDF, Office, HWP/HWPX (via [rhwp](https://github.com/edwardkim/rhwp), no Hancom Office required), audio, video, Markdown, and code.
- **Duplicate version stacking & folder automations** — groups near-duplicate files (`Latest` / `Similar` / `Exact`) with diff summaries, tabs, split panes, and remote phone access. [**Download Dazzi →**](https://dazziapp.com/download/)

---

## One Engine, Every Surface

| Surface | Use it for | Start here |
|---|---|---|
| **MCP Server** | Give Claude Code, OpenCode, Codex, Cursor & Hermes eyes on your files, emails & chats | [`autorag-mcp`](docs/agents/mcp-server.md) · [Glama directory](https://glama.ai/mcp/servers/Marker-Inc-Korea/AutoRAG) |
| **CLI & Lite** | Scripts, indexing, retrieval, duplicate scans, LTR export | [CLI Reference](docs/reference/cli.md) |
| **Terminal UI** | Interactive, steerable search sessions in your terminal | [`autorag tui`](docs/guide/installation.md) |
| **TypeScript SDK** | Embed the librarian or custom `RetrievalMethod`s in your app | [TypeScript API](docs/reference/typescript-api.md) |
| **Messengers** | Ask your computer from Telegram, Discord, or WhatsApp | [Messenger Bridges](docs/agents/messengers.md) |
| **Desktop App** | Native AI file manager for macOS & Windows | [**dazziapp.com**](https://dazziapp.com) |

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

- **Architecture & RAG:** [how it works](docs/contributing/architecture.md) · [indexing](docs/indexing/overview.md) · [retrieval methods](docs/retrieval/overview.md) · [Jev decisions](docs/retrieval/jev.md) · [retrieval memory](docs/retrieval/memory.md) · [learning to rank](docs/retrieval/learning-to-rank.md) · [permissions](docs/agents/permissions.md)
- **Reference:** [installation](docs/guide/installation.md) · [CLI](docs/reference/cli.md) · [configuration](docs/reference/configuration.md) · [MCP & Lite](docs/agents/mcp-server.md) · [datasources](docs/datasources/overview.md) · [models](docs/guide/models.md) · [troubleshooting](docs/guide/troubleshooting.md)
- **Contributing & Security:** [CONTRIBUTING.md](CONTRIBUTING.md) · [MAINTAINERS](MAINTAINERS) · [AI_POLICY.md](AI_POLICY.md) · [SECURITY.md](SECURITY.md) · [SBOM & supply chain](docs/contributing/supply-chain.md) · [Discussions](https://github.com/Marker-Inc-Korea/AutoRAG/discussions)

Built on [Pi](https://github.com/earendil-works/pi-mono), [MinSync](https://github.com/Marker-Inc-Korea/minsync), [im-not-llm](https://github.com/NomaDamas/im-not-llm), [lightfind](https://github.com/NomaDamas/lightfind), [dupey](https://github.com/NomaDamas/dupey), [kordoc](https://github.com/chrisryugj/kordoc), and more ([notices](docs/contributing/supply-chain.md#licenses-and-notices)).

## License

AutoRAG Agent is [Apache-2.0](LICENSE); legacy `legacy/` is [Apache-2.0](legacy/LICENSE). Third-party notices: [`NOTICE`](NOTICE).
