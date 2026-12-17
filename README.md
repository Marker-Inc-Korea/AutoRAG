<p align="center">
  <img src="assets/autorag-agent-banner.png" alt="AutoRAG Agent: Stop building a Second Brain. Obsessively engineered local RAG over your computer." width="100%" />
</p>

# AutoRAG Agent

**Stop building a Second Brain. AutoRAG is an obsessively engineered local RAG engine (Apache-2.0) that turns the messy files, PDFs, Office/HWP docs, mail, chats, and coding-agent sessions already on your computer into a verified Second Brain — in place, with zero migration and zero Docker.**

<p align="left">
  <a href="https://www.npmjs.com/package/@autorag/librarian"><img src="https://img.shields.io/npm/v/@autorag/librarian.svg?style=flat-square&color=eab308&labelColor=18181b" alt="npm version" /></a>
  <a href="https://www.npmjs.com/package/@autorag/librarian"><img src="https://img.shields.io/npm/dm/@autorag/librarian.svg?style=flat-square&color=f59e0b&labelColor=18181b" alt="npm downloads" /></a>
  <a href="https://github.com/Marker-Inc-Korea/AutoRAG/stargazers"><img src="https://img.shields.io/github/stars/Marker-Inc-Korea/AutoRAG?style=flat-square&logo=github&color=f4e668&labelColor=18181b" alt="GitHub stars" /></a>
  <a href="https://github.com/Marker-Inc-Korea/AutoRAG/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Marker-Inc-Korea/AutoRAG/ci.yml?branch=main&label=CI&style=flat-square&labelColor=18181b" alt="CI Status" /></a>
  <a href="https://autorag-docs.nomadamas.org"><img src="https://img.shields.io/badge/docs-autorag--docs.nomadamas.org-eab308.svg?style=flat-square&logo=readthedocs&logoColor=white&labelColor=18181b" alt="Documentation" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-22c55e.svg?style=flat-square&labelColor=18181b" alt="License: Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/platforms-macOS%20%7C%20Linux%20%7C%20Windows-27272a.svg?style=flat-square&labelColor=18181b" alt="Platforms: macOS | Linux | Windows" />
  <img src="https://img.shields.io/badge/node-%3E%3D24.0.0-27272a.svg?style=flat-square&labelColor=18181b" alt="Node >= 24" />
  <img src="https://img.shields.io/badge/bun-%3E%3D1.2-27272a.svg?style=flat-square&logo=bun&labelColor=18181b" alt="Bun >= 1.2" />
</p>

<p align="left">
  <a href="#why-autorag">Why AutoRAG</a> ·
  <a href="#benchmarks-hippocamp-581-queries">Benchmarks</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#install-it-with-your-agent">Agent Skills</a> ·
  <a href="#every-place-one-search">Sources</a> ·
  <a href="#dazzi-the-official-desktop-app">Dazzi Desktop App</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/stargazers/stargazer-affiliations.png">
    <img src="assets/stargazers/stargazer-affiliations.gif" width="900" alt="Selected companies and universities from self-reported AutoRAG stargazer affiliations on GitHub on December 4, 2026. Stars are personal.">
  </picture>
</p>

---

## Why AutoRAG?

People spend an entire weekend wiring 8 GitHub repos together to convert, tag, and migrate their life into a Markdown vault — and abandon it a month later. Worse, auto-generated LLM wikis silently write hallucinated summaries back into your notes, and plain `grep` goes blind on scanned PDFs, nested Word/Excel/HWP tables, audio calls, and ten different messengers.

**AutoRAG flips the model:** leave your folders, Obsidian vault, Notion, mail, messengers, and coding-agent history exactly where they are, and run **real, obsessively engineered local RAG** directly on top of them.

### The 8-repo DIY Second Brain vs. 1 AutoRAG Agent

| Weekend DIY Second Brain *(migrates everything into a vault)* | AutoRAG Agent *(Zero migration · Zero Docker)* |
|---|---|
| `markitdown` — manual PDF/Office → `.md` conversion | Built-in `kordoc` + SheetJS + PPTX/EML + local OCR (read-only pre-parsed mirrors, originals untouched) |
| `whisper` — standalone audio/video transcription scripts | Built-in multimodal audio/video indexing (`EmbeddingGemma 2` + `ffmpeg` + scene keyframes) |
| `qmd` — local search over Markdown only | Built-in [`MinSync`](https://github.com/Marker-Inc-Korea/minsync) (SPLADE + `EmbeddingGemma 2` + reranker + LTR) + [`lightfind`](https://github.com/NomaDamas/lightfind) across every format |
| `langextract` — separate citation/fact extraction glue | Built-in `EvidenceLedger` + two-phase verification (`revise_answer` corrects wrong drafts against source passages) |
| `mcp/memory` / `second-brain-kit` — coding session recall | Built-in [`wombat`](docs/datasources/wombat.md) across **20+ coding agents** (Claude Code, Codex, Cursor, Pi, etc.) |
| `obsidian-clipper` / `graphrag` — cross-note linking | Built-in query decomposition + cross-source federation (searches Obsidian & Notion alongside everything else) |
| *(Missing from DIY stacks)* **Live mail & messengers** | Built-in [`mailcrawl`](docs/datasources/mailcrawl.md) + Slack, Teams, Discord, Telegram, WhatsApp, iMessage, KakaoTalk, GitHub |
| *(Missing from DIY stacks)* **Version-chaos cleanup** | Built-in [`dupey`](https://github.com/NomaDamas/dupey) collapses `final`, `final-v3`, `(1)` drafts so stale copies stop poisoning answers |
| Separate UI / bots stitched on top | CLI · interactive TUI · `SKILL.md` · MCP · Telegram/Discord bots · official native desktop app ([**Dazzi**](https://dazziapp.com)) |

### Built like a real RAG system, not a weekend `grep` wrapper

- **Don't grep raw files — grep pre-parsed mirrors.** When the agent calls `grep` or `read` on `.pdf`, `.docx`, `.xlsx`, `.pptx`, or `.hwp`/`.hwpx`, AutoRAG transparently routes it to pre-parsed Markdown mirrors (preserving nested tables, page anchors, and PDF outlines) — millisecond search with zero on-the-fly parsing.
- **Full hybrid retrieval with \$0 local embeddings.** Incremental CDC chunking, SPLADE sparse search, local `EmbeddingGemma 2` (768d) via [`im-not-llm`](https://github.com/NomaDamas/im-not-llm), fast filename search via `lightfind`, reranking, and Learning-to-Rank (`ranking.db`).
- **Read-only by default, verified against sources.** Queries run inside OS kernel sandboxes (`sandbox-exec` on macOS, `bwrap` on Linux, Win32 Low Integrity on Windows) so the agent never corrupts your notes or silently hallucinates into a wiki. Inline `[eN]` citations resolve against `EvidenceLedger`, and unmatched claims are stripped.

---

## Benchmarks: HippoCamp (581 Queries)

Measured on the full **HippoCamp** personal-computer benchmark (**581 queries** across 3 personas — 360 document + 221 multimodal queries spanning PDFs, Office files, emails, calendars, images, `.mp3` audio, and `.mp4` video) using the **exact same LLM (`Qwen4-35B-A3B`)** and official **HippoCamp judge (`Claude Sonnet 5.5`, pass ≥ 3/5)**.

<p align="center">
  <img src="assets/autorag-hippocamp-benchmark.png" alt="HippoCamp 581-query benchmark: AutoRAG Agent #1 with 82.6% accuracy, 3.6x faster median latency (18.8s vs 67.2s), and 2.2x lower total cost ($1.36 vs $3.04) than Claude Code" width="100%" />
</p>

| System | Overall Accuracy (581q) | Multimodal (221q) | Document (360q) | Median Latency (P50) | P90 Tail | Total Cost (581q) | Cost / 1k Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AutoRAG Agent** | **82.6%** (`480/581`) | **76.0%** (`168/221`) | 86.7% (`312/360`) | **18.8s** | **71.1s** | **\$1.36** | **\$2.83** |
| **Claude Code** *(no timeout cap)* | 80.6% (`468/581`) | 69.2% (`153/221`) | 87.5% (`315/360`) | 67.2s | 442.4s | \$3.04 | \$6.50 |
| **Claude Code** *(600s cap)* | 71.1% (`413/581`) | 50.2% (`111/221`) | 83.9% (`302/360`) | 69.6s | — *(80 timeouts)* | — | — |
| **PageIndex** | 52.7% (`306/581`) | — | — | 18.5s\* | 51.7s | \$5.91 *(incl. \$3.58 idx)* | \$19.31 |
| **RAG-Anything** | 46.0% (`267/581`) | 39.8% (`88/221`) | 49.7% (`179/360`) | 15.7s | 25.9s | \$0.60 | \$2.24 |

- **#1 accuracy (`82.6%`) across every baseline:** beats even uncapped **Claude Code (`80.6%`)** by `+2.0%p` (`+11.5%p` vs. 600s-capped Claude Code `71.1%`), **PageIndex** by `+29.9%p`, and **RAG-Anything** by `+36.6%p`.
- **Dominates real-world multimodal files (`76.0%`):** `+6.8%p` ahead of uncapped Claude Code (`69.2%`) — `.mp3` `75.3%`, `.mp4` `72.3%`, `.pdf` `85.5%`.
- **3.6× faster median & 6.2× tighter P90 tail** than Claude Code (`18.8s` vs `67.2s` P50; `71.1s` vs `442.4s` P90).
- **2.2× cheaper total & 2.3×–6.8× cheaper per 1,000 passing answers** (`\$2.83` vs `\$6.50` Claude Code / `\$19.31` PageIndex), with **\$0 local embeddings**.
- **Latest LightFind self-IDF prefetch run** pushed median latency down further to **`15.3s`** (**4.4× faster** than Claude Code, P90 `65.8s`), lifted File-List F1 to **`69.6%`** (`+2.4%p` over Claude Code), and hit **`3.752`** mean judge score with `1/581` errors.

<sub>\* PageIndex median latency is skewed lower by fast refusals (`15.3s`) on 254 non-PDF/multimodal queries. All runs used OpenRouter `qwen/qwen4-35b-a3b` (`$0.024/1M` in, `$0.0012/1M` cache, `$0.144/1M` out); AutoRAG embeddings ran locally at `$0`.</sub>

---

## Quick Start

Runs standalone on **macOS, Linux, and Windows** (`>= 8 GB RAM`) — no Docker, no cloud database, no desktop app required.

```bash
# Install globally
bun install -g @autorag/librarian   # or: npm install -g @autorag/librarian

# Zero-model local indexing & hybrid retrieval (Lite)
autorag lite init --search-paths "$HOME/Documents" --workspace "$HOME/.autorag/workspace"
autorag refresh --json
autorag lite retrieve "refund approval policy" --top-k 5 --json

# Or launch the interactive TUI / MCP server
autorag tui
autorag-mcp
```

## Install it with your agent

Skip manual setup: paste a prompt into your coding agent (Claude Code, Codex, Cursor, Pi, ...). The agent reads the matching [skill](skills/) and configures AutoRAG, asking before it touches anything.

**Set up the full AutoRAG Agent** ([`autorag-setup`](skills/autorag-setup/SKILL.md)):

```text
Install and configure AutoRAG Agent on this computer by following
https://raw.githubusercontent.com/Marker-Inc-Korea/AutoRAG/main/skills/autorag-setup/SKILL.md
Ask me which folders to index and how to sign in to a model before you change anything.
When it is set up, run a health check and a test search, and show me the result.
Never move, rename, edit, or delete my documents while setting up.
```

**Give your coding agent model-free hybrid search over your files** ([`autorag-lite-setup`](skills/autorag-lite-setup/SKILL.md)):

```text
Install and register the AutoRAG Lite MCP server for this agent by following
https://raw.githubusercontent.com/Marker-Inc-Korea/AutoRAG/main/skills/autorag-lite-setup/SKILL.md
Ask me which folders to index, build the index, then verify with a real search.
Never move, rename, edit, or delete my documents.
```

**Diagnose your setup** ([`autorag-doctor`](skills/autorag-doctor/SKILL.md)):

```text
Check AutoRAG by following https://raw.githubusercontent.com/Marker-Inc-Korea/AutoRAG/main/skills/autorag-doctor/SKILL.md
and finish with the per-datasource status table.
```

Prefer manual setup? See [Installation](docs/guide/installation.md) and [Agent setup](docs/agents/overview.md).

---

## Every place, one search

<p align="center">
  <img src="assets/autorag-agent-datasources.png" alt="Supported sources: KakaoTalk, Slack, Discord, Telegram, WhatsApp, Mail, Notion, GitHub, Obsidian, browser history, RSS, Google Drive, iCloud Drive, Dropbox" width="100%" />
</p>

Cloud drives (Google Drive, iCloud Drive, OneDrive, Dropbox, and others) are searched through their synced folders, alongside local documents, GitHub Gists, coding-agent sessions (via [wombat](docs/datasources/wombat.md): `cargo install wombat-sessions`), and photos. Data stays in each tool's own store. [Full list and setup](docs/datasources/overview.md).

<details>
<summary>Supported file formats &amp; built-in local datasources</summary>

#### File formats (local folders &amp; synced cloud drives)

| Category | Extensions | Parser / Engine |
|---|---|---|
| **Documents** | `.pdf`, `.docx`, `.hwp`, `.hwpx` | [`kordoc`](https://github.com/chrisryugj/kordoc) (preserves nested tables, no Java required) |
| **Spreadsheets &amp; Tabular** | `.xlsx`, `.xlsm`, `.xlsb`, `.xls`, `.ods`, `.csv`, `.tsv` | Built-in SheetJS and CSV/TSV parsers |
| **Presentations &amp; Mail Files** | `.pptx`, `.eml` | Built-in PPTX and EML parsers |
| **Notes, Plain Text &amp; Code** | `.md`, `.markdown`, `.txt`, `.text`, source code | Plain-text mirror + read-only `grep` / `read` inspection |
| **Scanned PDFs &amp; Images** | `.png`, `.jpg`, `.jpeg`, `.webp` | Opt-in local OCR (PP-OCRv5 or Tesseract) or direct multimodal embedding |
| **Audio &amp; Video** *(optional)* | `.mp3`, `.m4a`, `.wav`, `.flac`, `.ogg`, `.opus`, `.aac`, `.mp4`, `.m4v`, `.mov`, `.mkv`, `.webm` | Multimodal time-window embedding (`google/embeddinggemma-2` + `ffmpeg`) |

#### Built-in federated datasources

| Group | Sources |
|---|---|
| **Messengers** | Slack, Microsoft Teams, Discord, Telegram, WhatsApp, iMessage *(macOS)*, Lark / Feishu, KakaoTalk *(macOS)* |
| **Email** | Local mail clients &amp; IMAP via [`mailcrawl`](docs/datasources/mailcrawl.md) |
| **Notes &amp; Knowledge** | Obsidian, Notion, Apple Notes *(macOS)*, RSS |
| **Code &amp; Agent Sessions** | GitHub (repos, issues, PRs), GitHub Gists, [`wombat`](docs/datasources/wombat.md) (Claude Code, Codex &amp; 18 more coding agents) |
| **Browser &amp; Media** | Browser history (Nogon), ClawGallery, synced cloud folders (Google Drive, iCloud Drive, OneDrive, Dropbox) |

</details>

### Private by design

- **Embedded on your machine.** Semantic indexing runs locally via [im-not-llm](https://github.com/NomaDamas/im-not-llm) (`EmbeddingGemma 2`, 768 dimensions), which MinSync provisions and runs; file contents never leave your machine for embedding unless you explicitly configure a remote `minSync.embedder`.
- **Read-only by default.** Search runs inside OS kernel sandboxes (`sandbox-exec` on macOS, `bwrap` on Linux, Win32 Low Integrity on Windows) with write tools disabled unless you explicitly opt in.
- **Keys stay encrypted.** Sign-in tokens and API keys live in the system's encrypted store, never in plain config files.
- **Bring your own model.** Connect your own provider API key directly, or use the [hosted Dazzi Models plan](docs/guide/models.md).

---

## Dazzi: the official desktop app

Want a native UI over this exact engine? [**Dazzi**](https://dazziapp.com) is the official desktop app powered by AutoRAG Agent for **macOS (Apple silicon)** and **Windows (64-bit)** — an AI-native Finder and File Explorer with built-in local search, Quick Look previews, version stacking, automations, and encrypted phone/desktop remote access ([specs &amp; privacy](https://dazziapp.com/facts/)).

<p align="center">
  <a href="https://dazziapp.com"><img src="assets/app/hero.webp" alt="Dazzi: a folder on the left, an AI Agent conversation with cited answers on the right" width="100%" /></a>
</p>

<table>
<tr>
<td width="50%" valign="top">

### 🔎 Just ask

Ask the way you'd ask a teammate. Every claim links straight back to the exact passage in your files, chats, or mail. Drag files, folders, or links into a question to scope it.

</td>
<td width="50%" valign="top">

<img src="assets/app/ask.webp" alt="Dazzi AI Agent answering about the Seoul office lease with numbered citations and the Evidence inspector" />

</td>
</tr>
<tr>
<td width="50%" valign="top">

<img src="assets/app/versions.webp" alt="A folder in list view with document versions stacked under one row beside the Version History timeline and diff summary" />

</td>
<td width="50%" valign="top">

### 🗂️ Spot the twins

`proposal-final`, `proposal-v3`, `proposal (1)` collapse into one row tagged **Latest**, **Similar**, or **Exact**, with a Version History timeline and diff summaries powered by [dupey](https://github.com/NomaDamas/dupey).

</td>
</tr>
<tr>
<td width="50%" valign="top">

### ⌨️ Space to see anything

Markdown, code, PDF, video, audio, Office, and HWP/HWPX previewed instantly in Quick Look. HWP pages render locally via [rhwp](https://github.com/edwardkim/rhwp) — no Hancom Office required.

</td>
<td width="50%" valign="top">

<img src="assets/app/quick-look.webp" alt="Quick Look showing a multi-page PDF with a page rail" />

</td>
</tr>
<tr>
<td width="50%" valign="top">

<img src="assets/app/panes.webp" alt="Two folder panes side by side, each with its own tabs" />

</td>
<td width="50%" valign="top">

### 🪟 A real file manager

Tabs, split panes, file-based automations, remote access over E2EE relay, light/dark mode, and macOS Finder or Windows 11 Explorer layout. [**Download Dazzi →**](https://dazziapp.com/download/)

</td>
</tr>
</table>

---

## One engine, every surface

The same Apache-2.0 engine runs on **macOS, Linux, and Windows** (`>= 8 GB RAM`) across every workflow:

| Surface | Use it for | Start here |
|---|---|---|
| **CLI** | Indexing, hybrid retrieval, duplicates, health checks, LTR export | [CLI Command Reference](docs/reference/cli.md) |
| **Terminal UI** | Interactive, steerable search sessions | [`autorag tui`](docs/guide/installation.md) |
| **Agent skills** | Letting Claude Code, Codex, Cursor, or Pi install and drive AutoRAG | [For AI Agents](docs/agents/overview.md) |
| **MCP server** | Model-free retrieval & parsing tools for any MCP client | [AutoRAG Lite MCP Server](docs/agents/mcp-server.md) |
| **Messenger** | Querying your computer from Telegram, Discord, or WhatsApp | [Messengers](docs/agents/messengers.md) |
| **TypeScript API** | Embedding the librarian or custom `RetrievalMethod`s in your app | [Programmatic usage](docs/reference/typescript-api.md) |
| **Desktop app (Dazzi)** | Native AI-native Finder & File Explorer UI | [**dazziapp.com**](https://dazziapp.com) |

<details>
<summary>macOS Finder tags tool notes</summary>

Ask AutoRAG Agent to list existing Finder tags, find files or folders by tag, or add tags to selected paths. For requests such as “Tag documents related to the office move,” the agent looks for candidates with several searches, reviews them against your goal, and reports what it tagged and what is still undecided. It checks existing tags first and asks for confirmation when it proposes a new name. A new name you explicitly request needs no additional confirmation.

The macOS-only `finder_tags_list` and `finder_tags_search` tools are read-only. The `finder_tags_assign` tool is blocked in `readonly` mode and across an entire Discord, Telegram, or WhatsApp bridge session, even from its local terminal. A defined SDK `piExtensionPaths` setting also blocks assignment, including when set to an empty array. Other remote paths remain unverified.

Spotlight indexing delays and unindexed paths can hide matches, even when a search returns zero results. Reported colors (`colorSource: "file-suffix"`) come from the file's tag suffix and can differ from the color shown in Finder. The optional `color` argument (0–7) applies only to newly added tags. Existing tags and their suffixes are preserved. The assignment tool preserves file permissions and flags, and rejects a symbolic link at the final path component. Concurrent changes by Finder or another process can overwrite tag updates. In `full` mode, the tool's checks apply only to calls through the Finder tag tool. Bash can bypass those checks.

</details>

> [!IMPORTANT]
> **Looking for the original AutoRAG (Python RAG AutoML / pipeline optimization tool)?**
> This repository now hosts **AutoRAG 2.0 (AutoRAG Agent)**. The original Python-based AutoRAG — the RAG AutoML tool for automatically finding an optimal RAG pipeline for your data — lives in [`legacy/`](legacy/) and remains maintained (bug fixes, dependency updates, and PyPI releases via `pip install AutoRAG`). See the [legacy README](legacy/README.md).

### MCP directory & inspector

[![Marker-Inc-Korea/AutoRAG MCP server](https://glama.ai/mcp/servers/Marker-Inc-Korea/AutoRAG/badges/score.svg)](https://glama.ai/mcp/servers/Marker-Inc-Korea/AutoRAG)

Visit the [AutoRAG MCP server listing on Glama](https://glama.ai/mcp/servers/Marker-Inc-Korea/AutoRAG) to browse tools, check its quality score, and test online with [MCP Inspector](https://glama.ai/mcp/inspector).

## Docs & Community

- **Architecture:** [how it works](docs/contributing/architecture.md) · [indexing options](docs/indexing/overview.md) · [retrieval methods](docs/retrieval/overview.md) · [Jev decisions](docs/retrieval/jev.md) · [retrieval memory](docs/retrieval/memory.md) · [learning to rank](docs/retrieval/learning-to-rank.md) · [permissions](docs/agents/permissions.md) · [sending messages](docs/agents/messaging.md)
- **Reference:** [CLI commands](docs/reference/cli.md) · [configuration](docs/reference/configuration.md) · [TypeScript API](docs/reference/typescript-api.md) · [MCP and Lite](docs/agents/mcp-server.md) · [datasources](docs/datasources/overview.md) · [hosted Dazzi Models](docs/guide/models.md) · [troubleshooting](docs/guide/troubleshooting.md)
- **Connect:** [Telegram](docs/agents/telegram.md) · [WhatsApp](docs/agents/whatsapp.md) · [Discord](docs/agents/discord.md) · [all messengers](docs/agents/messengers.md)
- **Why in-place federation:** [competitive landscape](docs/contributing/design-notes.md) · **Supply chain:** [SBOM and audits](docs/contributing/supply-chain.md) · **Legacy AutoML:** [legacy/](legacy/README.md)
- **Community:** [CONTRIBUTING.md](CONTRIBUTING.md) · [MAINTAINERS](MAINTAINERS) · [AI_POLICY.md](AI_POLICY.md) · [GitHub Discussions](https://github.com/Marker-Inc-Korea/AutoRAG/discussions) · [SECURITY.md](SECURITY.md) · Enterprise: [jeffrey@markr.ai](mailto:jeffrey@markr.ai)

Built on [Pi](https://github.com/earendil-works/pi-mono), [MinSync](https://github.com/Marker-Inc-Korea/minsync), [im-not-llm](https://github.com/NomaDamas/im-not-llm), [lightfind](https://github.com/NomaDamas/lightfind), [dupey](https://github.com/NomaDamas/dupey), [kordoc](https://github.com/chrisryugj/kordoc), and more; see [licenses and acknowledgements](docs/contributing/supply-chain.md#licenses-and-notices).

## License

AutoRAG Agent is [Apache-2.0](LICENSE); legacy `legacy/` is [Apache-2.0](legacy/LICENSE). Third-party notices: [`NOTICE`](NOTICE), [details](docs/contributing/supply-chain.md#licenses-and-notices).
