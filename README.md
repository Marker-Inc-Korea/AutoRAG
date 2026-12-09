<p align="center">
  <img src="assets/autorag-agent-banner.png" alt="AutoRAG Agent: open-source personal librarian and agentic RAG harness." width="100%" />
</p>

# AutoRAG Agent

**An open-source (Apache-2.0) local-first agentic RAG harness and personal librarian: it finds, reads, verifies, and cites anything across your files and tools.**

<p align="left">
  <a href="https://www.npmjs.com/package/@autorag/librarian"><img src="https://img.shields.io/npm/v/@autorag/librarian.svg?style=flat-square&color=38bdf8" alt="npm version" /></a>
  <a href="https://www.npmjs.com/package/@autorag/librarian"><img src="https://img.shields.io/npm/dm/@autorag/librarian.svg?style=flat-square&color=818cf8" alt="npm downloads" /></a>
  <a href="https://github.com/Marker-Inc-Korea/AutoRAG/stargazers"><img src="https://img.shields.io/github/stars/Marker-Inc-Korea/AutoRAG?style=flat-square&logo=github&color=f59e0b" alt="GitHub stars" /></a>
  <a href="https://github.com/Marker-Inc-Korea/AutoRAG/actions/workflows/ci.yml"><img src="https://github.com/Marker-Inc-Korea/AutoRAG/actions/workflows/ci.yml/badge.svg?branch=main&label=CI&style=flat-square" alt="CI Status" /></a>
  <a href="https://autorag-docs.nomadamas.org"><img src="https://img.shields.io/badge/docs-autorag--docs.nomadamas.org-0ea5e9.svg?style=flat-square&logo=readthedocs&logoColor=white" alt="Documentation" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green.svg?style=flat-square" alt="License: Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/platforms-macOS%20%7C%20Linux%20%7C%20Windows-0f766e.svg?style=flat-square" alt="Platforms: macOS | Linux | Windows" />
  <img src="https://img.shields.io/badge/node-%3E%3D24.0.0-informational.svg?style=flat-square" alt="Node >= 24" />
  <img src="https://img.shields.io/badge/bun-%3E%3D1.2-black.svg?style=flat-square&logo=bun" alt="Bun >= 1.2" />
</p>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/stargazers/stargazer-affiliations.png">
    <img src="assets/stargazers/stargazer-affiliations.gif" width="900" alt="Selected companies and universities from self-reported AutoRAG stargazer affiliations on GitHub on December 4, 2026. Stars are personal.">
  </picture>
</p>

> [!IMPORTANT]
> **Looking for the original Python AutoRAG (RAG AutoML / pipeline optimization tool)?**
> This repository now hosts **AutoRAG 2.0**, a local-first agentic RAG harness (`@autorag/librarian`, TypeScript/Bun). The original Python AutoRAG now lives in [`legacy/`](legacy/) and remains maintained in maintenance mode (`pip install AutoRAG`, bug fixes, dependency updates, and PyPI releases). See the [legacy README](legacy/README.md) for documentation.

---

## Why AutoRAG Agent

Most local RAG tools stop at vector similarity search. AutoRAG Agent is a complete, pluggable retrieval and verification harness that runs on **macOS, Linux, and Windows** (`>= 8 GB RAM`):

- **Local hybrid retrieval without a central server.** Incremental Change Data Capture (CDC) chunking, SPLADE sparse search, and local `Qwen3-Embedding-0.6B` (1024d) vectors run via [MinSync](https://github.com/Marker-Inc-Korea/minsync) and [im-not-llm](https://github.com/NomaDamas/im-not-llm), paired with instant cross-platform file-name search via [lightfind](https://github.com/NomaDamas/lightfind).
- **Two-phase answers with claim-level verification.** Streams a fast preliminary answer, then verifies claims in place (`revise_answer`) so every inline `[n]` citation maps to a retrieved passage in `EvidenceLedger`.
- **In-place datasource federation.** Parses PDF, DOCX, PPTX, XLSX, CSV, Markdown, EML, and Korean HWP/HWPX locally and federates external chat/mail stores in place — no data migration and no credential copying.
- **Retrieval memory and Learning-to-Rank (LTR).** Persists judged evidence across sessions (`memory.json`) and logs candidate pools, channel ranks, and exposure positions (`ranking.db`) so you can export and serve LightGBM / XGBoost rankers.
- **Model-free Lite mode and MCP server.** Use `AutoRAGLite` (`autorag lite`) or `autorag-mcp` to give Claude Code, Codex, Cursor, Hermes, or your own app hybrid retrieval, parsed-mirror grep/read, duplicate detection (`dupey`), and offline file conversion (`filee-cli`) with zero LLM calls inside AutoRAG.

## Quickstart

### 1. Install the CLI and MCP server

```bash
bun install -g @autorag/librarian
# or: npm install -g @autorag/librarian
```

### 2. Model-free indexing and retrieval (Lite)

```bash
autorag lite init --search-paths "$HOME/Documents" --workspace "$HOME/.autorag/workspace"
autorag refresh --json
autorag lite retrieve "refund approval policy" --top-k 5 --json
```

Expose the same index to any MCP client over stdio:

```bash
autorag-mcp
```

### 3. Full librarian agent (CLI / TUI / TypeScript API)

```bash
autorag init --search-paths "$HOME/Documents" --workspace "$HOME/.autorag/workspace"
autorag tui      # interactive session (/login, /model, steerable search)
autorag search "What are our primary Q3 deliverables?" --top-k 5 --json
```

Embed the engine directly in TypeScript (`@autorag/librarian`):

```ts
import { createAutoRAGLite } from "@autorag/librarian";

const lite = createAutoRAGLite();
await lite.refresh();
const { results } = await lite.retrieve("refund approval policy", { topK: 5 });
```

See [Quickstart](docs/guide/quickstart.md), [CLI Reference](docs/reference/cli.md), and [TypeScript API](docs/reference/typescript-api.md) for streaming search, `AutoRAGAgent`, and custom `RetrievalMethod` plugins.

## Install it with your agent

Skip the manual steps: paste a prompt into your coding agent (Claude Code, Codex, Cursor, Pi, ...). The agent reads the matching [skill](skills/) and sets up AutoRAG, asking before it changes anything.

**Set up the AutoRAG librarian** ([`autorag-setup`](skills/autorag-setup/SKILL.md)):

```text
Install and configure AutoRAG Agent on this computer by following
https://raw.githubusercontent.com/Marker-Inc-Korea/AutoRAG/main/skills/autorag-setup/SKILL.md
Ask me which folders to index and how to sign in to a model before you change anything.
When it is set up, run a health check and a test search, and show me the result.
Never move, rename, edit, or delete my documents while setting up.
```

**Give your coding agent model-free search over your files** ([`autorag-lite-setup`](skills/autorag-lite-setup/SKILL.md)):

```text
Install and register the AutoRAG Lite MCP server for this agent by following
https://raw.githubusercontent.com/Marker-Inc-Korea/AutoRAG/main/skills/autorag-lite-setup/SKILL.md
Ask me which folders to index, build the index, then verify with a real search.
Never move, rename, edit, or delete my documents.
```

**Something broken?** ([`autorag-doctor`](skills/autorag-doctor/SKILL.md)):

```text
Check AutoRAG by following https://raw.githubusercontent.com/Marker-Inc-Korea/AutoRAG/main/skills/autorag-doctor/SKILL.md
and finish with the per-datasource status table.
```

Prefer manual setup? See [Installation](docs/guide/installation.md) and [For AI Agents](docs/agents/overview.md).

## One engine, every surface

The same Apache-2.0 librarian runs across every surface on **macOS, Linux, and Windows** (`>= 8 GB RAM`):

| Surface | Use it for | Start here |
|---|---|---|
| **CLI** | Scripts, indexing, retrieval, health checks, LTR export | [CLI Command Reference](docs/reference/cli.md) |
| **MCP server (Lite)** | Feeding model-free retrieval to Claude Code, Codex, Cursor, and Hermes | [AutoRAG Lite MCP Server](docs/agents/mcp-server.md) |
| **Terminal UI** | Interactive, steerable search sessions | [`autorag tui`](docs/guide/installation.md) |
| **TypeScript API** | Embedding the librarian or custom `RetrievalMethod`s in your own app | [Programmatic usage](docs/reference/typescript-api.md) |
| **Messenger** | Asking the librarian from a chat app | [Telegram, Discord](docs/agents/messengers.md) |
| **Agent skills** | Letting a coding agent install and drive AutoRAG | [For AI Agents](docs/agents/overview.md) |
| **Desktop app (Dazzi)** | Finder-style GUI for Mac and Windows powered by AutoRAG | [dazziapp.com](https://dazziapp.com) (proprietary) |

## Every place, one search

<p align="center">
  <img src="assets/autorag-agent-datasources.png" alt="Supported sources: KakaoTalk, Slack, Discord, Telegram, WhatsApp, Mail, Notion, GitHub, Obsidian, browser history, RSS, Google Drive, iCloud Drive, Dropbox" width="100%" />
</p>

Cloud drives (Google Drive, iCloud Drive, OneDrive, Dropbox, and others) are searched through their synced folders, alongside local documents, GitHub Gists, coding-agent sessions (via [wombat](docs/datasources/wombat.md): `cargo install wombat-sessions`), and photos. Each source stays in its own local store. [Full list and setup](docs/datasources/overview.md).

## Private by design

- **Embedded on your machine.** Semantic indexing runs locally via [im-not-llm](https://github.com/NomaDamas/im-not-llm) (`Qwen/Qwen3-Embedding-0.6B`, 1024 dimensions). File contents are never sent to a remote embedder unless you explicitly configure a remote `minSync.embedder`.
- **Keys stay out of config.** Sign-in tokens and provider API keys live in the system's encrypted store or Pi's `auth.json`, never in `config.json`.
- **Bring your own model.** Connect your own provider keys directly (OpenAI, Anthropic, OpenRouter, custom OpenAI-compatible endpoints) or use the optional [hosted Dazzi Models plan](docs/guide/models.md).

## Dazzi: the official desktop app

Want a ready-to-use desktop GUI instead of the CLI? **[Dazzi](https://dazziapp.com)** is the proprietary Mac and Windows file manager powered by the open-source AutoRAG engine in this repository — combining a real Finder (tabs, split panes, Quick Look for PDF/Office/HWP, duplicate version stacks) with cited AI search, folder automations, and remote access.

<p align="center">
  <img src="assets/app/hero.webp" alt="Dazzi: a folder on the left, an AI Agent conversation with cited answers on the right" width="100%" />
</p>

## MCP directory & inspector

[![Marker-Inc-Korea/AutoRAG MCP server](https://glama.ai/mcp/servers/Marker-Inc-Korea/AutoRAG/badges/score.svg)](https://glama.ai/mcp/servers/Marker-Inc-Korea/AutoRAG)

Visit the [AutoRAG MCP server listing on Glama](https://glama.ai/mcp/servers/Marker-Inc-Korea/AutoRAG) to browse the server's tools, check its quality score, and test it online using [MCP Inspector](https://glama.ai/mcp/inspector) before installing.

## Documentation

- **Architecture:** [how it works](docs/contributing/architecture.md) · [indexing options](docs/indexing/overview.md) · [retrieval methods](docs/retrieval/overview.md) · [Jev decisions](docs/retrieval/jev.md) · [retrieval memory](docs/retrieval/memory.md) · [learning to rank](docs/retrieval/learning-to-rank.md) · [permissions](docs/agents/permissions.md)
- **Reference:** [CLI commands](docs/reference/cli.md) · [configuration](docs/reference/configuration.md) · [TypeScript API](docs/reference/typescript-api.md) · [MCP and Lite](docs/agents/mcp-server.md) · [datasources](docs/datasources/overview.md) · [models](docs/guide/models.md) · [troubleshooting](docs/guide/troubleshooting.md)
- **Connect:** [Telegram](docs/agents/telegram.md) · [WhatsApp](docs/agents/whatsapp.md) · [Discord](docs/agents/discord.md) · [all messengers](docs/agents/messengers.md)
- **Design & Security:** [why in-place federation](docs/contributing/design-notes.md) · [supply chain & SBOM](docs/contributing/supply-chain.md) · [legacy Python AutoRAG](legacy/README.md)

## Community

- [CONTRIBUTING.md](CONTRIBUTING.md) · [MAINTAINERS](MAINTAINERS) · [AI_POLICY.md](AI_POLICY.md)
- Questions and ideas: [GitHub Discussions](https://github.com/Marker-Inc-Korea/AutoRAG/discussions). Bugs: [Issues](https://github.com/Marker-Inc-Korea/AutoRAG/issues).
- Security: [SECURITY.md](SECURITY.md). Enterprise: [jeffrey@markr.ai](mailto:jeffrey@markr.ai).

Built on [Pi](https://github.com/earendil-works/pi-mono), [MinSync](https://github.com/Marker-Inc-Korea/minsync), [im-not-llm](https://github.com/NomaDamas/im-not-llm), [lightfind](https://github.com/NomaDamas/lightfind), [dupey](https://github.com/NomaDamas/dupey), [kordoc](https://github.com/chrisryugj/kordoc), and more; see [licenses and acknowledgements](docs/contributing/supply-chain.md#licenses-and-notices).

## License

AutoRAG Agent is [Apache-2.0](LICENSE); legacy `legacy/` is [Apache-2.0](legacy/LICENSE). Third-party notices: [`NOTICE`](NOTICE), [details](docs/contributing/supply-chain.md#licenses-and-notices).
