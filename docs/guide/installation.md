---
title: "Installation"
description: "Install the AutoRAG CLI, meet its prerequisites, verify the setup on macOS, Linux, or Windows, and keep it updated."
---

# Installation

AutoRAG Agent ships as the npm package `@autorag/librarian` for **macOS, Linux, and Windows**, installing two executables: `autorag` (the CLI) and `autorag-mcp` (the model-free MCP server). This page covers prerequisites, installation, verification, platform notes, and updates.

The fastest path is to hand a prompt to your coding agent: see [Agent skills](../agents/skills.md) for the `autorag-setup` and `autorag-lite-setup` skills, which install, configure, and verify AutoRAG for you.

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Operating system | macOS, Linux, Windows | Official support across the CLI, TUI, MCP server, and agent integrations. |
| System memory | `>= 8 GB RAM` | Minimum required system memory. Machines with less than 8 GB of RAM are not officially supported. |
| Node.js | `>=24.0.0` | The package's `engines` field requires Node 24. |
| Bun | `>=1.2` | Optional; Bun can install and run the CLI instead of Node. |
| Rust toolchain | optional | Only needed to build MinSync from source or run live end-to-end lanes. |

No Java is required: HWP/HWPX/HWPML, PDF, and DOCX are parsed in-process by [kordoc](https://github.com/chrisryugj/kordoc), and spreadsheets (XLSX/XLS/ODS) by the built-in SheetJS reader.

Check the runtime before installing:

```bash
node --version      # must be >= 24
bun --version       # optional
```

## Install globally

```bash
# with Bun
bun install -g @autorag/librarian

# or with npm
npm install -g @autorag/librarian
```

To embed the librarian in another app, add it as a dependency instead: `bun add @autorag/librarian` or `npm install @autorag/librarian`.

Verify both executables are on `PATH`:

```bash
command -v autorag
command -v autorag-mcp
```

## Verify the install

```bash
autorag --version       # prints the package version, exit 0
autorag --help          # prints the command list, exit 0
autorag setup           # probes runtime and datasources, exit 0 when everything is ready
```

`autorag setup` probes MinSync, the embedding backend (a configured remote endpoint or the `inl serve` daemon), and every known datasource. When no config exists yet it writes a default one first, using `--search-paths` and `--workspace`. It exits 0 when every probe is ready and 1 when something is blocked. Add `--format json` for machine-readable output.

```text
setup: semantic
embedding: daemon (minsync/google/embeddinggemma-2, 768d)
  kakao: configured
  rss: skipped (not configured)
```

**Note:** Semantic search needs the `inl serve` daemon or a configured remote `minSync.embedder`. When no daemon is running and no remote endpoint is configured, `autorag setup` starts `inl serve` (falling back to `minsync serve`) unless `minSync.autoInstall` is `false`; see [Embedding backends](../indexing/embedding-backends.md). The write-side setup (indexing, model configuration) is covered in [Quickstart](quickstart.md).

## Platform notes

**Linux runtime (Ubuntu 24.04 LTS / Debian).** `autorag` and `autorag-mcp` run directly on Node.js `>= 24` or Bun `>= 1.2`. If system `node` on `PATH` is older than 24 (such as Ubuntu 24.04's `apt` Node 20) and `bun` is installed, the launcher automatically re-execs under `bun`. On Bun-only Linux hosts without a `node` binary on `PATH`, run via `bunx --bun @autorag/librarian` or install Node.js 24+. Bun's default blocked postinstall scripts (`@parcel/watcher`, `tesseract.js`, `protobufjs`, `onnxruntime-node`) do not block core CLI, indexing, retrieval, or MCP usage.

**MinSync (all platforms).** MinSync is required and auto-installs into `<workspace>/.autorag/bin`, from crates.io (`cargo install minsync`) or, when cargo is unavailable, a verified GitHub release asset (`x86_64` and `arm64` on Linux, `arm64` on macOS, `x86_64` on Windows). It shares im-not-llm's model cache at `~/.cache/im-not-llm/models`. There is no supported way to disable MinSync.

**filee-cli (all platforms, automatic).** `autorag setup` and the TUI download the pinned filee-cli release (SHA-256 verified) into `<AUTORAG_HOME>/tools/filee-cli/<version>/` so the agent can convert between formats offline. A `filee`/`filee-cli` already on `PATH` is used instead. Set `"filee": { "autoInstall": false }` to forbid the download.

**Cross-platform file-name search (optional).** Install [`lightfind`](https://github.com/NomaDamas/lightfind) (macOS, Linux, and Windows, MIT) on `PATH` (for example `cargo install lightfind` or a prebuilt release binary). AutoRAG spawns `lightfind` as a separate process and maintains a per-workspace index at `<workspace>/.autorag/lightfind/lightfind.lfdb`. Without `lightfind`, name search degrades to a slower bounded filesystem walk. Set `"lightfind": false` to turn it off.

## Updating

`autorag update-check` compares the running package against the published version on the npm registry and prints whether a newer release is available; it exits 0 either way. `autorag tui` runs the same check on launch and shows a one-line notice.

```bash
autorag update-check
# autorag v2.13.13 is up to date
```

Set `AUTORAG_NO_UPDATE_CHECK=1` to skip the lookup; `AUTORAG_UPDATE_CHECK_URL` overrides the registry endpoint. To upgrade, re-run the global install:

```bash
bun install -g @autorag/librarian
# or: npm install -g @autorag/librarian
```

See [Environment variables](../reference/environment-variables.md) for the full variable list.
