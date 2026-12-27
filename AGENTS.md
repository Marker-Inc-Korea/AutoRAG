# AutoRAG — Pi-Powered Personal Librarian Agent

AutoRAG (`@autorag/librarian`, TypeScript/Bun) is a local-first personal librarian agent built on Pi. Code is the source of truth; keep this file focused on binding rules and invariants, and read `docs/` on demand for detailed architecture, CLI, and QA procedures.

## Guardrails

These bind every agent and human working in this checkout. Force is CI, CODEOWNERS, and `main` rulesets; this file is the instruction.

### Allowed

Edits inside `src/`, `test/`, `scripts/`, `skills/`, `internal-skills/`, and `docs/` that stay within the task.

### Forbidden

- Changing the `LICENSE` license identifier
- Adding or committing secrets (`.env`, `*.key`, tokens, cookies, private corpus dumps)
- Rewriting git history
- Attaching `node_modules` to releases
- Sending corpus text to a remote provider without an explicit trusted-config opt-in (the local MinSync embedder remains the zero-config default)
- Hard-coding provider credentials in config files or argv; store only environment-variable, keychain, or profile references
- Creating git worktrees (this clone is the isolation boundary)
- Adding a global wall-clock timeout to indexing, refresh, sync, or compaction operations (`lightfind index/refresh`, `minsync sync`, parsed-mirror refresh, etc.); large corpora and external volumes legitimately exceed arbitrary 10–30 minute limits and killing them mid-build wastes work and leaves orphaned staging artifacts (keep bounded timeouts only for interactive queries, probes, and per-file parse isolation)

### Required

`bun run check && bun run lint && bun run typecheck`, plus the tests that cover the change. Dependency or license-allowlist edits also need the supply-chain gate (`bun run supply-chain`).

### Ask first

A new runtime dependency, a license-allowlist change, SECURITY / GOVERNANCE / AI policy, an embedding backend change or its license, and P2P default changes.

## No Code Comments

- **Do not write code comments** (`//`, `/* */`, `#`, docblocks, inline explanations, section banners, change history, or `TODO` notes). Let clear names, small functions, and types speak for themselves.
- Put rationale, design context, and change history in commit messages or PR descriptions, never in source files.
- Only exception: machine-consumed directives strictly required by tooling or compilers (e.g., `@ts-expect-error`, `eslint-disable`, license headers).

## Git Workflow (binding)

This checkout is one of several independent clones. **Never create a git worktree** (`git worktree add` is forbidden).

### Before any PR review, PR work, or new feature

1. `git fetch origin`
2. `git checkout main && git pull --ff-only origin main`
3. Check out the work branch (`git checkout <branch>` / `gh pr checkout <n>` + `git pull --ff-only`, or `git checkout -b <branch>` from updated `main`). Never start from a stale branch or detached HEAD.

### After the work is finished

1. Commit and push **tracked** changes only (`git add -u`, then commit, then push). Do not wait for a per-session "please commit."
2. Never run `git add .` or `git add -A`. Add intentional new files explicitly by path; leave unrelated untracked files untouched. Never stage `.debug-journal.md`.
3. If there is nothing tracked to commit, skip commit/push.

### DCO sign-off (binding)

Every non-merge commit in a PR must carry a `Signed-off-by:` trailer matching the author or committer email (`.github/workflows/dco.yml`). Enable `.githooks` once per clone (`git config core.hooksPath .githooks`) or commit with `git commit -s`. Verify before pushing:

```bash
DCO_BASE_SHA=origin/main DCO_HEAD_SHA=HEAD node scripts/ci/check-dco.mjs
```

### Merging (binding)

Never merge a PR on your own initiative. Merge only when explicitly asked in the current session, using `gh pr merge <n> --squash --admin` when permitted (if `--admin` is not permitted, say so and stop).

## Developer Commands

- `make test` / `make test-all` — full test suite
- `make test-macos` / `make test-windows` / `make test-linux` — platform-specific suites (`test-linux` runs in Docker on `linux/amd64`)
- `make lint`, `make typecheck`, `make build`, `make ci` — validation and build targets

## Test Rules (binding)

Assert only what a machine consumes. Never assert that a sentence exists — a PR that adds prose assertions is sent back, not merged.

- **Allowed:** routing decisions, dispatcher tokens (tool names, tags, CLI flags, diagnostic codes), parsed frontmatter/YAML/JSON structure, conditional behavior, pipeline values and config defaults.
- **Forbidden:** asserting prompt/skill/README/doc wording, `toContain`/`toMatch` on prose sentences, snapshots of documentation prose, or `not.toContain("<old wording>")` guards.
- **No machine consumer, no test.** Pure prose/doc changes ship with no new test and must not break existing tests.

## Manual QA on a Shared Machine (binding)

Multiple clones and the maintainer's daily AutoRAG / Dazzi app share one global `~/.autorag` (`config.json`, `memory.json`, TUI sessions). Shared model cache lives at `~/.cache/im-not-llm/models`.

1. **Never touch real `~/.autorag`.** Never write, move, delete, `--force`, or "repair" anything under it.
2. **Isolate before every command.** Export `AUTORAG_HOME` and `AUTORAG_CONFIG` inside a temp `QA_ROOT` in every shell call (`--workspace` does **not** move config; `echo "$AUTORAG_CONFIG"` must point under `$QA_ROOT` before any write).
3. **Prefer Docker isolation:** `make qa-shell` (mounts only the repo, never host `HOME`) or `make e2e-live-docker E2E_ROOT="$PWD/scripts/live-e2e" E2E_DATASOURCES=local`.
4. **Leave host state alone:** never stop/restart processes you did not start (`inl serve`, Finder app, `autorag watch`), never modify native datasource stores, and verify `shasum ~/.autorag/config.json` before and after host QA.

Full live-E2E, MinSync live QA, and per-datasource harness procedures: [docs/contributing/manual-qa.md](docs/contributing/manual-qa.md).

## Core Architectural Invariants (binding)

- **Three core values:** (1) federate CLI-owned stores in place — never migrate user data into a central server; (2) zero-config local default via MinSync + `inl serve` (`google/embeddinggemma-2`); (3) fast, single-model agent loop.
- **Single Unified Retrieval & Reranking Core:** CLI/TUI (`AutoRAGAgent`), `AutoRAGLite`, MCP (`autorag.search`), `search_all_documents`, and Spotlight (`find`) must all share `RetrievalEngine` (`src/retrieval/engine.ts`), `retrieveMinSyncChannelUnion` (`src/minsync/channel-union.ts`), and `rerankCandidates` / `rerankCandidatesWithFallback` (`src/retrieval/rerank.ts`, preserving prose-less direct multimodal hits via `keepDirectHitsAfterRerank`). Never add surface-specific divergence or silent rerank skips. Narrowed single-datasource lookups pass `rerank: false` through the same engine.
- **No indexing during inference:** queries only read prebuilt indexes and never run `minsync sync`/`init`, mirror sync, lightfind builds, or auto-installs. MinSync is required (`MINSYNC_MIN_VERSION` in `src/minsync/version.ts`); missing/outdated `minsync` fails with `MinSyncRequiredError`.
- **Acting on user files:** only when asked; move to OS trash only (never permanent `rm`/`shred`/`find -delete`); report every change as `old path -> new path`; `refresh`/`watch`/`lite`/`setup`/`doctor` never mutate source documents; datasource native stores are read-only (`mode=ro`).
- **CLI-backed datasources:** spawn with their own native store (never force `--workspace`/`--config` unless configured); emit opaque slash-hierarchical identities (e.g. `/kakao/<instance>/chunks/<chunk>`), never fake OS paths; isolate failures per CLI; keep secrets external. Details: [docs/contributing/new-datasource.md](docs/contributing/new-datasource.md).
- **Error transparency:** surface underlying errors verbatim (exit codes, stderr, real filesystem paths) in diagnostics, `unsearched` reasons, and CLI output. Bounding length is fine; replacing with generic text or scrubbing paths is forbidden.
- **Output contract & citations:** the final answer is the last assistant reply (`stopReason: "stop"`); inline `[eN]` / `[file:<path>]` citations resolve against `EvidenceLedger`, and unmatched citations drop with `citation-without-result`.
- **Web tools privacy:** `web_search`/`web_fetch` leave the machine — never include private corpus text or secrets in web queries.
- **Releases (maintainers):** every `v*` or `legacy-v*` GitHub Release also gets one Announcements Discussion (`gh discussion create --repo Marker-Inc-Korea/AutoRAG --category Announcements`) after checking no duplicate exists; trim commit noise and keep secrets/local paths out.

## Reference Docs

- Architecture & source layout: [docs/contributing/architecture.md](docs/contributing/architecture.md)
- Development setup: [docs/contributing/development.md](docs/contributing/development.md)
- Manual QA & live E2E: [docs/contributing/manual-qa.md](docs/contributing/manual-qa.md)
- Adding a datasource: [docs/contributing/new-datasource.md](docs/contributing/new-datasource.md)
- CLI & configuration: [docs/reference/cli.md](docs/reference/cli.md), [docs/reference/configuration.md](docs/reference/configuration.md)
- Retrieval memory & LTR: [docs/retrieval/memory.md](docs/retrieval/memory.md), [docs/retrieval/learning-to-rank.md](docs/retrieval/learning-to-rank.md)
