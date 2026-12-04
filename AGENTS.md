# AutoRAG — Pi-Powered Personal Librarian Agent

## Guardrails

These bind every agent and human working in this checkout. Force is CI, CODEOWNERS, and the `main` rulesets; this file is the instruction. Do not flatten the rest of this map into these four boxes.

### Allowed

Edits inside `src/`, `test/`, `scripts/`, `skills/`, `internal-skills/`, and `docs/` that stay within the task.

### Forbidden

- Changing the `LICENSE` license identifier
- Adding or committing secrets (`.env`, `*.key`, tokens, cookies, private corpus dumps)
- Rewriting git history
- Attaching `node_modules` to releases
- Sending corpus text to a remote provider without an explicit trusted-config opt-in (remote embedders and rerankers are supported; the local MinSync embedder remains the zero-config default)
- Hard-coding provider credentials in config files or argv; store only environment-variable, keychain, or profile references
- Creating git worktrees (this clone is the isolation boundary)

### Required

`bun run check && bun run lint && bun run typecheck`, plus the tests that cover the change. Dependency or license-allowlist edits also need the supply-chain gate (`bun run supply-chain`).

### Ask first

A new runtime dependency, a license-allowlist change, SECURITY / GOVERNANCE / AI policy, an embedding backend change or its license, and P2P default changes.

## Git Workflow (binding)

This checkout is one of several clones of the same repository. Those clones are the isolation boundary. **Never create a git worktree.** Do not run `git worktree add`, do not create a linked checkout, and do not isolate a PR, review, or feature in a new worktree.

This section is the base workflow for this clone. If another agent skill, default, or habit (including worktree-based isolation) conflicts with it, follow this section.

### Before any PR review, PR work, or new feature

1. `git fetch origin`.
2. Update local `main` to match `origin/main` (`git checkout main` then `git pull --ff-only origin main`).
3. Check out the branch that belongs to the work, in this clone:
   - Existing PR or existing feature branch: `git checkout <branch>` (or `gh pr checkout <n>`), then sync that branch with its remote upstream (`git pull --ff-only`).
   - New feature: create the branch from the just-updated `main` (`git checkout -b <branch>`).
4. Only then edit, review, or test.

The work branch must be derived from latest `main`. Never start from a stale local branch, a leftover feature checkout, or detached HEAD.

### After the work is finished

Finished means the PR has been opened, or the review has been completed and no further edits remain in this checkout.

1. Commit and push **tracked** changes only (`git add -u`, then commit, then push). This is a standing request to commit at finish — do not wait for a per-session "please commit."
2. Do not add untracked files. `git add .` and `git add -A` are forbidden at this step. Untracked files stay untracked. If the finished work introduced new files that must ship, add those paths explicitly by name — never a recursive add of the working tree.
3. If there is nothing tracked to commit, skip commit/push.

### DCO sign-off (binding)

Every non-merge commit in a pull request must carry a `Signed-off-by:` trailer whose email matches the commit's author or committer email; the DCO check (`.github/workflows/dco.yml`, `scripts/ci/check-dco.mjs`) fails the PR otherwise. Sign-off is the default here:

1. Enable the hook once per clone: `git config core.hooksPath .githooks`. The committed `.githooks/prepare-commit-msg` then adds the trailer to every commit automatically; this clone is already configured.
2. If the hook is unavailable, sign explicitly: `git commit -s`, `git commit --amend -s`, or `git rebase --signoff <base>`.
3. Never finish a PR with an unsigned commit. To check before pushing: `DCO_BASE_SHA=origin/main DCO_HEAD_SHA=HEAD node scripts/ci/check-dco.mjs`.

Squash merges to `main` are still required, and force-pushing your own feature branch to fix sign-off is allowed (see CONTRIBUTING.md).

### Merging (binding)

Never merge a PR on your own initiative. Merge only when the user explicitly asks for it in the current session. When they do, and the `--admin` flag is available to the authenticated account, use it: `gh pr merge <n> --squash --admin`. If `--admin` is not permitted, say so and stop; do not work around branch protection by other means.

## Manual QA on a shared machine (binding)

The maintainer's machine is shared. Several AutoRAG clones on different branches and versions, and several checkouts of the AutoRAG Electron Finder app, are developed **at the same time** by different agent sessions. All of them read one global AutoRAG home: `~/.autorag` (`config.json`, `memory.json`, TUI sessions). im-not-llm's model cache is separate and shared at `~/.cache/im-not-llm/models`. The Electron app searches with whatever `~/.autorag/config.json` says, and so does the maintainer's real daily AutoRAG usage.

That home belongs to the maintainer, not to your task. Every write your QA makes there silently changes every other clone, every app checkout, and the real setup. This already happened more than once: an ad-hoc QA step ran `autorag init --workspace "$TMP" --search-paths "$TMP/docs" --force` with no `--config` and no `AUTORAG_HOME`. `--workspace` does not move the config, so `--force` replaced the real `~/.autorag/config.json`. It dropped every configured datasource and pointed search at a temp directory that was deleted minutes later. From then on, every search on the machine, the desktop app included, failed with `AutoRAG search root does not exist: /var/folders/.../tmp.XXXX/docs` (#1743).

Rules for every manual QA, live check, and ad-hoc CLI or `AutoRAGAgent` run:

1. **Never touch the real `~/.autorag`.** Do not write, move, delete, or `--force` anything under it, and do not "fix" or "clean up" it. Reading is allowed only when the task needs it. If you think it is wrong, report it; never repair it.
2. **Isolate before the first command.** Create one temp root and point *both* AutoRAG variables at it. Export them in the same shell that runs every `autorag` / `node dist/cli/index.js` / `bun run src/cli/index.ts` command and every script that constructs `AutoRAGAgent`:

   ```bash
   QA_ROOT="$(mktemp -d)"
   export AUTORAG_HOME="$QA_ROOT/.autorag-home"
   export AUTORAG_CONFIG="$AUTORAG_HOME/config.json"
   mkdir -p "$QA_ROOT/docs" "$AUTORAG_HOME"
   ```

   A tool that starts a fresh shell per call (an agent `bash` tool, `tool.bash`, `Bun.$`, `spawn`) does not inherit a previous call's `export`. Repeat the exports in each call, or pass them through `env`.
3. **`--workspace` is not isolation.** It moves the workspace only. The config path comes from `--config`, then `AUTORAG_CONFIG`, then `$AUTORAG_HOME/config.json`, then `~/.autorag/config.json`. Never run `autorag init --force` (or anything else that writes config) unless `AUTORAG_CONFIG` or `--config` points inside your temp root.
4. **Check before you write.** Right before the first command that writes config, confirm the target is yours: `echo "$AUTORAG_CONFIG"` must print a path under `$QA_ROOT`. If it is empty or under `$HOME/.autorag`, stop.
5. **Leave other state alone.** Do not stop, restart, or reconfigure processes you did not start. That includes other clones' `inl serve` daemons and dev servers, a running Finder app, and `autorag watch` / refresh daemons. Do not edit crontabs or launch agents, and do not touch native datasource stores (see the live-E2E section). Use free ports rather than fixed ones.
6. **Prove it and clean up.** Hash the real config before and after the run (`shasum ~/.autorag/config.json`). The two hashes must match; record both in the task evidence. Then remove only your own `$QA_ROOT` and the processes you started.

The fixed live-E2E runner below is clone-local, but host execution still exposes the
host process and filesystem to ad-hoc mistakes. Use the Docker entry points for the
supported manual-QA boundary:

```bash
# Interactive manual-QA shell. Only the repository is mounted; host HOME is not.
make qa-shell

# Bootstrap the fixture root once, then run the live workflow in Docker.
export AUTORAG_LIVE_E2E_ROOT="$PWD/scripts/live-e2e"
node scripts/live-e2e/runner.mjs bootstrap --root "$AUTORAG_LIVE_E2E_ROOT"
make e2e-live-docker E2E_ROOT="$AUTORAG_LIVE_E2E_ROOT" E2E_DATASOURCES=local
```

The container sets an ephemeral `HOME`, `AUTORAG_HOME`, and `AUTORAG_CONFIG`,
bind-mounts this clone at `/workspace`, and does not mount the host `~/.autorag`
or native datasource stores. Only the model credential allowlist in `QA_MODEL_ENV`
is forwarded; set it empty (`QA_MODEL_ENV=`) to forward no credentials at all.
The live runner starts a shared im-not-llm `inl serve`/`minsync serve` daemon for the run, checks its `/health`
endpoint for `Qwen/Qwen3-Embedding-0.6B` at 1024 dimensions, and stops it after
the run. Use `QA_PLATFORM` and `QA_MODEL_ENV` to select a supported architecture
or credential allowlist.
The live target keeps runner state inside the clone's `.autorag-e2e` directory;
evidence remains in the mounted clone under `.omo/evidence`.

`autorag init --force` also refuses to replace an existing implicit home config.
Use `--config <path>` or `AUTORAG_CONFIG=<path>` when replacement is intentional.
First-time implicit initialization remains allowed.

The QA image is based on Ubuntu 26.04 so current Linux MinSync release assets
(built against glibc 2.43) run against the image's glibc; `make test-linux` continues to use the existing
Java 17 CI image. Native-store lanes are expected to skip inside the isolated
container unless their stores are deliberately provisioned inside it; never
mount a real host home to make a lane pass.
## Releases

Publishing the GitHub Release is not the announcement. People watching Discussions do not see the release feed. Every release also gets one Discussion in the **Announcements** category, with the same user-facing notes.

This applies to both tags:

- `v*` — AutoRAG 2.0, published by `.github/workflows/release.yml`
- `legacy-v*` — legacy Python, published by `.github/workflows/publish.yml`

After the release exists:

1. Search first. If an Announcements discussion for that tag already exists, comment on it. Do not open a second one.
   `gh discussion list --repo Marker-Inc-Korea/AutoRAG --category Announcements --search "vX.Y.Z"`
2. Post the user-facing notes (what changed, who it affects, upgrade steps) and link the tag:
   `gh discussion create --repo Marker-Inc-Korea/AutoRAG --category Announcements --title "AutoRAG vX.Y.Z" --body-file notes.md`
   Use `AutoRAG Legacy legacy-vX.Y.Z` as the title for a legacy tag.
3. Generated notes from commits are the source, not the post. Trim commit noise before posting.
4. Keep corpus text, secrets, tokens, cookies, and machine-local paths out of both the release notes and the discussion.

This is a maintainer step when cutting a release. It is not a requirement on contributor pull requests.

## Developer Commands

The repository root includes a `Makefile` for AutoRAG 2.0 validation:

- `make test` / `make test-all` — run the complete test suite.
- `make test-macos` — run the complete suite and require a macOS host.
- `make test-windows` — run the complete suite on a Windows host.
- `make test-linux` — run lint, typecheck, the complete suite, and build in a Docker container.
- `make lint`, `make typecheck`, `make build` — run individual checks.
- `make ci` — run the normal local lint, typecheck, complete test, and build sequence.

## Test rules (binding)

Assert only what a machine consumes. Never assert that a sentence exists. This binds authors and
reviewers alike: a pull request that adds a prose assertion is sent back, not merged.

| Allowed (machine-consumed) | Forbidden (prose) |
|---|---|
| A routing decision the code branches on | Any sentence, phrase, or paragraph of a prompt, skill, README, or doc |
| A dispatcher token: tool name, tag (`<agent-identity>`), section marker, CLI command or flag, diagnostic code | A snapshot of rendered prompt, skill, or README prose |
| Parsed frontmatter fields (`name:`, `description:`) and other YAML/JSON structure, including a routing-bearing fragment of a `description` that a skill router dispatches on | `toContain` / `toMatch` checks of documentation wording |
| Conditional behavior the code enforces (skill loaded → tool present; `verbose=false` → directive absent) | A `not.toContain("<old wording>")` guard against a sentence that no longer exists |
| Values that flow through a pipeline: fixture content a retrieval method returns, scope paths, config defaults | Asserting how a doc explains a feature instead of asserting the feature |

- **No machine consumer, no test.** If nothing parses, routes on, or executes the text, write no test
  for it and say so in the pull request.
- **A pure prose change ships with no new test** and needs no test change: rewording a prompt, skill,
  README, or doc must not break a test.
- **Guard the behavior, not its description.** To keep a documented default honest, assert the code
  (the constant, the normalized config, the CLI's JSON output), not the sentence that describes it.

## Fixed live-E2E environment (the supported procedure)

Use the latest checkout's explicit, clone-local environment. Each clone owns its
`.autorag-e2e` state, so five independent clones may run concurrently without
sharing mutable state. Do not point two clones at the same `E2E_ROOT`.

The live-E2E environment is coupled to AutoRAG's behavior. When a change
modifies AutoRAG's major behavior or features — the agent tool surface,
retrieval methods, datasource skills, MinSync/embedding configuration, result
source identity rules, or the output contract — review whether the live-E2E
environment must change too (`scripts/live-e2e/`, `test/live-e2e/`, the corpus
manifest, preflight gates, and this procedure). A behavioral change that
invalidates the existing cold/warm QA evidence requires regenerating that
evidence; do not treat stale green evidence as proof for the new behavior.

Prerequisites:

- Node.js 24+, Bun, and the repository dependencies (`bun install --frozen-lockfile`).
- A bootstrapped corpus root. Bootstrap is explicit; live targets never create
  one implicitly:
  `export AUTORAG_LIVE_E2E_ROOT="$PWD/scripts/live-e2e"`
  `node scripts/live-e2e/runner.mjs bootstrap --root "$AUTORAG_LIVE_E2E_ROOT"`
- MinSync 0.4.12 or newer on `PATH`. The runner starts a loopback `inl serve`/`minsync serve` daemon
  for the run and stops it afterwards; no manual Ollama serve, TEI adapter, or
  model pull is required. The Docker QA image (`scripts/ci/qa.Dockerfile`) ships
  the pinned, sha256-verified `minsync` release, so `make e2e-live*` needs
  nothing on the host. MinSync publishes a Linux build for x86_64 only, so that
  image is `linux/amd64` (the default `QA_PLATFORM`); on an Apple Silicon host
  it runs under emulation, and building it for arm64 fails with that reason.
  Bump `MINSYNC_VERSION`/`MINSYNC_SHA256` in the Dockerfile with
  `MINSYNC_VERSION` in `src/minsync/installer.ts`.
- `OPENAI_API_KEY` and `AUTORAG_OPENAI_API_KEY` unset. Embeddings stay local
  during live E2E: do not configure a remote `minSync.embedder` endpoint or
  send corpus text off the machine.

Run the cold path (fresh runner state and core local-file/MinSync verification):

```bash
make e2e-live-cold E2E_ROOT="$AUTORAG_LIVE_E2E_ROOT"
```

Run the warm path (reuse the same clone-local state after a successful cold run):

```bash
make e2e-live E2E_ROOT="$AUTORAG_LIVE_E2E_ROOT"
```

Datasource lanes run by default: with no `E2E_DATASOURCES` override the runner
executes the `local` lane, the self-contained `obsidian` vault lane, and every
native CLI lane (lazykatok, discrawl, wacrawl, telecrawl, slacrawl, lark,
notcrawl, and mailcrawl).
`E2E_DATASOURCES` only narrows this default (e.g. `E2E_DATASOURCES=local`
skips native lanes entirely). The summary separates the core MinSync result
(`commandsSummary.core`) from `datasourceLanes`. Native lanes whose CLI or
native store is missing are `SKIP` with a reason. An installed/configured
lane whose native check fails, including a successful harness without a valid
source-native identity, is `FAIL`; `SKIP` is never reported as PASS. On a
host where a native store genuinely exists, its lane must run and PASS —
leaving it `SKIP` by narrowing `E2E_DATASOURCES` is a QA gap, not a green
run. Native lanes are expected to remain `SKIP` only when no native store is
configured.
Native stores, profiles, and keychains remain owned by their CLIs: the runner
does not copy datasource data or force an AutoRAG workspace. Native datasource
references and setup details are in `docs/contributing/manual-qa.md` and the
individual scripts under `scripts/manual-qa/`, including the real lazykatok harness
at `scripts/manual-qa/run-qa-lazykatok-live.ts`.

Evidence is written to `.omo/evidence/task-6-fixed-live-e2e-environment.json`
for this task and to the runner result directory (by default
`.omo/evidence/live-core-cold/result.json` or `live-core-warm/result.json`).
Diagnostics and error text are reported verbatim, including absolute paths and
CLI stderr: an operator searching their own machine must be able to debug a
failure from the output alone. Assert local retrieval sources are absolute and readable; assert
native datasource results retain source-native identities such as
`/kakao/<instance>/chunks/<chunk>` (opaque slash-hierarchical, not an OS path),
not a retired `kakao:<chat>/<sender>/<chunk>` scheme and not a fake OS-absolute
filesystem path.

Cleanup is limited to runner-owned state. The cold command removes and rebuilds
`.autorag-e2e`; for manual cleanup, run `rm -rf .autorag-e2e` from this clone
only. Leave lazykatok, discrawl, crawler, and mailcrawl
native stores untouched.
Record the cleanup receipt in the task evidence; never stage `.debug-journal.md`.

## Required MinSync Live QA

When validating local-file retrieval changes, run a real semantic query
through the shared embedder. The local MinSync backend is the default; a remote
embedding service is used only when the operator explicitly configures
`minSync.embedder`.

The default product path uses MinSync's Qwen3-Embedding-0.6B engine (1024
dimensions; queries carry Qwen3's `Instruct: …\nQuery:` header, passages are
raw). Vectors come from a loopback
`inl serve` daemon. When none answers and `minSync.autoInstall` is not
`false`, `autorag setup` starts one (`inl serve`, falling back to
`minsync serve`) and the shared embedder starts one on demand;
`autorag status` only probes. The operator can also run
`inl serve --idle-timeout 0` (launchd/systemd, see
`docs/indexing/embedding-backends.md`) or press Ctrl+Shift+E in the TUI.
`autorag setup` and `autorag status` report the resolved
`embedding.backend` (`daemon` or `remote`) with the provider,
model, and dimension, or why none is alive.

Run the isolated experiment. Both AutoRAG variables point inside the temp workspace, so `init --force` cannot reach the shared `~/.autorag` (see the manual-QA rules above):

```bash
WORKSPACE="$(mktemp -d)"
export AUTORAG_HOME="$WORKSPACE/.autorag-home"
export AUTORAG_CONFIG="$AUTORAG_HOME/config.json"
mkdir -p "$WORKSPACE/docs" "$AUTORAG_HOME"
printf '%s\n' \
  'Refund exceptions require director approval before payout.' \
  'Finance acknowledged the policy in the July review.' \
  > "$WORKSPACE/docs/refund-policy.txt"

cd "$WORKSPACE"
# Init with the default local MinSync embedder
autorag init \
  --search-paths "$WORKSPACE/docs" \
  --force

autorag refresh --method parsed,minsync --json
autorag search --json "semantic question about refund approval"
```

The QA gate is not complete until all of the following are observed:

1. `autorag refresh --method minsync` exits successfully and
   `.minsync/cursor.json` exists under the workspace.
2. The semantic query returns a hit for the fixture document.
3. AutoRAG maps that hit to an OS-absolute original `source` path.
4. `fs.existsSync(source)` and reading `source` succeed.
5. The run used a local backend (`daemon`), with no remote
   `minSync.embedder` endpoint configured.

If MinSync is missing, no daemon answers and none can be started
(`embedder-unavailable`), or MinSync reports a semantic failure, report
the exact blocking diagnostic and do not claim live MinSync verification.

### Legacy/manual variant (Ollama + TEI adapter)

For an existing workspace pinned to Ollama's EmbeddingGemma (768 dimensions),
keep the adapter available as a manually-started sidecar:

```bash
ollama pull embeddinggemma:latest
ollama serve
OLLAMA_EMBEDDINGS_URL=http://127.0.0.1:11434/api/embeddings \
  python3 scripts/manual-qa/ollama-tei-adapter.py
```

Then initialize the workspace explicitly with the TEI endpoint, in the same shell that exported `AUTORAG_HOME` and `AUTORAG_CONFIG` above:

```bash
cd "$WORKSPACE"
autorag init \
  --search-paths "$WORKSPACE/docs" \
  --embedder-id tei:embeddinggemma:latest \
  --embedder-base-url http://127.0.0.1:18080 \
  --embedder-dimension 768 \
  --minsync-max-chunk-size 1000 \
  --force
autorag refresh --method parsed,minsync --json
autorag search --json "semantic question about refund approval"
```

The adapter translates MinSync's `POST /embed` request to Ollama's
`POST /api/embeddings` request and returns the TEI response shape (a bare JSON
array of embedding arrays). Do not use this variant as a fresh-install
requirement or as an implicit fallback from the MinSync embedder.

Docker can reproduce the Linux job on macOS, Linux, or Windows hosts. The
`test-linux` target uses an isolated container volume for `node_modules`, so it
does not replace host-native dependencies, and pins `linux/amd64` to match
GitHub's Ubuntu runner. Windows
containers require a Windows kernel, so Windows compatibility is run natively
from Git Bash/MSYS2 with `make test-windows` (or directly with
`bun run test:windows`) and verified by the `windows-latest` GitHub-hosted
runner.

## Purpose

AutoRAG is a **personal librarian agent** that assists the user's everyday office work. It finds what is in the user's **documents, mail, chats, notes, and cloud drives** — PDFs, wikis, notes, research papers, knowledge bases, and any unstructured text corpus — and, in local sessions, acts on the user's own files when asked. It is a customized [Pi](https://github.com/earendil-works/pi-mono) agent: the Pi agent loop configured into a librarian, used through one library/programmatic API (and a thin CLI).

Searches run in one agent loop: the librarian chooses retrieval methods, reads source files directly, judges the evidence, and curates structured results. The model and provider come from the user's authenticated runtime; the distributed package does not assume a private provider.

AutoRAG itself is the specialized librarian agent. It uses one configured
model for the whole search loop, so model selection should favor reliable tool
calling and structured output. High TPS and low first-token latency improve
interactive search speed because retrieval commonly spans several model turns;
they do not make the underlying BM25, MinSync, Jikji, filesystem, or indexing
operations faster.

**Primary target**: non-code document retrieval (manuals, legal docs, internal wikis, meeting notes, research literature).
Code repositories work too. AutoRAG's value is in the exploration + retrieval methods + curation layer that sit *on top* of raw search.

## Product Positioning

Three core values drive every design decision. Features and PRs that conflict
with any of them should be rejected or reshaped:

1. **Never migrate your data to search it.** AutoRAG federates CLI-owned
   stores (lazykatok, discrawl, msgvault, …) in place. No forced
   ingestion into a central index, no third-party server holding a copy of
   the corpus. Results carry source-native identities
   (`/kakao/<instance>/chunks/<chunk>`), and secrets
   stay with the tool that owns them.
2. **Just works — no RAG degree required.** A non-developer installs it and
   it works: minimal configuration, no pipeline tuning, no vector-DB
   operations, no OpenAI keys. The local MinSync embedder (Qwen3-Embedding-0.6B)
   and MinSync auto-install handle the "RAG plumbing" invisibly.
3. **Fast by design.** One configured model owns the whole loop; retrieval
   runs locally over MinSync CDC chunks (BM25 / vector / hybrid); interactive
   search is optimized for low latency across several model turns.

Rationale for value 1 comes from the competitive landscape study
(see `docs/contributing/design-notes.md`): MCP-native, local-first, and
hybrid retrieval are commoditized, while harness-free federation with
source-native provenance is the durable differentiator.

### Acting on the user's files

The librarian is not read-only. In local sessions it may organize, create, and
modify the user's files when the user asks: rename, move, copy, create folders,
write new files, edit or replace existing files, and move files to the OS trash
(`src/agent/system-prompt.ts`, "Local File Organization"). The boundaries are:

- **No permanent deletion.** Never `rm`, `shred`, or `find -delete`. Deletion
  goes to the OS trash. Overwriting an existing file is allowed when the user
  asks for it.
- **Every change is reported** as old path → new path in the answer, so "undo
  that" works from the conversation alone.
- **Only when asked.** Retrieval, answering, and curation never modify files on
  their own.
- **The organize turn's rules are a packaged skill.** When Jev routes a request
  to `organize`, the turn loads `internal-skills/organize/SKILL.md` as a
  `<skill name="organize" location="autorag-skill://organize">` invocation
  (plan first, never overwrite, trash instead of deleting, confirm with a
  listing, report every change as old path → new path) and its prompt names the
  tools to use while keeping retrieval, datasource, and web search out of the
  turn. No route changes the session's active tool set, so the prompt and the
  skill are what scope the work. If the skill cannot be loaded, the run falls
  back to `local` with an `organize-skill-unavailable` diagnostic.
- **Indexing is separate.** `refresh`, `watch`, `lite`, `setup`, and `doctor`
  never modify source documents; they write only under the workspace
  `.autorag/` directory, Jikji's central store, and `~/.autorag`. Agents that
  install, configure, or repair AutoRAG (Claude Code, Codex, …) follow that
  rule; it is a statement about those procedures, not a limit on the librarian.
- **Datasource native stores are owned by their CLIs.** AutoRAG reads them
  (the sidecar opens crawler archives `mode=ro`) and never deletes or rewrites
  them; rebuilding is the owning CLI's job.
- **Acting on external systems** (sending mail or messages, creating calendar
  events, writing to a SaaS) needs its own design for credential location,
  explicit user approval, and an audit trail before it ships. Secrets still
  stay with the tool that owns them.

## New CLI-backed datasource

External datasource CLIs (lazykatok, discrawl, slacrawl,
crawlers) are driven **directly** with their own native stores. There is no
AutoRAG-managed workspace/config forcing and no bash gate: the agent may run
these CLIs through `bash` as well as through the datasource tools.

Contributors and agents adding a CLI-backed datasource must:

- spawn the CLI with its own default store; never force
  `--workspace`/`--config`/env into an empty AutoRAG-managed directory unless
  the operator explicitly configured a workspace path;
- keep result sources as opaque slash-hierarchical datasource identities
  (e.g. `/kakao/<instance>/chunks/<chunk>`), never OS-absolute fake filesystem
  paths the agent could mistake for local files; they are not OS paths and
  must not be passed to `bash`/`cat`;
- provide a datasource skill with native command examples and `<binary>
  --help` guidance so the agent understands which CLI backs the datasource;
- keep failure isolation per CLI (one failing CLI degrades to diagnostics and
  an `unsearched` entry, never crashes the search loop);
- report failures verbatim: a retrieval method that cannot answer throws the
  CLI's own error (failure kind, exit status, stderr) instead of returning an
  empty result set, so the caller sees why the source was not searched;
- retain small, focused guards where they matter (e.g. discrawl's user-token
  rejection);
- add focused tests and live manual QA where a local store exists before
  registering the datasource.

Secrets must remain external: store only environment-variable, keychain, or
profile references, and never persist tokens, cookies, passwords, or refresh
credentials into config files or argv snapshots. This is about where
credentials live, not about muting errors — diagnostics and CLI stderr are
never scrubbed or suppressed on the way to the operator.

## Error Transparency

Errors belong to the user, not to the agent. Retrieval, refresh, and datasource
failures surface the underlying text verbatim — exit codes, stderr, and real
filesystem paths included — in diagnostics, `unsearched` reasons, and CLI
output. Do not classify a failure into a fixed enum in place of its message, do
not replace it with a generic sentence, and do not drop it because it contains a
path. Bounding runaway output by length is fine; suppressing content is not.

## Why AutoRAG Exists

Raw search tools return file paths and matching lines. A human still has to open each file, read the context, decide what's relevant, and synthesize an answer. AutoRAG eliminates that entire workflow:

1. **Search** across multiple retrieval methods (MinSync sparse/vector/hybrid, datasource skills — pluggable)
2. **Read** promising source files directly with the built-in bash tool
3. **Judge and curate** — extract key insights, resolve conflicts, and assess freshness
4. **Deliver** numbered knowledge units grounded in the sources
5. **Remember** — keep the evidence Jev judged to support the answer, and recall similar past questions next time

The loop exists to serve the three core values above: it searches data where
it already lives (value 1), hides the retrieval plumbing behind curated
answers (value 2), and keeps the default retrieval path local and
latency-sensitive (value 3).

## Agent Tools

The librarian agent owns the full workflow:

| Tool | What it does | When to use |
|------|-------------|-------------|
| `bash` | Filesystem discovery and document reading with real paths (`ls`, `find`, `grep`, `cat`, etc.) | Direct source verification |
| `jikji_find` | Runs `jikji find ROOT "query"` and returns a policy-aware answer pack | Optional local discovery |
| `everything_search` | Windows only: instant file/folder name, extension, path, size, and date search over the configured search roots through the bundled voidtools Everything + ES | Locating files by name before reading them |
| `fsearch_search` | macOS/Linux only: instant file/folder name, extension, path, size, and date search over the configured search roots through the user's fsearch-cli (FSearch) database + watch daemon; degrades to a slow filesystem walk when fsearch-cli is not installed | Locating files by name before reading them |
| `search_all_documents` | Fan-out across configured retrieval methods and merge/rank candidates. Takes `{ query, topK?, scope?, since?, until? }`; `since`/`until` are an ISO-8601 time window `[since, until)` (see "Time windows" in `docs/datasources/search-semantics.md`) | Combined retrieval |
| `semantic_search_local_docs` | MinSync semantic/vector retrieval over parsed mirrors | Semantic retrieval |
| `search_datasource_<name>` | Search one datasource connection only; one tool is generated per configured connection (e.g. `search_datasource_discord`, `search_datasource_kakao_work`) and spawns no other datasource CLIs. Takes `{ query, topK?, scope?, since?, until? }`. This is the only datasource search surface — use it instead of any fan-out datasource tool | Targeted single-datasource retrieval |
| `check_memory` | Look up judged evidence from this conversation, similar past questions (hybrid BM25 + vector), and long-term insights | Advisory reference before searching |
| `load_datasource_skill` | Load instructions for a configured datasource skill | Datasource-specific searches |
| `scan_duplicate_documents` | Read-only dupey scan of configured local document roots | Duplicate-family review |
| `web_search` | Internet web search through the oh-my-pi-style provider chain; credential-free by default, keyed providers via env vars with quota-fallback | Current/public web information |
| `web_fetch` | Fetch a public http(s) URL and render it as markdown/text | Reading pages found via `web_search` or known URLs |

There is no `lexical_search_local_docs` tool. BM25 runs inside MinSync (and some datasource methods) and is reached through `search_all_documents`.

`web_search`/`web_fetch` are ported from oh-my-pi's web module: a credential-free-only provider chain — model-native search reusing the agent's own model credentials (`gemini`/`anthropic`/`codex`/`xai`), the anonymous `perplexity` ask endpoint, Parallel's keyless MCP (`parallel`), then the scraped engines (`startpage`/`duckduckgo`/`ecosia`/`google`/`mojeek`, plus the `public` fan-out aggregate) with headless-browser escalation for bot challenges — where quota, auth, and bot-challenge failures automatically fall back to the next provider. No API key or signup is required; a self-hosted `SEARXNG_ENDPOINT` is the only env-gated, explicitly-advanced option. Web queries leave the machine: never include private corpus content or secrets in them.

## Architecture

```
Agent Tools                 AutoRAGAgent (customized Pi agent)
┌──────────────────┐       ┌──────────────────────────────────┐
│ bash / jikji_find │       │ Retrieval Memory (judged evidence)│
│ search_all_docs   │  ───▶ │ Curation Layer (LLM extraction)   │
│ semantic_search   │       │ check_memory (advisory reference) │
│ search_datasource │       │ Datasource Skills (ext. stores)   │
│ scan_duplicates   │       │ Retrieval Registry (pluggable)    │
│                   │       │ Result Merger (cross-method)      │
└──────────────────┘       └──────────────────────────────────┘
```

## Retrieval Methods

AutoRAG is designed for **multi-method retrieval** — different methods for different document types:

| Method | Status | Best for |
|--------|--------|----------|
| BM25 (keyword) | Active | MinSync lexical ranking over shared CDC chunks from parsed mirrors |
| MinSync vector (semantic) | Active | Incrementally indexed semantic retrieval over the same MinSync chunks |
| Hybrid (vector+BM25) | Active | MinSync hybrid mode over the same canonical chunk IDs |
| Datasource skills | Active | External server-configured sources (e.g. KakaoTalk via `lazykatok`) |
| Vector (other backends) | Planned | Other dense-document backends, "find similar to X" |

### Single Unified Retrieval & Reranking Core (binding)

CLI/TUI (`AutoRAGAgent`), `AutoRAGLite` (`autorag lite retrieve`), MCP (`autorag.search`), `search_all_documents`, and Spotlight (`find`) **must all share one retrieval and reranking core** so every surface delivers identical retrieval quality:

- **One pipeline (`RetrievalEngine` in `src/retrieval/engine.ts`)**: `retrieve()` and `retrieveSelected()` both execute the exact same pipeline. `AutoRAGAgent.retrieveWithDiagnostics()` and `searchSingleDatasourceDocuments()` delegate to `this.getRetrievalEngine()` (sharing `this.methodRegistry`) rather than duplicating `ParallelRetriever` / `ResultMerger` / reranking loops.
- **One multi-channel MinSync union (`retrieveMinSyncChannelUnion` in `src/minsync/channel-union.ts`)**: when a reranker is active, both `AutoRAGAgent.prefetchMinSyncCandidates()` and `MinSyncHybridMethod` (`options.forRerank === true`) query the active MinSync channels independently (`vector`, `sparse`, and ready `bm25`) at wide candidate depth (`DEFAULT_RERANK_CANDIDATE_TOP_K`, default 100) and rank-interleave them before reranking instead of pre-cutting via RRF. Without a reranker, MinSync's native `hybrid` RRF runs directly.
- **One reranking step (`rerankCandidates` / `rerankCandidatesWithFallback` in `src/retrieval/rerank.ts`, backed by `keepDirectHitsAfterRerank` in `src/minsync/media-hit.ts`)**: every reranked surface reorders only candidates that carry prose and preserves every prose-less direct multimodal hit (standalone image without a visual mirror, audio window, or video window) after the reranked text candidates.
- **No surface-specific divergence**: do not add separate search pipelines, skip reranking silently in `AutoRAGLite` / MCP `autorag.search`, or copy rerank/multimodal preservation logic per surface. Narrowed single-datasource lookups (`searchSingleDatasourceDocuments` and MCP `autorag.search_datasource_<id>`) explicitly pass `rerank: false` through the same engine. Any change to candidate pooling, channel union, reranking, or direct-media preservation must be made once in this shared core.

The `RetrievalMethodRegistry` and `ResultMerger` are live: configured methods are registered and routed through `ParallelRetriever` + `ResultMerger`. New methods implement the `RetrievalMethod` interface and plug into the same pipeline. Plain-directory content search is handled directly through the agent's `bash` tool.

Jikji is intentionally not a retrieval method. It is an optional local-discovery layer: AutoRAG calls `jikji find ROOT "query" --json` through `jikji_find`, parses the upstream answer pack, and exposes `handoff_action`, `tool_call_policy`, and `agent_should_not_rerank` to the librarian. Direct `bash` reading remains available so Jikji never prevents source verification. `prepare`/`refresh` remain for indexing only and do not answer queries directly.

Datasource skills are retrieval-method factories plus indexing hooks for external, server-configured data sources. They remain inside the same pipeline — `RetrievalMethodRegistry` → `ParallelRetriever` → `filterDatasourceScope` → `ResultMerger`. Every connected datasource is searchable: a generated `search_datasource_<id>` tool exposes `{ query, topK?, scope?, since?, until? }`, where `scope` is ordinary per-query path filtering, `topK` bounds candidates, and `since`/`until` narrow to a time window (inclusive/exclusive ISO-8601; composes with `scope`, never widens a datasource's configured reach). There is no datasource fan-out tool: every configured connection gets its own tool, and `search_all_documents` already spans every retrieval method including datasources. Results are not redacted — traceability is preferred over opacity, so pair AutoRAG with a local LLM when privacy matters.

CLI-backed datasources own their archive, lexical index, and vectors: KakaoTalk through the external `lazykatok` CLI, and **Discord** through the external [`discrawl`](https://github.com/openclaw/discrawl) CLI. AutoRAG only spawns them and maps results. AutoRAG never reads KakaoTalk databases directly; failures surface as diagnostics, and remote embedding egress settings are rejected before the CLI is spawned.

External crawler-backed skills cover **WhatsApp** (wacrawl), **Telegram** (telecrawl), **Slack** (slacrawl), and **Notion** (notcrawl); each crawler owns its archive, sync, credentials, and FTS search while AutoRAG provides bounded process execution, diagnostics, and retrieval mapping. The remaining connector-backed datasource skills use the shared framework (`src/datasource/connector.ts`, `chunk-store.ts`, `connector-skill.ts`): **GitHub**, **Google Drive**, **Obsidian** (vault indexed by MinSync in its own workspace: incremental + BM25 + semantic), and **RSS/news**. Gmail, IMAP, Maildir, and static `.eml`/`.mbox` mailbox retrieval is provided by **mailcrawl**. Results remain traceable. Manual QA harnesses live in `scripts/manual-qa/` (see `docs/contributing/manual-qa.md`).

## Directory Access

The AutoRAG librarian navigates document collections directly with `bash`, using real paths for discovery and reading. Retrieval tools return bounded candidates; the librarian opens the source material, assesses sufficiency and freshness, resolves conflicts, and ends with its final answer as a plain assistant reply.

Model authentication stays with the configured provider or authenticated local runtime; corpus indexes remain workspace-local under `<workspace>/.autorag`.

- **Tool surface** — the librarian owns `bash`, `check_memory`, `jikji_find`, `everything_search` (Windows), `fsearch_search` (macOS/Linux), `search_all_documents`, `semantic_search_local_docs`, one `search_datasource_<id>` tool per configured datasource connection, `load_datasource_skill`, and `scan_duplicate_documents`. There is no answer-emitting tool: the fast first answer and the final answer are ordinary assistant messages.
- **Parsed mirrors** — `AutoRAGAgent.refresh()` parses supported files from configured source directories into `.autorag/parsed`; MinSync indexes those parsed mirrors (sparse and dense).
- **Document parsing** — `kordoc` is the default parser for `.hwp`, `.hwpx`, `.hml`, `.hwpml`, `.pdf` and `.docx`; it runs in-process (no Java, no subprocess) and keeps nested tables. Workbooks (`.xlsx`, `.xlsm`, `.xlsb`, `.xls`, `.ods`) go to the SheetJS spreadsheet parser and `.csv`/`.tsv` to the CSV parser, both in-process, and every value stays next to its labels. `.pptx`, `.eml` and plain text keep their own parsers. kordoc failures surface as `ParseError` with kordoc's own code and message verbatim, and kordoc warnings become `parser-warning` diagnostics.
- **Global language setting** — one `languages` list (config `languages`, `--languages`, or `AUTORAG_LANGUAGES`; default `["ko", "en"]`) describes the corpus. Accepted tags are curated in `src/language.ts` because every tag must map to a Tesseract traineddata code. Format parsing is language-agnostic; `languages` only selects the OCR engine when `parserOptions.ocr.enabled` is true: all-`ko`/`en` uses kordoc's built-in PP-OCRv5, any other tag injects Tesseract (all languages joined, e.g. `kor+jpn`) as kordoc's OCR provider. kordoc is the single owner of scanned PDF pages and `.png .jpg .jpeg .webp` images; image extensions are registered only while OCR is enabled, because kordoc OCRs every image it is handed. `.bmp`/`.tiff` are unsupported by kordoc and not claimed. OCR stays opt-in, so a default refresh downloads no recognition model. Tesseract traineddata is cached under `<workspace>/.autorag/models/tessdata` (`ocr.cachePath` overrides), never the working directory.
- **MinSync sparse retrieval** — MinSync 0.6 replaced BM25 with SPLADE (`nlpai-lab/KURE-Sparse-nano`); the MinSync methods query `--mode sparse` / `hybrid` / `vector` and need no tokenizer library (Kiwi is gone). `src/minsync/version.ts` sets the floor `MINSYNC_MIN_VERSION = 0.6.0`: an older `minsync` on PATH is skipped, an older cached one is replaced by the installer, and a query with no usable binary fails with `MinSyncRequiredError` naming the version. A BM25-era workspace has its `[lexical]` table removed on the next refresh and MinSync migrates the index in place (dense vectors kept). Exact identifiers among many look-alike documents rank worse than with BM25; the system prompt points the model at a bounded `grep` for those. `minSync.embedder.id: "none"` (`SPARSE_ONLY_EMBEDDER_ID`) is a sparse-only index: `minsync init --embedder none`, every MinSync method (and Obsidian) queries `--mode sparse` and describes itself as `sparse`, `createEmbedderFromConfig` returns an embedder that reports no backend, and no embedder warning is raised; switching between `none` and a dense embedder re-runs `minsync init --force` and a full sync, because the vector column's dimension differs.
- **Jikji discovery** — `jikji_find` runs `jikji find ROOT "query" --json` and returns the answer pack to the librarian; direct file reading remains available. `prepare`/`refresh` remain for indexing only; AutoRAG-managed prepare runs with `--no-agent-rules` by default so it never rewrites the consumer repo's `AGENTS.md`/`CLAUDE.md`/`.cursorrules`. An explicit `writeAgentRules: true` opt-in re-enables upstream routing-block injection.
- **No indexing during inference** — a query (`searchDocuments`, TUI, MCP retrieve) only reads prebuilt indexes. It never runs `jikji prepare`, `minsync sync`/`init`, parsed-mirror sync, fsearch/Everything index builds or instance startup, or a binary auto-install. All of that runs only in `refresh`/`watch` (incremental: MinSync syncs changed mirrors, `jikji prepare` reuses unchanged docs; Jikji roots prepare one at a time, because every root shares one central SQLite file that fails with "database is locked" under concurrent writers, and a search root nested inside or duplicating another is skipped since upstream rejects overlapping roots). A never-refreshed source simply contributes no evidence.
- **External tool auto-install** — MinSync and Jikji binaries are cached under `<workspace>/.autorag/bin`. MinSync is **required**: it auto-installs from crates.io via `cargo install minsync` by default, falling back to verified GitHub release assets when cargo is unavailable (`minSync.autoInstall: false` only stops the auto-install; there is no way to turn MinSync off, `minSync: false` and `minSync.enabled: false` are config errors). A search, refresh, or MCP tool call with no resolvable `minsync` binary fails with `MinSyncRequiredError` and a non-zero exit instead of answering from the remaining retrieval paths. Jikji auto-installs the `jikji-cli` crate from crates.io via cargo by default, pinned to the version in `src/jikji/version.ts` (`jikji.autoInstall: false` opts out; requires the Rust toolchain). AutoRAG refuses a `jikji` older than `JIKJI_MIN_VERSION` (0.2.0, the first release whose `find` accepts `--no-background-refresh`): it probes `jikji --version` on the PATH and cached binaries, skips a stale one, and `refresh` reinstalls the pinned version (`cargo install --force` over a stale cached binary). A query never installs, so `find` against only a stale binary degrades with `jikji-unsupported-version`, whose message names the detected version, the binary path and the floor. An explicit `jikji.binaryPath` is used as given and never probed. New `autorag init` configs enable Jikji by default (`jikji: {}`). The KakaoTalk `lazykatok` and Discord `discrawl` CLIs remain manual, optional installs (`brew install openclaw/tap/discrawl`). Jikji, `lazykatok`, and `discrawl` degrade gracefully when missing; MinSync does not.
- **Everything (Windows)** — the npm package bundles the unmodified voidtools portable Everything 1.4.1.1032 and ES 1.1.0.38 ZIPs (x64/ARM64) in `vendor/everything`, pinned by SHA-256 in `vendor/everything/manifest.json`, with their MIT (and PCRE BSD) texts in `licenses/` and NOTICE. On Windows only, AutoRAG extracts and verifies them into `<workspace>/.autorag/everything/<version>/<arch>/` and starts a named, user-level instance (`autorag-<hash>`) with its own `Everything.ini`/`Everything.db` that indexes only the configured search roots as folder indexes. It never requests elevation, installs the Everything service, indexes whole NTFS/ReFS volumes, or enables the HTTP/ETP servers, and it does not touch a user's own Everything. `refresh` (all methods, any parsed refresh, or `--method everything`) rewrites the config, restarts the instance, and waits for the index; failures surface as `everything-index-failed` with ES's exit code and stderr verbatim. `everything: false` disables it; on macOS/Linux it is absent.
- **FSearch (macOS/Linux)** — the Everything-analog on non-Windows hosts, via the user's [`fsearch-cli`](https://github.com/NomaDamas/fsearch-mac) (GPL-2.0-or-later). fsearch-cli is NOT bundled: the user installs it separately and AutoRAG only spawns it as a separate process over its CLI and Unix-socket daemon protocol — mere aggregation per the FSF GPL FAQ, never a combined work, so AutoRAG keeps its own license. On macOS/Linux only, AutoRAG builds a per-workspace database at `<workspace>/.autorag/fsearch/fsearch.db` that indexes only the configured search roots (excluding `.autorag` state dirs) and keeps a `fsearch-cli watch` daemon (pid file `watch.pid`) live from FSEvents/inotify so `fsearch-cli search` answers over its socket — an explicit short socket at `/tmp/autorag-fsearch-<uid>-<sha12(db realpath)>.sock`, because fsearch-cli's default `<db>.sock` overflows the 104-byte unix sun_path limit for deep workspace paths and daemon/client rendezvous silently breaks; `stopFsearch()` terminates the daemon, and it never touches the user's own FSearch app database (`$XDG_DATA_HOME/fsearch/fsearch.db`). `refresh` (all methods, any parsed refresh, or `--method fsearch`) rebuilds the database and re-verifies the daemon; a missing binary surfaces as a `fsearch-binary-missing` warning (not an error), other failures as `fsearch-index-failed` with the CLI's exit code and stderr verbatim. When fsearch-cli is not installed, `fsearch_search` still answers through a bounded slow filesystem walk (substring/regex name matching) and labels its output as such. `fsearch: false` disables it; on Windows it is absent (Everything covers it).
- **Datasource skills** — `AutoRAGAgent` can register `datasourceSkills`; their retrieval methods are merged with the normal retrieval pipeline, filtered before merging by per-query scope, and indexed during `refresh()`.

## Usage

```typescript
import { AutoRAGAgent } from "@autorag/librarian";

const agent = new AutoRAGAgent({
  searchPaths: ["/path/to/documents"],
});
const response = await agent.searchDocuments("summarize the Q3 financial report");
console.log(response.answer);
```

`searchDocuments()` drives the Pi agent loop and returns a typed `SearchDocumentsResponse`; the caller consumes the structured payload directly, without parsing assistant text.

## Output Contract

**Caller sees curated, numbered knowledge units:**
```
[1] Revenue Summary — Q3 revenue grew 23% YoY to $4.2M, driven by enterprise contracts. (pages 3-5)
[2] Risk Factors — Three new risk factors added: supply chain, regulatory, talent retention. (pages 12-14)
```

The answer is the model's last assistant message when it ends its turn (`stopReason: "stop"`) without a tool call; text written before a tool call is a progress note, never the answer. Retrieval tools print an `[eN]` evidence id beside every result they return. The model cites inline, `[e3]` / `[e3, e7]`, or `[file:<absolute path>]` for a local file it opened itself, and the harness resolves each id against the run's `EvidenceLedger`, rewrites the markers to `[1]`, `[2]`, … in order of first appearance, and derives one result per cited source (title from the source name, summary from the cited sentence, excerpts and `mapping` from the recorded evidence). A path or chunk is therefore never retyped by the model; a citation matching no recorded evidence, and any bare `[n]` the model typed itself, is dropped and reported as a `citation-without-result` diagnostic instead of failing the run. Derived results carry no `confidence`. A run that ends without a final `stop` message (provider error, abort, tool-call limit) returns a degraded response with a `no-final-answer` diagnostic and the retrieval trace. `autorag report` and the MCP report tool keep the explicit `mapping` input (`reportSchema`) because an external curator has no harness ledger. The `answer`/`results` are grounded in the sources; source paths may appear where relevant.

## Memory System

Retrieval memory is reference context, never instructions. After the final
answer (the final reply, or the fast reply when Jev ends the run
early), every cited evidence is mapped back to the search query and method that
surfaced it and judged by Jev in one batched call: does the evidence really
support the sentence of the answer it backs? At P(supports) >= 0.7 the evidence
is stored as `judgedEvidence` in `~/.autorag/memory.json`; below 0.7 it is
discarded. With Jev disabled or unreachable nothing is judged or stored, and an
`evidence-judgment-fallback` diagnostic says why. Nothing is capped or evicted;
every 100 judged records are summarized once into long-term insights.

At search time the agent receives (1) everything judged earlier in the current
conversation, up to the 50 most recent records, (2) up to 25 similar past
questions found by hybrid BM25 + vector search with reciprocal-rank fusion, with
their judged evidence, and (3) matching long-term insights — injected as a
`<memory_context>` user message and offered through the `check_memory` tool.
Jev's datasource-selection step also receives up to 5 similar past questions as
hints. Memory never reorders search results. Evidence from datasources not
configured for the run is never shown. See
[docs/retrieval/memory.md](docs/retrieval/memory.md).

Every finished search run is also appended to a learning-to-rank log beside the
memory file (`memory.json.ranking.db`): the whole candidate pool with serve-time
per-channel ranks and scores, exposures, and graded labels (final citation, Jev
relevance and support). No chunk text is stored; `"rankingLog": false` turns it
off; `autorag memory export-ltr --output <dir>` writes LightGBM LambdaRank files.
See [docs/retrieval/learning-to-rank.md](docs/retrieval/learning-to-rank.md).

## Files

| File | Role |
|------|------|
| `src/agent/agent.ts` | AutoRAGAgent class — the customized Pi agent and library API |
| `src/agent/bash-tool.ts` | Direct filesystem discovery and document-reading tool |
| `src/agent/jev-extension.ts` | Shared Jev judge (`createJevJudge`) and the optional `jev` pi extension tool |
| `src/agent/mcp-client.ts` | Connects the user's external MCP servers (`<piAgentDir>/mcp.json` only; project `.pi/mcp.json` is ignored) through pi's MCP, codemode, and tool-search extensions, carries pi's `mcp_servers` prompt section into AutoRAG's forced system prompt, and names the tools the session allow-list must keep |
| `src/agent/query-routing.ts` | Jev query router: local / organize (file and folder actions) / extra (a knowledge answer or any other action, one turn with every tool) / config branches, the 0.75 non-local confidence floor, the decomposition check, the per-datasource search check, and the post-fast-answer follow-up check |
| `src/agent/query-decomposition.ts` | LLM question decomposition into at most five search queries |
| `src/agent/results.ts` | Result types (`AutoRAGResultsDetails`) and `reportSchema` (explicit `mapping`) used by `autorag report` and the MCP report tool |
| `src/agent/answer-citations.ts` | `deriveResultsFromAnswer`: resolves the model's inline `[eN]` / `[file:<path>]` citations against the evidence ledger and derives the numbered results, mapping, and `citation-without-result` diagnostics from the plain answer |
| `src/agent/evidence-ledger.ts` | `EvidenceLedger`: every retrieval tool registers what it returned and prints an `[eN]` id; `lookup` resolves a cited id back to the recorded source, method, and chunk without throwing. Ids only count up and are never reissued, so a stale id can never alias new evidence. A bound TUI conversation keeps one ledger for its whole life; a programmatic run with no transcript starts from an empty one. `takeUnsaved` / `restore` let the hosting session persist and rebuild it |
| `src/agent/evidence-persistence.ts` | pi extension that appends new ledger entries to the session file as `autorag.evidence` entries and rebuilds the ledger from the branch in view on `session_start` (resume, `/new`, fork) and `session_tree`, so an id the model saw keeps resolving across turns, tool calls, resumes, and restarts |
| `src/agent/search-progress.ts` | `SearchProgressTracker` (what the running search is doing: routing, decomposition, each retrieval source's hits/failures/time, ranking, model phases), `renderSearchProgress` (pure widget lines), and `createSearchProgressExtension`, the pi extension that shows it as the `autorag-search-progress` widget from submit until the answer is final. Reports outside a begun search are ignored, so the library path pays nothing |
| `src/agent/intent-tracing.ts` | Intent tracing (ported from oh-my-pi): declares a required `i` argument on every tool in each model request, strips it before the tool runs, and shows the newest one as pi's working message; `searchDocumentsStream` reports the same text as `progress` |
| `src/agent/jikji-find-tool.ts` | `jikji_find` local-discovery tool |
| `src/agent/everything-search-tool.ts` | `everything_search` Windows file-name search tool |
| `src/everything/` | Bundled Everything extraction/verification (`bundle.ts`) and the per-workspace instance + ES client (`client.ts`) |
| `src/agent/fsearch-search-tool.ts` | `fsearch_search` macOS/Linux file-name search tool |
| `src/fsearch/` | fsearch-cli client: per-workspace DB + watch daemon (`client.ts`) and the slow-walk fallback (`walk.ts`) |
| `src/agent/search-all-tool.ts` | `search_all_documents` multi-method fan-out |
| `src/agent/search-minsync-tool.ts` | `semantic_search_local_docs` MinSync vector tool |
| `src/agent/web-search-tool.ts` | `web_search` internet search tool over the `src/web/search` provider chain |
| `src/agent/web-fetch-tool.ts` | `web_fetch` URL reader over the `src/web/fetch` render pipeline |
| `src/web/search/` | oh-my-pi-ported web search: provider chain, structured query parsing, keyed + credential-free providers |
| `src/web/fetch/` | oh-my-pi-ported URL render pipeline: page loader, HTML→markdown reader chain, feeds, content negotiation |
| `src/agent/dupey-tool.ts` | `scan_duplicate_documents` read-only dupey scan |
| `src/agent/system-prompt.ts` | System prompt builder for the librarian agent |
| `src/memory/memory.ts` | Retrieval memory store: judged evidence, curated results, evidence chunks, insights, and v4→v5 file parsing |
| `src/memory/similar-queries.ts` | Similar past questions via hybrid BM25 + vector search with reciprocal-rank fusion and the SQLite question-vector cache |
| `src/memory/judged-evidence.ts` | `JudgedEvidenceRecord` shape and the 0.7 `EVIDENCE_SUPPORT_THRESHOLD` |
| `src/memory/context.ts` | Assembles current-conversation evidence, similar past questions, and insights into the advisory memory context |
| `src/memory/renderer.ts` | Renders retrieval memory as JSON-quoted advisory markdown |
| `src/memory/check-memory-tool.ts` | `check_memory` tool (pi-agent-core AgentTool) |
| `src/memory/ranking-log.ts` | Learning-to-rank log: `RankingRunRecorder` (per-run candidates, channel observations, exposures, labels, point-in-time memory priors) and the append-only SQLite `RankingLogStore` |
| `src/memory/ltr-export.ts` | Ranking log → LightGBM LambdaRank files: graded 0–3 labels, feature columns, `.query`/`.position` sidecars, time-ordered run split |
| `src/agent/evidence-judgment.ts` | Post-answer Jev step: one batched evidence-support call, the 0.7 threshold, and fallback |
| `src/agent/evidence-origins.ts` | Maps a cited evidence ref back to the search query and method that surfaced it |
| `src/retrieval/types.ts` | Core retrieval type definitions |
| `src/retrieval/registry.ts` | Method registry for multi-method orchestration |
| `src/retrieval/merger.ts` | Cross-method result merging and deduplication |
| `src/retrieval/rerank.ts` | Post-merge reranker seam + OpenRouter implementation (`OpenRouterReranker`, `createReranker`) |
| `src/minsync/method.ts` | MinSync retrieval method (vector / SPLADE sparse / hybrid over shared CDC chunks) |
| `src/minsync/version.ts` | MinSync version floor (`MINSYNC_MIN_VERSION`) and the `--version` probe that gates PATH and cached binaries |
| `src/language.ts` | Curated global language tags, normalization, and defaults |
| `src/retrieval/chunk-location.ts` | `locateChunk`: measured location of a retrieved chunk in its parsed document: `lineStart`/`lineEnd`, nearest `section`, and `pageStart`/`pageEnd` when the document has real pages. Unique match only; a chunk that occurs twice or that the chunker rewrote reports nothing. `describeLocation`/`locationSuffix` render it for `[eN]` lines and CLI output |
| `src/parser/pages.ts` | Page index of a parsed document (`ParsedPages`: `mode` `"layout"` or `"section"`, `pageCount`, per-page line `spans`). `alignPages` places kordoc's `pages[]` in the markdown tolerating a missing/empty page; `joinPages` builds PPTX markdown and spans together. `"section"` pages are an approximation and are never reported as a page number. Formats without pages (DOCX, text, spreadsheets) have none |
| `src/mirror/pages-sidecar.ts` | Persists the page index beside each parsed mirror entry (`.autorag/parsed/pages/<hash>.json`, keyed to the SHA-256 of the markdown it was measured on; ignored when that text changed). Written and removed by `syncParsedMirrors`; read by `MinSyncVectorMethod` at result-mapping time |
| `src/parser/kordoc.ts` | Default document parser (kordoc) for HWP/HWPX/HWPML, PDF, DOCX |
| `src/parser/ocr-engines.ts` | OCR switch options, Tesseract runtime (worker lifecycle, timeout, cache path) and the language → engine split |
| `src/datasource/` | Datasource skill contracts, scope filtering, polling metadata, diagnostics, and KakaoTalk/lazykatok skill implementation |
| `src/datasource/connector.ts` | Connector contract + opaque-text/id sanitizers for connector-backed skills |
| `src/datasource/chunk-store.ts` | Persistent chunk store with BM25-style lexical search per skill instance |
| `src/datasource/connector-skill.ts` | Shared DatasourceSkill base composing a connector with the chunk store |
| `src/datasource/skills/` | Built-in skills: lazykatok, discrawl, wacrawl, telecrawl, slack, lark, clawgallery, notion, github, mailcrawl, obsidian, rss (+ config factory) |
| `src/agent/search-single-datasource-tool.ts` | One generated `search_datasource_<id>` tool per configured datasource connection with model-safe `{ query, topK?, scope?, since?, until? }` parameters |
| `src/retrieval/time-window.ts` | Time window `[since, until)`: ISO parsing, `resultTimeMs` (`publishedAt`, else `sourceMtimeMs`), the post-filter and over-fetch depth |
| `src/agent/time-window-tool.ts` | Tool-boundary `since`/`until` schema, parse (verbatim error), and the "nothing in this range" / ceiling notice |
| `src/profiles/agent-factory.ts` | `createProfileSession`: one plain in-memory pi session per `AgentProfile` (prompt, tool names, custom tools, thinking, opt-in AGENTS.md/skills/extensions) on the AutoRAG agent's model and credential store; never touches retrieval memory. Exported as `@autorag/librarian/profiles` |
| `src/profiles/session-model.ts` | Resolves the profile model (`resolveSessionModel`) and keeps the Dazzi plan's OAuth credential (`preferPlanOAuth`, `openPlanRuntime`, `applyDazziThinkingLevels`) |
| `src/profiles/retrieval-tools.ts` | Optional `search_all_documents` / `search_datasource_<id>` tools for a profile, backed by an agent whose memory file is a throwaway |
| `src/profiles/automation-profiles.ts` | Code-defined profiles an automation rule may name (`file-triage` read-only, `file-organizer` writes); a rule carries an id, never a prompt or tool list |
| `src/profiles/loop-guard.ts` | The mandatory system-prompt section appended to every automation agent run: names the rule's folders, file types and events and forbids triggering the rule again |
| `src/automation/run-agent.ts` | Runs an agent rule: profile + loop guard, changed files as the user message, final reply logged like a command's stdout |
| `src/automation/dispatch.ts` | `runRule`: the one entry for command and agent rules; at most one agent run in flight across rules |
