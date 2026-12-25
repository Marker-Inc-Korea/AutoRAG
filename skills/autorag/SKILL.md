---
name: autorag
description: Search, summarize, compare, and answer questions from an already configured AutoRAG librarian over local documents and configured datasources. Use when the user asks AutoRAG to search PDFs, wikis, notes, or a knowledge base, or to work with Finder tags on macOS. Use autorag-setup for install, model, roots, indexing, or datasource changes.
license: Apache-2.0
---

# AutoRAG Librarian Skill

Use this skill when AutoRAG is already configured and the user asks to search,
summarize, compare, or answer questions from local PDFs, wikis, notes, research
papers, knowledge bases, or configured datasources. Use it for user-requested
Finder tag tasks on macOS as well.

AutoRAG is the specialized librarian agent. One configured model plans the
search, calls MinSync, datasource, and filesystem tools, reads
sources, judges evidence, and curates the final answer. There is no subagent or
separate model role.

Indexing and refresh read source documents and write only under the configured
workspace `.autorag/` directory. The librarian may
organize, create, or modify the user's own files in local sessions when the
user asks; it never deletes permanently (OS trash only). Do not move, rename, edit, or delete source files on your own
initiative while searching or diagnosing.

## Preflight

Confirm a config exists at `--config`, `AUTORAG_CONFIG`,
`$AUTORAG_HOME/config.json`, or `~/.autorag/config.json`. Inspect only
non-secret `searchPaths` and `model` metadata, then run:

```bash
autorag duplicates --json
autorag status --json
autorag health --json
```

### Duplicate-file review

Use `autorag duplicates` when the user asks to find duplicate files, choose
likely latest copies, or reduce corpus/index space. When a workspace already has
parsed mirrors, `autorag duplicates` scans them via `dupey scan-mirrors` without
re-parsing source documents; pass `--raw` for a raw directory scan or
`--images-only` for image duplicate detection. The command and the
`scan_duplicate_documents` Agent tool are read-only and never delete or move
source files. In an unindexed workspace, `scan_duplicate_documents` accepts an
optional `directory` parameter for fast directory-scoped JIT scanning and avoids
triggering an unrequested global raw scan across all roots. Exact means
canonical text or byte SHA-256 hash matches; near/contains families require
human review. Single-parse exact duplicate exclusion during refresh is enabled
by default and can be disabled with `"excludeExactDuplicates": false` in
`config.json`.

### Converting files

The `convert_files` and `list_file_conversions` Agent tools run the
[Filee](https://github.com/KnifeLemon/Filee) command line to convert local
files offline: documents, spreadsheets, slides, HWP/HWPX, images, e-books,
archives, audio, video, data, and subtitles. They work on any path the user
names, not only the configured roots. A conversion writes a new file and
preserves its source. An existing output name gets a number added unless
the user asks to replace it, in which case pass `overwrite: true`. Never
delete the source unless the user asked.

Each converted file is checked with `dupey compare` against its source, using
dupey's own thresholds, so the report says whether a later scan will group
them: `exact` (same canonical text, for example DOCX to HWPX), `near` (same
document in another format, for example Markdown to TXT), `different` (text
differs, typically layout formats such as PDF), `unsupported` (dupey cannot
read the format, for example HTML or images), or `unavailable` (dupey not
installed). The command line is `filee.binaryPath` if set, else a `filee`/`filee-cli`
on `PATH`, else the pinned [filee-cli](https://github.com/NomaDamas/filee-cli)
release that `autorag setup` (or the first conversion) downloads into
`<AUTORAG_HOME>/tools/filee-cli/`; `"filee": { "autoInstall": false }` forbids that
download. The system prompt carries the conversion map (which format family
converts to which, and the two-step chain when no direct route exists), so plan
from it instead of probing. `"filee": { "enabled": false }` in `config.json` removes both
tools; `filee.timeoutMs` (default 30 minutes) and `filee.dataDir` (Filee's
own settings and engines, `FILEE_DATA_DIR`) tune them.

### Finder tags on macOS

Use `finder_tags_list` to see existing tags in scope and `finder_tags_search`
to find files or folders matching any or all requested tags. Use
`finder_tags_assign` to add tags to explicit paths when the user asks.
The optional `color` argument (0–7) applies only to newly added tags. Existing tags and their suffixes are preserved.
Prefer these tools to shell commands for Finder tags.

For goal-based classification, find candidates with several search queries
and review candidate contents against the goal. Apply tags only to confirmed
matches. Report applied tags, failures, and deferred judgments separately.
List existing tags first and reuse them where appropriate. Describe a missing
tag as unobserved in the searched scope. Apply a new name the user explicitly
requests without further confirmation. If you propose a new name, confirm it
via `ask_user` before applying it. Defer assignment if confirmation is unavailable.

Listing and search are read-only. Assignment is blocked in `readonly` mode
and throughout a Discord, Telegram, or WhatsApp bridge session, including
requests entered at a local terminal in that session. Any defined SDK
`piExtensionPaths` setting, including an empty array, also blocks assignment.
Other remote paths remain unverified.

Spotlight can lag or omit unindexed paths. A search with zero results can still
miss tagged items. Reported colors (`colorSource: "file-suffix"`) come from
the file's tag suffix and can differ from the color Finder displays.
Leave file permissions and flags intact. The assignment tool rejects a
symbolic link at the final path component. A concurrent edit by Finder or
another process can overwrite tag changes. In `full` mode, the Finder tag
tool's checks apply only to calls through that tool. Shell commands can bypass
those checks.

### Calculating numbers and dates

The `calculator` Agent tool does every calculation the model would otherwise
do in its head; the system prompt and each phase prompt (the fast answer
included) tell the model never to compute these itself. It is read-only,
in-process, and needs no configuration. Operations:

- `evaluate`: exact decimal arithmetic to 40 significant digits (`0.1 + 0.2`
  is `0.3`), `+ - * / % ^ !`, percent and percent change, rounding, sums,
  means, medians, standard deviations, roots, logs, and trig. `exact: false`
  in the result means a step rounded; `exp`, `ln`, `log`, trig, and fractional
  powers are accurate to about 15 digits, not 40. A bare `log(x)` is refused as
  ambiguous; use `ln`, `log10`, or `log(x, base)`.
- `date_diff`, `date_add`, `date_info`: day counts, calendar spans
  (`10 months, 7 days`), month-end clamping (Jan 31 + 1 month is Feb 28),
  weekday, ISO week, and leap year. Dates read as `YYYY-MM-DD`, `YYYY/MM/DD`,
  `YYYYMMDD`, `YYYY년 M월 D일`, ISO datetimes with an offset, epoch seconds,
  `today`, or `now`.
- `business_days_between` and `add_business_days`: Monday to Friday minus a
  `holidays` list. The tool knows no public holidays; pass them in.
- `now` and `convert_timezone`: the current time and DST-aware zone
  conversion. An omitted `timeZone` means the host zone and the result says so;
  a datetime with no offset needs its zone. A zone abbreviation other than
  UTC, KST, and JST is refused, and the error names what to pass instead: PST,
  PDT, MST, MDT, EST, and EDT are fixed offsets (PST is `-08:00` all year, so
  it differs from `America/Los_Angeles` in summer), and CST, IST, and BST mean
  several zones, so the user has to say which.

### Sending messages

`send_message` sends text to a chat, channel, or email address listed under `messaging.channels` in `config.json`,
only when the user asks. Every send is approved by the user first, one message at a time, in every permission mode, in the way the surface can ask
(TUI dialog, terminal prompt in `autorag search`, MCP elicitation, the desktop app's card); when nobody can be asked it is refused. Chat channels deliver to a fixed destination from the config, so the model passes only
the channel and text; email channels need `to` and `subject`. Secrets are never in the config, only the names of the
environment variables that hold them; the email channel (`gmail`) names only the address, and its login stays in the OS's protected store. A send is never retried. See `docs/agents/messaging.md`.

### Excluding local files from the index

`"excludePaths"` in `config.json` lists files or folders (absolute, or relative
to `workspacePath`) that refresh keeps out of the parsed mirror and MinSync.
A folder entry excludes everything under it. Removing an entry and running
`autorag refresh --method minsync` indexes the file again. Excluded sources are
recorded as `user-excluded` skips, so they are not reported as stale. Direct
file reads remain available.

`status` is model-free and path-opaque. `health` resolves the single model,
checks credential presence, and normally probes one live completion. If the
model, authentication, or configuration is unhealthy, use `autorag-setup`
rather than guessing private provider details.

### Zero-wait search before indexing completes

You do not have to wait for a full `autorag refresh` before using `autorag tui`,
`autorag search`, or `autorag-mcp`. While local indexing has not run yet or is
still catching up in the background, the librarian automatically falls back
without blocking:

- `filename_search` (unified cross-platform file-name search) uses `lightfind`
  when ready, and immediately falls back to macOS Spotlight (`mdfind`) / Windows
  Search and a bounded filesystem walk before `lightfind` finishes building.
- `grep` searches parsed mirrors and unmirrored plain-text source files across
  configured roots without scanning already-mirrored files twice.
- `read` parses unindexed binary documents (PDF, DOCX, HWP/HWPX, PPTX, XLSX,
  EML) on demand and writes the result through to the parsed mirror cache so
  subsequent reads are instant.
- `search_all_documents` and `semantic_search_local_docs` surface an explicit
  unindexed-local status instead of silently returning empty results, guiding
  the agent to use `filename_search`, `grep`, and on-demand `read`.

Running `autorag refresh` (or `autorag refresh --background-upgrade`) builds
the full BM25 / SPLADE / dense MinSync index incrementally in the background so
recall and speed keep improving over time. Answering a question never triggers
a bulk MinSync build or binary install.

## Search

Prefer `--json --debug` when another agent will consume the result.
`--json` alone omits `sessionId`. `--debug` adds session/diagnostics fields and
does not print filesystem paths.

```bash
autorag search "what were the key findings in the Q3 report" --top-k 5 --json --debug
```

`--json --debug` includes `answer`, numbered `results` (`number`, `title`,
`summary`, optional `source`), and `sessionId`. `--json` without `--debug` is
only `answer` plus `results`. Every
bracketed `[n]` citation in `answer` resolves to a `results[].number` of the
same response; an unmatched citation is removed and reported as a
`citation-without-result` diagnostic. Within one conversation (an interactive
session, including a resumed one), a source keeps the `number` it was first
shown with and a new source gets the next unused number, so `results[].number`
can skip numbers and need not start at 1 on a later turn.

To inspect the exact persisted evidence behind numbered results, use:

```bash
autorag evidence <sessionId> --result 1 --json
```

The response includes the original source, retrieval method, stable evidence
ID, raw excerpt/content, and any available `chunkIndex`, `lineNumber` and
`lineEnd` (the chunk's line range in the parsed document), `pageStart` and
`pageEnd` (its 1-based page range, only for PDF, HWP/HWPX and PPTX with real
page boundaries), `section` (the article or heading it sits in), `retrievalResultId`, and metadata. Omit `--result` to inspect every result in
the session. Prefer this command whenever the caller wants detailed chunk text
rather than only the curated summary.

- `--scope` narrows datasource retrieval to a requested sub-path (ordinary
  per-query filtering).
- `--json` is required for programmatic consumption.
- Each search result carries `locations` (`lineStart`, `lineEnd`, `pageStart`, `pageEnd`, `section`)
  when the harness measured where its evidence sits in the parsed document. Quote
  those, not line numbers or counts written in the answer prose; a
  `line-reference-unverified` diagnostic (with `--debug`) flags prose line
  numbers no cited evidence covers, and a `page-reference-unverified` diagnostic
  does the same for pages. Locations are absent for chunks the chunker
  rewrote (such as flattened tables). A page is reported only when the parser
  measured real page boundaries (`pageMode` `layout`) and both ends of the chunk
  land on a placed page: files whose pages are a section-level approximation,
  formats without pages (DOCX, text, spreadsheets), and chunks on a page kordoc
  left empty (a table continued across pages) carry no page. Existing indexes
  gain pages when the next refresh re-parses their paged documents.
- `--debug` is required for `sessionId` and diagnostics in search output.
- `autorag evidence` is the detailed source/chunk inspection path.

Do not bypass the librarian with ad hoc raw search when the user requested
AutoRAG. The search loop can use MinSync lexical/vector/hybrid retrieval, native file-name search, datasource retrieval, and
direct source reading as appropriate. If search fails because of model,
provider, auth, or timeout problems, diagnose with `autorag health --json`.

Every search is two-phase: a fast answer, then verification. With Jev on (the
default, OpenRouter), Jev first routes the question:

- General knowledge or small talk is answered directly.
- A request to view or change AutoRAG's own settings (model, providers,
  datasources) is handled by the agent itself: it loads the setup skill, edits
  the active config, verifies it, and reports what changed. The running agent
  keeps its startup model; changes apply to the next `autorag` launch.
- A request to act on files or folders (move, bulk rename, rename by content,
  convert, sort) is carried out in one tool turn with no retrieval and no
  verification, and reports what it did.
- Anything else that needs no retrieval (commit, push, open a PR, run a build)
  is carried out in one tool turn the same way.
- Private-data questions use local search. Questions about public facts that may
  be recent or have changed can use the public web: Jev picks the web in the
  same check as the registered connections, one web search runs per search
  query before the fast answer, and the fast phase may also call `web_search`
  itself when the baseline lacks the answer.
- A multi-part question is split into up to five parallel search queries.
- On local search, Jev also picks which registered datasources (Slack,
  Discord, KakaoTalk, email, ...) to search before the fast answer — and
  whether to search the public web — from each description and where similar
  past questions were answered; their hits are reranked together with local
  file evidence.

After the fast answer, Jev ends the run if the answer is complete and
evidence-backed. So `results` may come straight from the fast answer, with no
verification phase. `--debug` diagnostics show the decision: `query-routed`
(branch and queries), `datasources-selected` (datasources searched or skipped,
with probabilities), `follow-up-skipped` (fast answer final), or
`query-route-fallback` (Jev unavailable, single local search).

## Maintenance

```bash
autorag setup --format json
autorag status --json
autorag health --json
autorag refresh --json
autorag refresh --method minsync --json
autorag watch --once --json
autorag watch
autorag refresh --force --json
autorag index rebuild --yes --json
autorag index reset --method parsed --yes --json
autorag memory inspect --json
autorag memory export-ltr --output ./ltr --json
autorag tui
autorag automate status --json
autorag automate install --json
autorag automate uninstall --json
autorag automate run invoice --event create:/path/to/file.pdf --json
autorag automate daemon
```

File-triggered automations live in `~/.autorag/automations.json` (`automations`
array of `{ id, paths, events, include, exclude, run | agent, appendFiles, debounceMs, timeoutMs }`).
Edit `automations.json` directly to add or change rules; matched `[{ type, path }]`
events are piped on stdin to `run`. Use `autorag automate install` to register
the background daemon with launchd, `systemd --user`, or Windows Task Scheduler.

A rule runs exactly one of `run` (a command) or `agent` (an AI agent started in
the daemon on each batch of changes):

```json
{ "id": "inbox-triage", "paths": ["~/Downloads"], "include": ["**/*.pdf"],
  "agent": { "profile": "file-triage", "task": "Summarize each new PDF.",
             "retrieval": { "searchAll": true, "datasources": ["kakao"] } } }
```

`agent.profile` names a profile defined in code: `file-triage` (reads, lists and
searches files; changes nothing) or `file-organizer` (also `bash`, `edit`,
`write`). A rule never carries a prompt or a tool list, so the rules file cannot
grant an agent more than its profile has. `retrieval` optionally adds
`search_all_documents` and one `search_datasource_<id>` per listed datasource.
Retrieval memory is never connected to an automation agent.

Every agent run gets a loop guard appended to its system prompt, naming the
rule's folders, file types and events, and how the rule decides what fires it.
The agent must make no change that fires the rule again (a rename or write whose
events the rule does not pick up is fine), designs a non-firing change before it
declines, and never edits the rules file or runs `autorag automate`. At
most one agent run is in flight across all rules, and an agent rule is
disabled after 6 runs within 60 seconds (command rules: 20). The run's final
reply is the `stdout` of its log entry.

Prefer a full refresh so parsed mirrors, MinSync, configured
datasources, and native file-name indexes stay
aligned. `--method` accepts
`parsed,minsync,datasources,lightfind,all`. BM25 is a MinSync retrieval mode, not
a `--method` name. Use `--method` only for deliberate narrowing. Scheduled
maintenance should use non-daemon `autorag watch --once`, typically every
1 hour, with the same config used by search and no overlapping runs.
`autorag tui` is the shipped beta terminal UI.

Reset and rebuild commands remove only selected workspace `.autorag` indexes.
Never target source documents. `memory inspect` is read-only and path-opaque.
`memory export-ltr` reads the learning-to-rank log beside the memory file and
writes LightGBM LambdaRank files to `--output`; set `"rankingLog": false` to
stop logging (see `docs/retrieval/learning-to-rank.md`).

`autorag ltr` trains an XGBoost ranker from that log and, only when enabled,
reorders the baseline the reranker returned: `ltr status|list|train`,
`ltr enable|disable`, `ltr use <model|latest>`, `ltr auto-train on|off`. It is
off by default; a model only serves as `latest` after it beat the reranker on
searches it never saw. Settings live in the config's `ltr` block.

## Rules

- Use only configured and approved search paths.
- Never expose provider credentials or authentication payloads.
- Never invent provider identities or model ids.
- A Pi-usable subscription is valid; a subscription Pi cannot invoke is not.
- Preserve real source mapping.
- Prefer `--json --debug` when another agent consumes search output.
- Do not invent CLI commands. `autorag --help` is the command list of record,
  including the shipped `setup`, `models`, `tui`, and `lite`
  commands. `autorag <command> --help` prints that command's own flags, and
  `autorag --version` prints the installed version. See
  `docs/indexing/embedding-backends.md#backend-resolution-order` for MinSync setup and embedding-backend selection.
