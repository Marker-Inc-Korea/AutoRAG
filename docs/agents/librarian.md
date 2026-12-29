---
title: "Terminal UI and search"
description: "Run the model-backed librarian from the CLI or TUI, with its tools, two-phase search, and numbered citations."
---

# Terminal UI and search

`autorag search` answers one question end to end and `autorag tui` hosts the same librarian
interactively. This page covers both surfaces: the flags, the agent's tools, the two-phase search,
the numbered-citation output contract, and how to steer a running search.

## Searching from the CLI

`autorag search "<query>"` runs the librarian agent loop: it routes the query, retrieves candidate
evidence, reads and verifies the sources, and prints a curated answer with numbered results. It
requires a configured chat model and a reachable decision model (Jev, the `jev` config section);
the command checks the decision model first and stops before searching when it cannot answer.

```bash
autorag search "What are our primary Q3 deliverables?"
```

### Flags

| Flag | Meaning |
| --- | --- |
| `--top-k <n>` | Maximum curated results. |
| `--scope <scope>` | Narrow retrieval to an opaque virtual-path scope. |
| `--mode <mode>` | Route mode: `auto` (default; Jev decides), `local`, `organize`, `extra`, or `config` (aliases: `find`, `search`, `summarize`, `explore`, `direct`, `automate`). |
| `--fast-thinking <lvl>` | Thinking level for the fast first answer. |
| `--final-thinking <lvl>` | Thinking level for the verified final answer. |
| `--permission-mode <m>` | Disk permission mode: `readonly` (default; OS-level read-only) or `full`. See [Permission modes](permissions.md). |

Thinking levels are `off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`. The two phases
default to `minimal` (fast) and `high` (verification). Global flags such as `--json`, `--debug`,
`--config`, `--search-paths`, `--workspace`, and `--model-provider` are accepted by every command;
see [Global flags](../reference/cli.md#global-flags).

`autorag search` defaults to `readonly` so unattended runs cannot modify files on disk. An explicit
`--permission-mode`, `AUTORAG_PERMISSION_MODE`, or config value still wins.

### Exit codes

| Code | Meaning |
| --- | --- |
| `0` | A curated answer was produced. |
| `1` | The search failed at runtime (retrieval, datasource, or model error). |
| `2` | Usage or model-configuration error (empty query, no model, invalid flag). |
| `3` | Decision model unavailable (`decision-model-unavailable`). |

### JSON output

With `--json`, progress lines and the answer are machine-readable:

- Progress: one JSON object per line, `{"type":"progress","text":"…"}`.
- Fast answer: `{"type":"preliminary","response":{…}}`.
- Final answer: `{"answer":"…","results":[{"number":1,"title":"…","summary":"…","source":"…","locations":[…]}]}`.

`--debug` adds `sessionId`, `query`, `searched`, and `diagnostics` to the envelope, and per-result
`confidence` and `evidence` (each excerpt with its line, page, or section). Without `--debug` the
JSON carries only the answer and the numbered results.

## The interactive terminal UI

`autorag tui` runs Pi's interactive mode hosted on the librarian. Pi owns the terminal UI, provider
credentials and OAuth, model selection, session persistence, resume/fork/compaction, settings, and
extension loading; AutoRAG registers its domain tools and runs the two-phase search in the same
session. The transcript shows your question as you typed it, short tool rows, and the answer with
numbered sources.

```bash
autorag tui
autorag tui --continue
autorag tui --resume <id>
```

`--continue` reopens the most recent chat of the workspace and `--resume <id>` a specific one. Leaving
the TUI prints the command with the id of the chat you were in.

Under the logo, the welcome box shows the model, folders, datasources, and index, and names the command that fixes a
problem. A saved `quietStartup: true` hides it. A search folder that is missing at launch, such as one
on a disconnected disk, is marked and skipped. `/refresh` does not run while a folder is missing, so
its files stay in the index; reconnect it and start AutoRAG again.

Colors follow the light or dark background of the terminal. In `/settings`, `dark` and `light` are AutoRAG's
yellow themes and `system` uses the terminal's own palette; a theme saved for Pi keeps working. The logo stays
yellow in every theme.

While a search runs, the row above the prompt says what AutoRAG is doing, with the model's latest thoughts under it.
Typing in a panel or menu you opened closes it and continues in the prompt. A permission question stays open and takes
only a picked answer.

The footer shows the route mode, access, index state, `embeddings off` when nothing can embed, the
model, and context use. In a narrow terminal it keeps problems and drops the rest.

### AutoRAG commands

| Command | Purpose |
| --- | --- |
| `/help` | Commands and keys. |
| `/sources [n]` | List the sources of the answers, or open source `n`. |
| `/find <words>` | Find passages in the index without asking the model, and open one. |
| `/status` | Model, mode, access, index, embeddings, folders, and datasources. |
| `/refresh [stop]` | Update the index, or stop the update started from this window. |
| `/duplicates` | List identical and similar documents, and open one. Nothing is moved or deleted. |
| `/config` | Open the config file. Changes apply the next time AutoRAG starts. |
| `/mode`, `/permissions`, `/embedding` | See below and [Permission modes](permissions.md). |
| `/clear`, `/exit` | Start a new chat, or quit. |

### Sources

Citations are numbered in the order they first appear in a conversation. Under each answer, a
sources block lists every cited file or message with its location, and counts the sources that were
checked but not cited. When nothing was cited, it says so and lists what was checked. In a terminal
with hyperlinks the number itself is a link. `Ctrl+O` expands the block and the tool rows.

### Pi host commands

These commands are available in-session:

| Command | Purpose |
| --- | --- |
| `/login`, `/logout` | Provider credentials and OAuth. |
| `/model` | Pick the model. Required before the first search when no model is configured. |
| `/resume`, `/new`, `/tree` | Resume, start, or branch sessions. |
| `/compact`, `/settings` | Compact context, edit settings. |

### Typing while a search runs

Input typed during a search behaves like Pi's own turns:

| Key | Effect |
| --- | --- |
| `Enter` | Steer the running search: a correction applied before its next model request, then verified. |
| `Alt+Enter` (`Ctrl+Q` on Windows) | Queue a new question for after the current search answers. |
| `Alt+Up` (`Alt+Q` on Windows) | Move queued questions back into the prompt. |
| `Esc`, or `Ctrl+C` with an empty prompt | Stop the search. |

If a search stops or fails before the question reached the model, the question stays in the
transcript, and `Up` brings it back into the prompt.

### Route mode (`auto`, `local`, `organize`, `extra`, `config`)

The TUI starts in `auto` (Jev routes Turn 1 automatically) and shows the current mode in the
footer (`mode auto`). Press `Ctrl+P` to cycle through `auto → local → organize → extra → config`,
or run `/mode [auto|local|organize|extra|config]` (aliases such as `find`, `summarize`, `automate`
are accepted; `/mode` with no argument opens a picker). You can also set the initial mode at launch
with `autorag tui --mode <mode>`. Selecting an explicit mode bypasses Jev's initial branch
classification and runs that branch directly.

### Embedding controls

The footer shows `embeddings off` when no embedding backend answers, and re-probes it periodically;
`/status` names the backend. `Ctrl+Shift+E` starts or stops the local `inl serve` daemon, and
`/embedding [on|off|toggle|status]` does the same without a bound key. `/embedding` with no argument
shows the state and lets you choose. Stopping the daemon asks first, because other programs may use it. When `minSync.embedder` is a remote endpoint there is no local daemon to
toggle. See [Running the embedding daemon](../indexing/embedding-backends.md#running-the-embedding-daemon)
and [TUI footer and the /embedding command](../indexing/embedding-backends.md#tui-footer-and-the-embedding-command).

### Messenger bridges

| Flag | Effect |
| --- | --- |
| `--telegram` | Load the Telegram bridge so a paired Telegram chat can ask, steer, and read answers. |
| `--whatsapp` | Control the session from WhatsApp; pair once with `/whatsapp`. |
| `--whatsapp-group <jid>` | With `--whatsapp`, answer only this WhatsApp group. Requires `--whatsapp`. |
| `--discord` | Control the session from Discord; creates a session channel. |

A bridged TUI has nobody to answer a terminal approval dialog, so it defaults to `full` permission
unless overridden. A bridged session does not register the `ask_user` tool. See
[Messenger connections](messengers.md).

## Agent tools

Every tool takes a short `i` argument: one line describing what the call checks, shown to the user
as live progress. The host registers Pi's built-in `read`, `bash`, `edit`, `write`, `grep`, `find`,
and `ls`, plus the AutoRAG tools below. Tools whose backend is disabled or unavailable for the host
are not registered.

| Tool | Arguments | Purpose |
| --- | --- | --- |
| `bash` | `command` | Filesystem discovery and document reading with real paths (`ls`, `find`, `cat`); in local sessions it also performs user-requested file organization. Recursive `grep`/`rg` over a whole search root belongs to the `grep` tool below, not `bash`. |
| `grep` | `pattern`, `path?`, `glob?`, `ignoreCase?`, `literal?`, `context?`, `limit?` | Exact-string and regex search. Inside configured search folders it searches the [parsed markdown mirrors](#parsed-mirror-grep-and-read) (PDF, HWP/HWPX, DOCX, XLSX, PPTX, EML, HTML) and, while parsing is incomplete, also scans unmirrored plain-text source files without scanning already-mirrored files twice; with a datasource virtual path (`/<datasourceId>` such as `/wombat`, `/mailcrawl`, `/telegram`, `/slack`, `/discord`, `/kakao`, `/obsidian`, `/notion`, or `/datasources`) it runs exact-match grep directly over parsed datasource mirrors or read-only SQLite archives; elsewhere it is Pi's plain `grep`. |
| `read` | `path`, `offset?`, `limit?`, `start?`, `duration?`, `frames?` | Read a file. For parsed document formats (and anything under a cloud folder) inside the search folders it reads the parsed markdown mirror — and if a binary document (PDF, DOCX, HWP/HWPX, PPTX, XLSX, EML, HTML) has no mirror yet, it parses the file on demand and writes through to the mirror cache; for a video (`.mp4 .m4v .mov .mkv .webm`) it returns still frames of one time range as images (see [Reading a video](#reading-a-video)); for an audio file (`.mp3 .m4a .wav .flac .ogg .opus .aac`) it returns the length and a note that audio cannot be played, never the bytes; everything else is Pi's plain `read`. |
| `write` | `path`, `content` | Create or save a file in a local session. |
| `edit` | `path`, old/new text | Update or replace an existing file in a local session. |
| `search_all_documents` | `query`, `topK?`, `scope?`, `since?`, `until?` | Fan out across every configured retrieval method and merge/rank candidates. When local indexing is not built yet, reports explicit local-index status and guides the agent to `filename_search`, `grep`, and on-demand `read`. |
| `semantic_search_local_docs` | `query`, `topK?`, `scope?` | MinSync semantic/vector retrieval over parsed mirrors; reports explicit unindexed status and fallback tools when local indexing has not run yet. |
| `search_datasource_<id>` | `query`, `topK?`, `scope?`, `since?`, `until?` | One generated tool per configured datasource connection; searches only that connection. |
| `filename_search` | `query`, `alternatives?`, `regex?`, `matchCase?`, `matchPath?`, `kind?`, `path?`, `sort?`, `offset?`, `maxResults?` | Unified cross-platform (macOS/Linux/Windows) file/folder name search over configured roots using `lightfind`, with zero-wait fallback to macOS Spotlight (`mdfind`), Windows Search, and a bounded filesystem walk. |
| `load_datasource_skill` | `name` | Load instructions for a configured datasource skill. |
| `check_memory` | `query` | Inspect evidence earlier searches found, similar past questions, and long-term insights. |
| `scan_duplicate_documents` | `directory?` | Read-only dupey scan: uses `dupey scan-mirrors` over parsed mirrors when ready, or runs a fast directory-scoped JIT scan when `directory` is provided (never triggers an unrequested global raw scan). |
| `convert_files` | `inputs`, `to`, `outputDir?`, `recursive?`, `quality?`, `overwrite?`, `skipExisting?`, `keepDates?` | Offline file conversion (Filee). |
| `list_file_conversions` | `from?` | List known formats, or what one source format can become. |
| `calculator` | `operation`, `expression?`, `timeZone?`, `toTimeZone?`, `date?`, `datetime?`, `from?`, `to?`, plus per-operation count fields | Exact arithmetic, date, and time-zone math. |
| `manage_automations` | `action`, `id?`, `automation?` | Create, list, change, delete, and test file-triggered automations. |
| `web_search` | `query`, `recency?`, `limit?`, `num_search_results?` | Public-internet search through the credential-free provider chain. |
| `web_fetch` | `url`, `raw?` | Read a public http(s) URL as markdown/text. |
| `jev` | `state`, `questions`, `confidence_threshold?` | Ask the Jev judgment model for calibrated probabilities. |
| `ask_user` | `question?`, `context?`, `options?`, `allowMultiple?`, `allowFreeform?`, `questions?` | Ask the user a question at the terminal. Terminal sessions only; see [Asking you questions](ask-user.md). |

There is no separate lexical-search tool: BM25-style ranking runs inside MinSync and is reached
through `search_all_documents`. There is no datasource fan-out tool — every configured connection
gets its own `search_datasource_<id>` tool.

External MCP-server tools (`mcp__*`) are registered through Pi alongside these; they are not covered
by the file-permission gate.

## Two-phase search and query routing

A search is progressive. Before any model turn, Jev routes the question to one of four branches:
`local` (the answer needs the user's files, chats, mail, or public web), `organize` (the user wants
files moved, renamed, converted, or tidied), `extra` (answerable from the model's own knowledge or a
non-organization tool task), or `config` (inspect or change AutoRAG's own settings). A non-local
branch needs Jev confidence of at least `0.75`, otherwise the run falls back to a full local search.
See [Jev routing and decisions](../retrieval/jev.md).

A local search then runs in two phases:

1. **Fast answer.** Baseline MinSync retrieval is gathered up front; the model writes a
   complete, self-contained first answer from that evidence with minimal thinking, without calling
   local search, retrieval, datasource, or file-reading tools. The `calculator`, `web_search` /
   `web_fetch`, and `ask_user` tools are the named exceptions.
2. **Verification.** Jev checks whether the fast answer needs follow-up; if so the run continues
   into a verification phase that re-checks, fills gaps, and finalizes with the configured final
   thinking level. A steer from the user always forces verification.

The other branches (organize, extra, config) skip the fast answer and verification and run one
tool-capable turn.

## Directory access boundaries

Local retrieval sources are absolute filesystem paths and may be read with `bash` after verifying
the returned path. Datasource retrieval sources use slash-prefixed virtual identifiers such as
`/kakao/...`, `/mailcrawl/...`, `/slack/...`, `/discord/...`, and `/github/...`; they are not OS
paths and must never be passed to `cd`, `cat`, or other filesystem tools — search them through the
connection's `search_datasource_<id>` tool.

### Parsed-mirror `grep` and `read`

`refresh` already turns every supported document into a markdown mirror under
`<workspace>/.autorag/minsync/files/`, one file per original at the same relative path plus `.md`.
`grep` and `read` use those mirrors when they are given a path inside a configured search folder (or
no path for `grep`):

- **Binary formats are searchable.** A plain `grep` over the originals finds nothing inside a PDF,
  HWP, DOCX, XLSX or PPTX. The mirror is text, so an exact identifier, error code, amount or clause
  number is found in milliseconds. SPLADE retrieval is weaker on exact strings than the old BM25
  index; this is the tool for them.
- **Results name the original.** Every hit carries the original absolute path, an `[eN]` evidence id
  the answer can cite, the parsed line number (`L#`), and the page and section when the parser
  measured them. The mirror path never reaches the model. A glob such as `*.pdf` is rewritten to
  match the mirror's `*.pdf.md` name.
- **`read` continues where `grep` stopped.** `read` on the original path with `offset=L#` returns
  the same parsed lines, with the page/section header. Line numbers are parsed-markdown lines, not
  lines of the original file.
- **No cloud downloads.** The mirror is a local file, so neither tool hydrates an online-only
  placeholder. `read` serves the mirror for any file inside a cloud folder.
- **Never stale without saying so.** A plain-text file edited after the last refresh is searched and
  read from disk; for a document format whose original is newer than its mirror, the result says
  the source changed since the last refresh.
- **Zero-wait fallback before refresh finishes.** While parsing is incomplete or has not run yet, `grep` scans both existing parsed mirrors and unmirrored plain-text source files (skipping already-mirrored files so nothing is scanned twice), and `read` parses unindexed binary documents (PDF, DOCX, HWP/HWPX, PPTX, XLSX, EML) on demand and writes through to the parsed mirror cache so later reads are instant. A path outside the search folders goes to Pi's own `grep`/`read`. When `rg` is not installed the search runs in-process instead.

Bulk corpus indexing still runs only through `autorag refresh` / `autorag watch` — on-demand `read` parses only the single file requested.

The librarian may organize, create, and modify local files with `bash`/`write`/`edit` when the user
asks, but never performs permanent, unrecoverable deletion: files are moved to the OS trash instead.
In `ask` and `auto` permission modes, changes to existing files go through the approval gate. See
[Permission modes](permissions.md).

## Progress and steering

While a search runs, the TUI shows one live line with the current step or the `i` line of the newest
tool call, the elapsed time, and a row of finished steps with their hit counts. In the
TUI, `Enter` steers the running search, `Alt+Enter` (`Ctrl+Q` on Windows) queues a follow-up, and `Esc` stops it. A steer
is framed to the model as a correction of the running search, cuts in-flight retrieval short, and is
restated to the verification phase. A steer that lands after verification's last request still gets
one more verification turn.

### Reading a video

A search hit for a video names a time window (`Video file: a.mp4, 1:15–1:45`), which only says that the window
matched. To see what is in it, `read` the video with `start` (seconds, `m:ss` or `h:mm:ss`), `duration` (seconds,
default 30, at most 60) and `frames` (default 8, at most 16). `read` cuts those frames out of the file with `ffmpeg`,
spreads them evenly over the range, scales them to at most 768 px and returns them as images, each labelled with its
time, plus an `[eN]` citation id that records the file and the seconds. Frames less than a second apart are
labelled in tenths of a second.

- The model sees still frames only: no sound and no motion between frames. The result says how far apart the frames
  are, and that an event shorter than the gap can be missed.
- A model that does not accept images gets a note instead of frames. A start past the end of the video, or a file
  `ffprobe` cannot read, returns a short explanation and no frames.
- It needs `ffmpeg` and `ffprobe` (`INL_FFMPEG` names `ffmpeg`, as for MinSync's media windows).

### Audio files

A hit on audio names a time window the same way (`Audio file: a.mp3, 0:25–0:55`). The model cannot hear, and there is
no transcript yet, so `read` on an audio file returns only its length, an `[eN]` citation id for the file (with the
range that was asked for) and a note: cite the hit's range as the evidence and say the words were not verified. The
bytes of the file are never returned. A transcript of the audio track is tracked in
[#2305](https://github.com/Marker-Inc-Korea/AutoRAG/issues/2305).

