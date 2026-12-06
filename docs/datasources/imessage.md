---
title: "iMessage"
description: "Search locally archived Apple Messages (iMessage, SMS, RCS) conversations via imsgcrawl with BM25, incremental sidecar semantic search, and exact grep."
---

# iMessage

The `imessage` datasource indexes Apple Messages (iMessage, SMS, and RCS) archived locally by `imsgcrawl`. `imsgcrawl` takes a temporary read-only SQLite snapshot of `~/Library/Messages/chat.db` (using APFS copy-on-write clones on macOS), decodes modern `attributedBody`, edits, retractions, and deletion tombstones, and merges messages into `~/.imsgcrawl/archive.db`.

Because AutoRAG attaches that SQLite archive read-only through its chat sidecar, iMessage automatically gets BM25 ranking, exact-match `grep` (`path="/imessage"`), time-window filtering, and incremental semantic embeddings using your shared AutoRAG embedding backend (`inl` / MinSync).

## Prerequisites

1. **macOS only (`darwin`).** On Linux and Windows, `imessage` is not offered and `autorag setup` reports `not supported on <platform>`.
2. Install the `imsgcrawl` binary on your `PATH` (or point `connector.binaryPath` at it).
3. Grant **Full Disk Access** to the terminal or app running AutoRAG / `imsgcrawl` under **System Settings → Privacy & Security → Full Disk Access**, because macOS TCC protects `~/Library/Messages/chat.db` and `~/Library/Messages/Attachments`.
4. Run an initial sync to populate `~/.imsgcrawl/archive.db`:

```bash
imsgcrawl --json sync
```

## Configuration

Add an `imessage` entry under `datasources` in `~/.autorag/config.json`:

```json
{
  "datasources": {
    "imessage": {
      "type": "imessage",
      "instanceId": "default",
      "description": "Personal Apple Messages (iMessage, SMS, RCS) conversations.",
      "connector": {
        "databasePath": "~/.imsgcrawl/archive.db"
      }
    }
  }
}
```

### Optional connector fields

- `binaryPath`: Explicit path to the `imsgcrawl` executable when it is not on `PATH`.
- `databasePath` (or `archivePath`): Custom `imsgcrawl` SQLite archive path (defaults to `~/.imsgcrawl/archive.db`).
- `sourcePath`: Custom Apple Messages source database path passed to `imsgcrawl --db` (defaults to `~/Library/Messages/chat.db`).
- `attachmentsPath`: Custom Apple Messages attachments folder surfaced to the agent (defaults to `~/Library/Messages/Attachments`).
- `sidecar`: Enabled by default (`false` disables BM25/semantic sidecar; `{ "semantic": false }` keeps lexical BM25 only).
- `channels.ids` / `channels.names`: Optional chat allowlist restricting indexing, search, and `grep` to selected chats.

## Indexing and search behavior

- `autorag refresh` runs `imsgcrawl --json sync` to merge new or edited messages into `archive.db`, then incrementally embeds only newly inserted or edited rows into the workspace sidecar (`sidecar.sqlite`).
- Deleted (`deleted_at`) and unsent/retracted (`date_retracted != 0`) messages are excluded from search, `grep`, and vectors.
- Sources are exposed as opaque virtual paths (`/imessage/<instance>/chunks/<id>`).
- For hybrid search details across chat archives, see [Hybrid search for chat archives](chat-hybrid-search.md).
