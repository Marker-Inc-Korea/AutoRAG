---
title: "Microsoft Teams"
description: "Search locally archived Microsoft Teams chats and channels via teamscrawl with BM25 and incremental sidecar semantic search."
---

# Microsoft Teams

The `teams` datasource indexes Microsoft Teams messages archived locally by `teamscrawl`. `teamscrawl` reads the New Microsoft Teams desktop client's local Chromium IndexedDB cache on disk without Microsoft Graph, OAuth, Azure app registration, or tenant admin consent, and cumulatively upserts messages into `~/.teamscrawl/teamscrawl.db`.

Because AutoRAG attaches that SQLite archive read-only through its chat sidecar, Teams automatically gets BM25 ranking, exact-match `grep` (`path="/teams"`), and incremental semantic embeddings using your shared AutoRAG embedding backend (`inl` / MinSync).

## Prerequisites

1. Sign in to the New Microsoft Teams desktop client on macOS or Windows at least once so its local IndexedDB cache exists on disk.
2. Install the `teamscrawl` binary on your `PATH` (or point `connector.binaryPath` at it).
3. Run an initial sync to populate `~/.teamscrawl/teamscrawl.db`:

```bash
teamscrawl --json sync
```

## Configuration

Add a `teams` entry under `datasources` in `~/.autorag/config.json`:

```json
{
  "datasources": {
    "teams": {
      "type": "teams",
      "instanceId": "default",
      "description": "Work Microsoft Teams chats and channels.",
      "connector": {
        "databasePath": "~/.teamscrawl/teamscrawl.db"
      }
    }
  }
}
```

### Optional connector fields

- `binaryPath`: Explicit path to the `teamscrawl` executable when it is not on `PATH`.
- `databasePath`: Custom SQLite archive path (defaults to `~/.teamscrawl/teamscrawl.db`).
- `leveldbPath` / `sourcePath`: Explicit Teams IndexedDB LevelDB directory instead of auto-discovery.
- `profile`: Specific WebView2 profile folder name when multiple profiles exist.
- `account`: Restrict sync and sidecar search to one `tenantId:userId` account key.
- `sidecar`: Enabled by default (`false` disables BM25/semantic sidecar; `{ "semantic": false }` keeps lexical BM25 only).

## Indexing and search behavior

- `autorag refresh` runs `teamscrawl --json sync` to pull new or edited messages from the local Teams cache into `teamscrawl.db`, then incrementally embeds only newly inserted or edited rows into the workspace sidecar (`sidecar.sqlite`).
- Messages that Teams later evicts from its local cache remain preserved and searchable in `teamscrawl.db`.
- Sources are exposed as opaque virtual paths (`/teams/<instance>/chunks/<id>`).
- For hybrid search details across chat archives, see [Hybrid search for chat archives](chat-hybrid-search.md).
