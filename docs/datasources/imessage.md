---
title: "iMessage (macOS Messages)"
description: "Index and search macOS Messages (iMessage, SMS, RCS) read-only from ~/Library/Messages/chat.db with BM25, semantic, hybrid retrieval, and exact grep."
---

# iMessage (macOS Messages)

The `imessage` datasource indexes macOS Messages (iMessage, SMS, and RCS) directly from `~/Library/Messages/chat.db` with no external CLI required. AutoRAG opens `chat.db` strictly read-only, decodes modern macOS `attributedBody` (`typedstream`) payloads, optionally resolves contact names from macOS Contacts, and maintains a workspace-local SQLite FTS5 + vector index under `.autorag/datasources/<name>/<instance>/imessage.sqlite`.

## Platform and permissions

- **macOS only (`darwin`).** On Linux and Windows, `imessage` is not offered and `autorag setup` reports `not supported on <platform>`.
- **Full Disk Access required.** macOS protects `~/Library/Messages/chat.db` and `~/Library/Messages/Attachments` with TCC. Grant **Full Disk Access** to the terminal or app running AutoRAG under **System Settings → Privacy & Security → Full Disk Access**, then restart the terminal/app.
- Without Full Disk Access, `autorag setup` reports `Full Disk Access permission required for Messages database` and `autorag refresh` surfaces a `datasource-permission-denied` diagnostic with the exact OS error.

## Configure

Add `imessage` under `datasources` in your trusted `config.json`:

```json
{
  "datasources": {
    "imessage": true
  }
}
```

Or customize options and chat allowlists:

```json
{
  "datasources": {
    "imessage": {
      "connector": {
        "databasePath": "~/Library/Messages/chat.db",
        "attachmentsPath": "~/Library/Messages/Attachments",
        "includeServices": ["iMessage", "SMS", "RCS"],
        "semantic": true
      },
      "channels": {
        "names": ["Family", "Launch Team"],
        "ids": ["+821012345678"]
      }
    }
  }
}
```

### Connector options

| Key | Type | Meaning |
|---|---|---|
| `databasePath` | string | Path to `chat.db` (default `~/Library/Messages/chat.db`). Supports a leading `~/`. |
| `attachmentsPath` | string | Path to the Messages attachments folder surfaced to the agent (default `~/Library/Messages/Attachments`). |
| `contactsDbPath` | string \| `false` | Optional AddressBook SQLite path override for resolving phone numbers/emails to contact names. Set `false` to disable Contacts lookups. |
| `includeServices` | string[] | Restrict indexing to specific Apple Messages services (e.g. `["iMessage", "SMS", "RCS"]`). Absent means all services. |
| `semantic` | boolean \| object | Enable or tune semantic vector indexing via AutoRAG's shared embedder (`batchSize`, `maxEmbedPerSync`). Set `false` for BM25-only. |

## Indexing and retrieval behavior

- **Read-only on `chat.db`.** AutoRAG never modifies `~/Library/Messages/chat.db` and closes the handle immediately after reading.
- **macOS Ventura+ `attributedBody` support.** Messages whose `text` column is `NULL` are decoded from Apple's `NSArchiver` (`typedstream`) `attributedBody` BLOB.
- **Noise filtering.** Tapback reactions (`associated_message_type != 0`), unsent/retracted messages (`date_retracted != 0`), and group system events (`item_type != 0`) are excluded.
- **Incremental updates.** Re-running `autorag refresh --method datasources` adds new messages, re-indexes edited messages, and prunes retracted/deleted or newly excluded chats from both FTS5 and vectors.
- **Hybrid-first search.** When an embedding backend is available, `search_datasource_imessage` runs reciprocal-rank fusion (`imessage-hybrid`) over FTS5 BM25 + cosine similarity, falling back to `imessage-bm25` on embedder failure.
- **Time windows and service filters.** `since`/`until` ISO-8601 windows and the `services` filter (`iMessage`, `SMS`, `RCS`) are applied natively in SQL before `topK`.
- **Exact grep.** Use `grep(path="/imessage", ...)` for exact literal or regex matches over indexed messages.
- **Secret redaction.** When `privacy.redact` is enabled, OTP codes and API tokens in SMS/iMessages are masked before indexing and embedding.
- **Attachments.** `~/Library/Messages/Attachments` (or `connector.attachmentsPath`) is surfaced via `attachmentRoots()` so the librarian can inspect saved photos, PDFs, or voice notes when referenced.
