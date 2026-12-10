---
title: "Apple Notes"
description: "Index the macOS Notes app from a read-only snapshot of its local database and search it lexically or semantically from AutoRAG."
---

# Apple Notes

The `apple-notes` datasource indexes the notes you keep in the macOS Notes app. It reads the Notes app's own local database and needs no extra CLI, account, or token.

## Prerequisites

- **macOS only (`darwin`).** On Linux and Windows, `apple-notes` is not offered and `autorag setup` reports `not supported on <platform>`.
- **Full Disk Access** for the terminal or app running AutoRAG, under **System Settings → Privacy & Security → Full Disk Access**. macOS protects the Notes group container.

## Connect

Add a `datasources` entry to `~/.autorag/config.json`:

```json
{
  "datasources": {
    "apple-notes": {}
  }
}
```

| Connector option | Default | Purpose |
| --- | --- | --- |
| `databasePath` | `~/Library/Group Containers/group.com.apple.notes/NoteStore.sqlite` | A different `NoteStore.sqlite`, for example one taken from another Mac. |
| `statePath` | `<workspace>/.autorag/datasources/apple-notes/<instance>/state.json` | Incremental-cursor file. Without a workspace, every fetch is a full sync. |

Semantic retrieval is a skill option, written under `connector` and taken out before the connector sees the rest. `connector.semantic: false` (or `{ "enabled": false }`) keeps the datasource lexical-only: no embedding calls, no vector index, no `<name>-semantic` method.

Then index it:

```bash
autorag refresh --method datasources
```

## What is indexed

- Each refresh clones `NoteStore.sqlite` and its `-wal` file into a temporary directory (a copy-on-write clone on APFS), reads the clone read-only, and deletes it. Notes the app has not checkpointed yet are included, and no SQLite connection is opened on the live files. A refresh that is killed midway leaves the clone in the temporary directory.
- Refresh is incremental: a persisted cursor of modification date and folder per note decides which note bodies are read and decoded. Deleted notes, notes moved to Recently Deleted, and notes whose text was emptied leave the index.
- Document content is the note's plain text; the title is the Notes title, the hierarchy is the folder path (`folders/<folder>/<subfolder>`, each name sanitized like other source segments, with the original path kept in `metadata.folder`), and the time is the modification date.
- Sources are `/apple-notes/<instance>/chunks/<chunk-id>`; the chunk id is the sanitized note identifier (with a `-p<n>` suffix when a note splits into several chunks).
- Not indexed: locked (password-protected) notes, notes with no body in the local database, and anything that is not plain text in the note body (tables, drawings, images, and other attachments). Locked notes, notes without a local body, and notes whose body could not be decoded are counted in a refresh warning; an undecodable note keeps its previously indexed text.
- Chunks and semantic vectors live in the workspace datasource store (`<workspace>/.autorag/datasources/apple-notes/<instance>/`).

## Search behavior

- Lexical BM25 (`apple-notes-lexical`) and, when an embedder is available, semantic retrieval (`apple-notes-semantic`) through AutoRAG's shared embedder. Note text stays on the machine for local embeddings.
- A `scope` narrows within the connection, for example `/apple-notes/**` (see [Scope narrowing](search-semantics.md#scope-narrowing)).

## Troubleshooting

| Symptom | Diagnostic | Fix |
| --- | --- | --- |
| `cannot read Apple Notes database … (grant Full Disk Access …)` | `datasource-permission-denied` | Grant Full Disk Access to the app running AutoRAG, then refresh again. |
| `cannot read Apple Notes database …: ENOENT …` | `datasource-unavailable` | Open the Notes app once, or fix `connector.databasePath`. |
| `cannot read Apple Notes database …: no such column: …` | `datasource-index-failed` | The database lacks a column AutoRAG reads; the SQLite error names it. Report the message and the macOS version in an issue. |
| `skipped … note(s) …` | warning `datasource-index-failed` | Nothing to fix; the message counts locked, body-less, and undecodable notes. |
| `semantic-unavailable: …` | warning `datasource-index-failed` | The embedder failed; indexing and lexical search continue (see [Embedding backends](../indexing/embedding-backends.md)). |
