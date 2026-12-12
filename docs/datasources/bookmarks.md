---
title: "Browser bookmarks"
description: "Index Chromium bookmarks from Chrome, Arc, Brave, and Edge locally with folder-based scope narrowing and lexical search."
---

# Browser bookmarks

The `bookmarks` datasource reads Chromium `Bookmarks` JSON files in read-only mode across Chrome, Arc, Brave, and Edge and indexes saved links for lexical search. Use it for questions about saved links, reading lists, or curated bookmark folders without external crawlers or OAuth.

## Prerequisites

- At least one Chromium-based browser profile (`chrome`, `arc`, `brave`, or `edge`) on macOS, Windows, or Linux, or a custom `profilePath`.
- Nothing extra to install: AutoRAG reads the local `Bookmarks` JSON file directly in read-only mode without mutating browser state.

## Connect

Enable auto-discovery in `~/.autorag/config.json`:

```json
{
  "datasources": {
    "bookmarks": true
  }
}
```

Or narrow discovery to specific browsers, folders, or a custom `profilePath`:

```json
{
  "datasources": {
    "bookmarks": {
      "connector": {
        "browsers": ["chrome", "arc"],
        "profiles": ["Default"],
        "folders": ["Bookmarks Bar/Research"],
        "maxDocuments": 5000
      }
    },
    "work-bookmarks": {
      "type": "bookmarks",
      "connector": {
        "profilePath": "/path/to/browser/Profile 1"
      }
    }
  }
}
```

| Connector option | Default | Purpose |
| --- | --- | --- |
| `profilePath` | auto-discovered | Explicit `Bookmarks` file, profile directory, or user-data directory containing profiles. |
| `profileLabel` | `"custom"` (or `Default` / `Profile <N>`) | Opaque label used for custom `profilePath` virtual paths instead of exposing directory names. |
| `browsers` | `["chrome", "arc", "brave", "edge"]` | Subset of browsers to scan when `profilePath` is omitted. |
| `profiles` | `Default` and `Profile <N>` | Profile directory names to include when scanning a user-data root. |
| `folders` | all folders | Case-insensitive folder path prefixes to index (for example `"Research"` or `"Bookmarks Bar/AI"`). |
| `allowedScopes` | unrestricted | Trusted virtual-path prefixes enforced before merge; user `scope` intersects and never widens. |
| `allowedTags` | unrestricted | Trusted tag allowlist matched against the skill's configured tags. |
| `defaultDeny` | `false` | Deny retrieval and `grep` unless an explicit `allowedScopes` or `allowedTags` grant matches. |
| `maxDocuments` | `5000` | Maximum number of bookmarks indexed per fetch. |

Verify detection and run indexing:

```bash
autorag setup --format json
autorag refresh --method datasources
```

## What is indexed

- Chromium `roots` entries (`bookmark_bar`, `other`, `synced`, and any additional folder roots) are walked recursively.
- Each bookmark indexes its title, `url`, `folderPath`, `browser`, `profile`, and `addedAt` timestamp (decoded from WebKit microseconds since `1601-01-01T00:00:00Z`).
- Metadata carries `url`, `browser`, `profile`, `folderPath`, `folders`, `rootKey`, and optional `host`, `guid`, `addedAt`, and `lastUsedAt`.
- Chunk identifiers map to opaque virtual paths `/bookmarks/<instance>/<browser>/<profile>/<folder...>/chunks/<chunk-id>` so physical filesystem paths stay hidden.
- The chunk store persists to `<workspace>/.autorag/datasources/bookmarks/<instance>/chunks.json`.

## Search behavior

- Retrieval uses lexical BM25 (`bookmarks-lexical`) with folder-aware `scope` narrowing (see [Scope narrowing](search-semantics.md#scope-narrowing)).
- Passing a scope such as `/bookmarks/default/chrome` or `/bookmarks/default/chrome/Default/Bookmarks-Bar/Research` restricts results to that browser or bookmark subfolder.
- Time windows (`since` and `until`) filter natively against each bookmark's `date_added` timestamp (see [Time windows](search-semantics.md#time-windows)).
- Default poll cadence is 15 minutes while auto-refresh runs.

## Troubleshooting

| Symptom | Diagnostic | Fix |
| --- | --- | --- |
| `no Chromium Bookmarks files found` | `datasource-unavailable` | Open your browser or pass `connector.profilePath` to a `Bookmarks` file or profile directory. |
| `configured bookmarks profile path not found` | `datasource-unavailable` | Verify the configured `connector.profilePath` exists and is readable. |
| `configured bookmarks profile path is not accessible (permission denied)` | `datasource-permission-denied` | Grant read permission on the configured profile or `Bookmarks` file. |
| One profile file is malformed JSON | warning `datasource-index-failed` | Other valid profiles still index; inspect the reported browser/profile file. |
| All discovered bookmark files are empty | `datasource-empty` | Add bookmarks or widen `connector.folders`. |
