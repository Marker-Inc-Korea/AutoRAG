---
title: "Browser bookmarks"
description: "Index Chromium bookmarks from Chrome, Arc, Brave, and Edge locally with folder-based scope narrowing and lexical search."
---

# Browser bookmarks

The `bookmarks` datasource reads Chromium `Bookmarks` JSON files in read-only mode across Chrome, Arc, Brave, and Edge and indexes saved HTTP/HTTPS links for lexical search. Use it for questions about saved links, reading lists, or curated bookmark folders without external crawlers or OAuth.

## Prerequisites

- At least one Chromium-based browser profile (`chrome`, `arc`, `brave`, or `edge`) on macOS, Windows, or Linux, or a custom `profilePath`.
- Nothing extra to install: AutoRAG reads the local `Bookmarks` JSON file directly in read-only mode without mutating browser state.

## Platform compatibility

- Path discovery rules for macOS, Windows, and Linux are implemented and verified against synthetic filesystem fixtures.
- End-to-end validation in a real environment was performed on macOS; real-host validation on Windows and Linux has not been performed.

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
        "profiles": ["Default", "Profile 1"],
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

### Setup detection behavior

- `autorag setup` uses the same `discoverBookmarkFiles()` discovery logic as `BookmarksConnector`, honoring `connector.profilePath`, `connector.browsers`, `connector.profiles`, platform, and environment variables.
- `bookmarks` is reported as `configured` only when at least one matching `Bookmarks` file exists on disk.
- Empty `profilePath` directories, missing paths, and non-matching browser or profile filters report `skipped` (`native store is not present`).
- `configured` confirms matching `Bookmarks` file presence, not JSON parseability or read permissions of every discovered file; parse or permission failures surface during `autorag refresh` diagnostics.

## What is indexed

- Chromium `roots` entries (`bookmark_bar`, `other`, `synced`, and any additional folder roots) are walked recursively.
- Each accepted bookmark indexes its title, sanitized `url`, `folderPath`, `browser`, `profile`, and `addedAt` timestamp (decoded from WebKit microseconds since `1601-01-01T00:00:00Z`).
- Metadata carries sanitized `url`, `browser`, `profile`, `folderPath`, `folders`, `rootKey`, `host`, and optional `guid`, `addedAt`, and `lastUsedAt`.
- Chunk identifiers map to opaque virtual paths `/bookmarks/<instance>/<browser>/<profile>/<folder...>/chunks/<chunk-id>` so physical filesystem paths stay hidden.
- The chunk store persists to `<workspace>/.autorag/datasources/bookmarks/<instance>/chunks.json`.

## URL privacy and limitations

### URL filtering and sanitization

URL privacy rules are enforced directly by `BookmarksConnector` and `BookmarksSkill`, independently of the optional global `secretRedactionEnabled()` setting:

- **Supported schemes only:** Only valid `http:` and `https:` URLs are indexed. Unsupported schemes (`file:`, `javascript:`, `data:`, `chrome:`, `edge:`, `brave:`, `arc:`, `about:`) and malformed URLs are excluded without echoing raw URLs in diagnostics.
- **Embedded credentials removed:** URL `username` and `password` components are stripped before generating content, metadata, or document hashes.
- **Sensitive query parameters removed:** Case-insensitive, percent-encoded, and duplicate sensitive query parameters (including `token`, `access_token`, `refresh_token`, `id_token`, `api_key`, `apikey`, `key`, `secret`, `client_secret`, `password`, `auth`, `authorization`, `code`, `session`, `session_id`, `sig`, and `signature`) are stripped while preserving ordinary non-sensitive query parameters.
- **Fragments stripped:** URL `#...` fragments are removed unconditionally so fragment-borne tokens or session state are never indexed.
- **URL-shaped titles sanitized:** Bookmark titles that match or embed the raw URL are rewritten to use the sanitized URL.
- **Cached index protection:** Read-time sanitization excludes unsupported schemes and strips credentials, sensitive parameters, and fragments from legacy `chunks.json` entries during `retrieve` and `grep`. Run `autorag refresh --method datasources` to rewrite `chunks.json` and purge older unsafe entries from disk.

### Privacy limitations

- URL sanitization is not a comprehensive PII detection system.
- Bookmark titles and folder names may still contain personal information.
- Hostnames and URL paths may contain sensitive identifiers or internal names.
- Unrecognized query parameter names may still carry sensitive values.
- The `bookmarks` datasource indexes bookmark metadata locally and never crawls full webpage content.

## Search behavior

- Retrieval uses lexical BM25 (`bookmarks-lexical`) with folder-aware `scope` narrowing (see [Scope narrowing](search-semantics.md#scope-narrowing)).
- Hierarchy segments in canonical source identifiers are normalized via `sanitizeIdSegment()` (for example, `Profile 1` becomes `Profile-1-e7be810d`, and `Bookmarks Bar` becomes `Bookmarks-Bar-d6700cd2`).
- Both raw Chromium names and canonical segment IDs are supported in `scope` and `allowedScopes`:
  - Raw profile scope: `/bookmarks/default/chrome/Profile 1`
  - Raw folder scope: `/bookmarks/default/chrome/Default/Bookmarks Bar/Research`
  - Raw `Other Bookmarks` scope: `/bookmarks/default/chrome/Default/Other Bookmarks`
  - Canonical scope: `/bookmarks/default/chrome/Profile-1-e7be810d/Bookmarks-Bar-d6700cd2/Research`
- Canonical source identifiers can be inspected from `describeSources()` or the `source` field on retrieval results.
- Unhashed hyphen-only guesses (such as `Profile-1` or `Bookmarks-Bar`) are **not** aliased to `Profile 1` or `Bookmarks Bar`; they only match profiles or folders literally named `Profile-1` or `Bookmarks-Bar`, preventing ambiguous authorization collisions.
- Supported wildcards follow `search-semantics.md`: `*` matches a single segment and `**` matches nested descendants. Any scope containing `*` is matched literally, so nested folder globs require a trailing `/**` (for example `/bookmarks/default/chrome/*/Bookmarks Bar/Research/**` or `/bookmarks/default/chrome/Profile*/**`).
- `allowedScopes` uses the same normalization and fails closed on `.`, `..`, `#`, or null bytes; user-supplied `scope` only intersects and can never widen `allowedScopes`.
- Time windows (`since` and `until`) filter natively against each bookmark's `date_added` timestamp (see [Time windows](search-semantics.md#time-windows)).
- Default poll cadence is 15 minutes while auto-refresh runs.

## Troubleshooting

| Symptom | Diagnostic | Fix |
| --- | --- | --- |
| `no Chromium Bookmarks files found` | `datasource-unavailable` | Open your browser or pass `connector.profilePath` to a `Bookmarks` file or profile directory. |
| `configured bookmarks profile path not found` | `datasource-unavailable` | Verify the configured `connector.profilePath` exists and is readable. |
| `configured bookmarks profile path is not accessible (permission denied)` | `datasource-permission-denied` | Grant read permission on the configured profile or `Bookmarks` file. |
| One profile file is malformed JSON | warning `datasource-index-failed` | Other valid profiles still index; inspect the reported browser/profile file. |
| All discovered bookmark files are empty or had no HTTP/HTTPS links | `datasource-empty` | Add HTTP/HTTPS bookmarks or widen `connector.folders`. |
