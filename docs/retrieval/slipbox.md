---
title: "Slipbox"
description: "How Slipbox links sources that answers used together, what its lines look like beside search results, and where they are hidden."
---

# Slipbox

Slipbox remembers which sources an answer used together, and why. When a later search finds one of those sources, the
result carries a line that names the others, so the agent can decide whether to open them too. A line is a hint: it
never hides, reorders, or rescores a result.

Slipbox is off by default. Turn it on in `config.json`:

```json
{ "slipbox": true }
```

or pass `slipbox: true` to `AutoRAGAgent`. A running stdio MCP server needs a restart after the change.

## What is recorded

After the final answer, the sources it cites are written as one run to `memory.json.slipbox.db`, beside the memory file.

- **Addresses.** Each cited chunk gives one address: a file, a file with `#page=N` or `#section=<heading>` when the chunk
  has a page or a heading, a datasource address such as `/slack/<instance>/chunks/<id>`, or a web URL exactly as cited. A
  search chunk that spans pages is recorded at its first page. Evidence that `read` returned across several pages,
  or from a document without page information, is recorded as the whole file.
- **Links.** Two or more sources in one answer become one **candidate** link. The same sources with the same reason
  update that link instead of adding another. One source alone is recorded without a link.
- **Reason.** The session model writes one short line on why the sources belong together, in a call after the answer. It
  receives the question, the answer, and the reasons already stored for the same sources, so it can repeat a reason that
  still fits. The call stops after 15 seconds or when you press Esc; then, as when it fails, the question itself becomes
  the reason.

A turn that cites nothing, and a run on the `config`, `organize`, or uncited `extra` branches, is not recorded. Recording
never changes the answer: a failure is reported as a `slipbox-record-failed` warning. The agent's own `readonly`
permission mode does not stop recording; a read-only MCP server does.

## What you see

Lines appear under the results of the first search, `semantic_search_local_docs`, `search_all_documents`, and the
`search_datasource_<id>` tools:

```text
candidate #7: /home/u/docs/sla.pdf#page=4, /slack/default/chunks/C1-10-000001 — Both state the current SLA
```

`#7` is the link, followed by its other sources and the reason. In MCP responses, and in
`autorag lite retrieve --json`, the same lines are in `results[].metadata.slipbox`.

- A candidate disappears from results after 20 recorded answers that do not use it again.
- A link appears once per search, even when it matches several results.
- A line shows up to 100 characters of the reason and two addresses, which are never shortened; the rest are counted as
  `+N more`. One result carries up to 10 lines and one search up to 2,000 characters of them. When lines are left out, a
  last line says how many.

If the lines cannot be read, the results come back without them and a `retrieval-method-failed` diagnostic names
`slipbox` as its source.

## Where lines are hidden

A line is dropped as a whole when any source of its link is:

- matched by `excludePaths`, including through a symlink;
- a local file outside the configured search folders;
- in a datasource this config does not include.

The record stays in the database, so the line returns when the config allows it again. These rules hide lines from search
output; they do not delete addresses or reasons that are already stored.

A [read-only MCP server](../agents/mcp-server.md#read-only-mode) turns Slipbox off completely, and results sent through a
relay never carry lines.

## Limits

- **Reasons are plain text.** They are stored unencrypted and sent to the model of every later session whose search
  shows the line. A reason written from one document can therefore reach a model in a session about another.
- **`[file:<path>]` cites the whole file.** Such a citation records every chunk of that file the conversation had seen.
- **A link can come from another conversation.** Every session that shares the memory file shares one Slipbox.
- **Lines only appear on search results.** `grep`, `read`, file-name search, and web search results have none. A first
  answer found with `grep` may not show them.
- **The same thing can have two addresses.** Web URLs are compared exactly, so a redirect, a trailing slash, or a tracking
  parameter makes another address. A token in a URL is stored as it is. Datasource `grep` addresses and exact duplicate
  copies may also differ from the address a search returns.
- **MCP masks secrets in URLs.** A URL that contains a credential is shown with `[REDACTED:…]` and cannot be opened from
  the line.
- **A file reached through a symlink to a place outside the search folders** is recorded at its real path, so its link is
  hidden.
- **A glob in `excludePaths` is matched against real paths.** When the part before the wildcard goes through a symlink, the
  glob can miss the recorded address and the line stays visible. A plain path has no such limit.
- **Datasources are checked by name.** When two instances of one datasource exist and one is removed, links to the
  removed instance stay visible.
- **Links cannot be confirmed, edited, or cut yet.** Every link is a candidate.
