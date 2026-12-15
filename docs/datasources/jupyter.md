---
title: "Jupyter Server"
description: "Index notebook cells from a Jupyter Server folder through its Contents API and search them cell by cell from AutoRAG."
---

# Jupyter Server

The `jupyter` datasource reads notebooks from a trusted Jupyter Server (or a JupyterHub single-user server) through its read-only Contents API and indexes every non-empty cell for lexical and, when an embedder is available, semantic search. Use it when experiment notes, result tables, and saved outputs live on a notebook server rather than in a local folder. The notebooks stay on the server; AutoRAG never copies them into a central store and never runs a cell.

Local `.ipynb` files need no datasource: the default parser reads them during an ordinary refresh (see [Parsing and languages](../indexing/parsing-and-languages.md)).

## Prerequisites

- A running Jupyter Server reachable over `http` or `https`.
- The server token in an environment variable, normally `JUPYTER_TOKEN`. The connector sends it as `Authorization: token <value>`.

::: tip
The token lives only in the environment. `connector.tokenEnv` names the variable; the factory ignores a literal `token` in config, so the value is never written to `~/.autorag/config.json`.
:::

## Connect

Add a `datasources` entry to `~/.autorag/config.json`:

```json
{
  "datasources": {
    "jupyter": {
      "connector": {
        "baseUrl": "http://127.0.0.1:8888",
        "root": "experiments",
        "tokenEnv": "JUPYTER_TOKEN"
      }
    }
  }
}
```

| Connector option | Default | Purpose |
| --- | --- | --- |
| `baseUrl` | none (required) | Server URL, including any JupyterHub prefix such as `https://hub.example/user/me`. Must be `http` or `https` without embedded credentials. |
| `root` | server root | Server-relative folder to index. `.` and `..` segments are rejected. |
| `tokenEnv` | `JUPYTER_TOKEN` | Name of the environment variable holding the token. |
| `maxNotebooks` | `500` | Cap on notebooks fetched per refresh. |
| `maxDepth` | `8` | Folder depth below `root` that is walked. |
| `timeoutMs` | `15000` | Per-request timeout. |
| `semantic` | on when an embedder is available | `false` (or `{ "enabled": false }`) keeps the datasource lexical-only: no embedding calls, no vector index, no `<name>-semantic` method. |

Then index it:

```bash
autorag refresh --method datasources
```

## What is indexed

- The connector only sends `GET /api/contents/<path>` requests for `root` and the folders under it. It never calls the kernel, session, or terminal APIs, and it refuses HTTP redirects. Entries the server reports outside `root` are skipped with a warning.
- One document per non-empty cell. Cells are numbered from 1 in notebook order, and empty cells still count, so `cellIndex` matches the position a user sees in JupyterLab.
- Markdown and raw cells keep their source as is, including table headers. Code cells keep their source plus the outputs already saved in the notebook: `stream` text, `text/plain` results, and `error` name and value. Images and other binary outputs are dropped.
- Metadata carries `path` (server-relative), `cellIndex`, and `cellType`. The document time is the notebook's `last_modified`.
- Chunk identity is the opaque source `/jupyter/<instance>/chunks/<chunk-id>`. The hierarchy, also used by `grep` and `describeSources`, is `/jupyter/<instance>/contents/<path>/cells/<cellIndex>`, so notebooks with the same file name in different folders never collide.
- The chunk store persists to `<workspace>/.autorag/datasources/jupyter/<instance>/chunks.json`; without a workspace it is in-memory only.

## Search behavior

- Lexical BM25 (`jupyter-lexical`) and, when an embedder is available, semantic retrieval (`jupyter-semantic`) through AutoRAG's shared embedder, the same way as the [GitHub Gist](github-gist.md) datasource. Cell content stays on the machine for local embeddings.
- Semantic vectors live in `<workspace>/.autorag/datasources/<name>/<instance>/vectors.json`, keyed by chunk id with a content hash: unchanged cells are never re-embedded and removed cells are pruned.
- A `scope` narrows within the connection, for example `/jupyter/**` (see [Scope narrowing](search-semantics.md#scope-narrowing)).
- Default poll cadence is 15 minutes while auto-refresh runs. Queries only read the stored index.

## Troubleshooting

| Symptom | Diagnostic | Fix |
| --- | --- | --- |
| `not-configured: connector.baseUrl must be an http(s) URL` | `datasource-unavailable` | Set `connector.baseUrl`. |
| `not-configured: GET /api/contents/<root>?... -> HTTP 404: ...` | `datasource-unavailable` | `root` does not exist on the server. |
| `auth: ... -> HTTP 403: ... (no token sent: JUPYTER_TOKEN is unset)` | `datasource-auth-error` | Jupyter Server answers 403, not 401, when no token arrives. Export the variable named by `tokenEnv`. |
| `auth: ... -> HTTP 401: ...` | `datasource-auth-error` | The server rejected the credentials. A 401 on any request fails the whole fetch. |
| `permission: ... -> HTTP 403: ...` | `datasource-permission-denied` | A token was sent but refused. Jupyter Server also answers a wrong token with 403, so check the token value first, then JupyterHub scopes. |
| `unavailable: GET ... failed: ...` | `datasource-unavailable` | The server is down, the URL is wrong, or it answered with a redirect. |
| `semantic-unavailable: …` | warning `datasource-index-failed` | The embedder failed; indexing and lexical search continue. Start `inl serve --idle-timeout 0` or configure `minSync.embedder` (see [Embedding backends](../indexing/embedding-backends.md)). |
| One folder or notebook failed | warning `datasource-index-failed` | Other notebooks still index; the warning carries the HTTP status and body, or the notebook parse error. |
| Fetch returned no documents | info `datasource-empty` | `root` has no notebooks with non-empty cells. |
