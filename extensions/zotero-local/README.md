# Zotero (Local)

Search the Zotero library on this computer — papers, collections, tags, notes, and PDF highlights and comments — directly from Dazzi and AutoRAG, without an account or a network connection. Add Zotero's `storage` folder to AutoRAG to search inside the PDFs as well.

## What you can ask

- "Which papers in my Thesis collection are about reranking?"
- "Find the sentences I highlighted about evaluation metrics."
- "Which paper says that fewer candidates cut the response time, and on which page?"

## Setup

1. Install [Zotero](https://www.zotero.org/) and open it once so that it creates its data folder.
2. If you moved that folder, copy its location from Zotero **Settings → Advanced → Files and Folders** into the Zotero Data Directory field. Otherwise leave the field empty.
3. To search inside PDFs, add the `storage` folder in your Zotero data folder (usually `~/Zotero/storage`) to the folders AutoRAG searches: `searchPaths` in the AutoRAG `config.json`. If you keep PDFs elsewhere as linked files, add that folder too. Then run `autorag refresh`.
4. To read scanned PDFs, set `parserOptions.ocr.enabled` to `true` in the AutoRAG `config.json`.
5. Turn on Include Group Libraries if you also want shared group libraries (off by default).
6. Optional: describe your library in the AutoRAG `config.json`, for example `"datasources": { "zotero-local": { "description": "Papers and notes on information retrieval for my thesis" } }`. The assistant uses this text to decide when to search Zotero.

Zotero can stay open. The extension copies `zotero.sqlite` to a temporary folder, reads the copy, and deletes it, so your library is never opened or changed.

## From a PDF result to the paper

AutoRAG reads the PDFs like any other file and reports the page when it can tell the pages apart. The path of a result contains the Zotero attachment key, for example `/Users/me/Zotero/storage/ABCD1234/paper.pdf`. Every paper from this extension lists the same full path and a link that opens the PDF in Zotero, so a search for the key finds the authors, collections, and tags. Linked files stored relative to Zotero's Linked Attachment Base Directory are listed relative to that folder; put the folder in front to get the full path.

To search inside the PDFs of one collection or tag, first list its papers with the filter, then search each listed path as the `scope` with `topK` 100. For exact words, one `autorag.grep` covers many papers: `"glob": "**/{ABCD1234,EFGH5678}/**"`.

## Limits

- Library, collection, tag, author, and year filters apply to papers, notes, and annotations, not to the PDF files themselves.
- Items in the Zotero trash, RSS feeds, and image or ink annotations without a comment are skipped. A PDF whose paper is in the trash stays searchable until you empty the trash.
- A single refresh holds about 15 MB of titles, notes, and annotations. In a larger library the most recently changed entries are kept and the rest cannot be searched. `autorag refresh --json` shows a warning with how many were left out.
- Zotero does not promise a stable database layout. If a Zotero update changes it, the refresh fails with the database error and the previous index stays in place.
- Removing the extension leaves its search index in `.autorag/datasources/zotero-local` inside the AutoRAG workspace. Delete that folder to remove the copied text as well.
