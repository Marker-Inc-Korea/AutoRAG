# Zotero (Local)

Search the Zotero library on this computer — papers, collections, tags, notes, and PDF highlights and comments — directly from Dazzi and AutoRAG, without an account or a network connection.

## What you can ask

- "Which papers in my Thesis collection are about reranking?"
- "Find the sentences I highlighted about evaluation metrics."
- "What did I write in my notes on papers tagged to-read?"

## Setup

1. Install [Zotero](https://www.zotero.org/) and open it once so that it creates its data folder.
2. If you moved that folder, copy its location from Zotero **Settings → Advanced → Files and Folders** into the Zotero Data Directory field. Otherwise leave the field empty.
3. Turn on Include Group Libraries if you also want shared group libraries (off by default).

Zotero can stay open. The extension copies `zotero.sqlite` to a temporary folder, reads the copy, and deletes it, so your library is never opened or changed.

## Limits

- The text inside PDF files is not indexed, only their highlights and comments. Add the `storage` folder to AutoRAG as a regular folder if you want full text.
- Items in the Zotero trash, RSS feeds, and image or ink annotations without a comment are skipped.
- A single refresh holds about 15 MB of text. In a larger library the most recently changed entries are kept and a warning reports how many were left out.
- Zotero does not promise a stable database layout. If a Zotero update changes it, the refresh fails with the database error and the previous index stays in place.
