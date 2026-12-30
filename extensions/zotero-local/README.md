# Zotero (Local)

Search the Zotero library on this computer — papers, collections, tags, notes, PDF highlights and comments, and the text inside PDFs — directly from Dazzi and AutoRAG, without an account or a network connection.

## What you can ask

- "Which papers in my Thesis collection are about reranking?"
- "Find the sentences I highlighted about evaluation metrics."
- "Which paper says that fewer candidates cut the response time, and on which page?"

## Setup

1. Install [Zotero](https://www.zotero.org/) and open it once so that it creates its data folder.
2. If you moved that folder, copy its location from Zotero **Settings → Advanced → Files and Folders** into the Zotero Data Directory field. Otherwise leave the field empty.
3. Leave Include PDF Text on to search inside papers. Turn it off to keep the index small: about 300 papers add thousands of passages.
4. Turn on Include Group Libraries if you also want shared group libraries (off by default).

Zotero can stay open. The extension copies `zotero.sqlite` to a temporary folder, reads the copy, and deletes it. For PDF text it reads the `.zotero-ft-cache` files that Zotero writes inside its own `storage` folder. Nothing in your library is changed.

## Limits

- PDF text is what Zotero extracted. A PDF that Zotero has not indexed yet, that is not downloaded, or that is a scan without a text layer has no text, and a warning reports how many there are.
- Zotero reads the first 100 pages of a PDF by default. You can raise this in the search part of Zotero **Settings → Advanced**; a warning reports how many PDFs are cut short.
- Page numbers are positions in the PDF file, which can differ from the page numbers printed on the paper.
- Text inside EPUB files and web page snapshots is not indexed.
- Items in the Zotero trash, RSS feeds, and image or ink annotations without a comment are skipped.
- A single refresh holds about 15 MB, roughly 250 papers of 15 pages. Titles, notes, and annotations come first, then the text of the most recently changed PDFs. A warning reports how many PDFs were left out; for those, add the `storage` folder to AutoRAG as a regular folder.
- Zotero does not promise a stable database layout. If a Zotero update changes it, the refresh fails with the database error and the previous index stays in place.
