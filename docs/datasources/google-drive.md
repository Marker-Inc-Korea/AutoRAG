---
title: "Google Drive"
description: "Index My Drive or a shared drive folder tree and check stored citations against the current files."
---

# Google Drive

Search files from My Drive alongside local documents. The connector follows subfolders from the selected root. You can choose a folder in My Drive or a shared drive, including a shared drive’s root. It follows actual folder membership and skips shortcut targets. Items under “Shared with me” are included when you connect their folder.

| File in Drive | Searchable content |
| --- | --- |
| Google Docs | Markdown export |
| Google Sheets | Workbook export with all worksheets |
| Google Slides | Presentation export with text from slides |
| Uploaded PDF, DOCX, XLSX and PPTX | Text from the downloaded original, extracted locally |
| TXT, Markdown and CSV | Text or table content |
| Other files and shortcuts | File name and catalog metadata |

The local PDF parser extracts embedded text; an image-only PDF can have no searchable body. File reads are limited to 50 MiB each and Google enforces its own export limits. A corrupt or oversized document stays in the catalog by name. A temporary parsing worker failure keeps any previous version until the next refresh.

## Connect a folder

1. Enable the Google Drive API in your Google Cloud project. Configure the OAuth consent screen and add the account whose Drive you will search under **Audience → Test users** if the app is in testing.
2. Create a **Desktop app** OAuth client, select **Use this client for an AI-powered agent** for this AutoRAG connection, and download its JSON to a private directory outside your workspace and search paths. For a specific folder, copy the ID after `/folders/` in its Drive URL.
3. Run the command below for My Drive, or add `--folder FOLDER_ID` to select a narrower tree or a shared drive. Approve read-only Drive access in the browser. For a remote terminal, use `--no-browser` and make its loopback callback reachable.

```bash
autorag connect google-drive --client-json /private/path/desktop-client.json
autorag refresh --method datasources
```

Google grants the read-only scope for the account. AutoRAG limits listing, downloads and citation checks to the configured folder tree. Connecting without a folder resolves the signed-in account’s My Drive root ID. It stores the refresh token and client credentials in the OS credential store and the folder ID in the AutoRAG configuration. Connecting another folder switches the default connection. For an External OAuth app in Testing, Google expires this refresh token after seven days. Reconnect to renew it. Publishing an app that requests the restricted Drive read-only scope may require verification. [Google token lifetimes](https://developers.google.com/identity/protocols/oauth2#expiration) · [Drive authorization scopes](https://developers.google.com/workspace/drive/api/guides/api-specific-auth)

If authorization succeeds but setup fails, retry with the correct folder. You can remove the grant under your Google Account’s connected apps. Google revocation can invalidate other clients and scopes in the same project.

## Search and refresh

Refresh lists each folder in the tree and retrieves content for new or revised files. A complete scan removes files that left the tree. Failed reads for an inaccessible subfolder produce a diagnostic and remove its indexed descendants. A failed listing, temporary outage or rate limit leaves the previous index available. If a document changes during export, its last indexed version stays searchable until a later refresh gets a stable copy. If Drive denies access to the document or its export, AutoRAG removes its indexed text. Other documents still update in both cases. Use `--json` to inspect per-document diagnostics. The workspace holds the local index. Configure its search paths as usual to include local documents in the same search.

The existing datasource planner and session model select searches. The dedicated `search_datasource_google_drive` tool accepts a query and `topK`. The model can request `view: ["catalog"]` to inspect titles, file IDs, types and modification times, then pass a chosen document’s `scope` to search its Markdown. The catalog ranks title matches first and fills the remaining slots with recently modified documents. Use a small candidate set for a focused question. Increase `topK` and broaden the query to include more context. You can use the Qwen model already configured for your session.

## Check a citation

```bash
autorag evidence SESSION_ID --result 1
autorag evidence SESSION_ID --result 1 --json
```

Each citation identifies the folder, Drive file, version and chunk. On inspection AutoRAG checks the original document's metadata. An unchanged version needs no export. A new version triggers a fresh export or download to check whether the stored excerpt still occurs. Binary documents use the same local parser for indexing and comparison. The report preserves the historical excerpt and shows a preview of the current document when the excerpt has changed. Loss of access or a disconnected folder produces an unavailable status.

During a search AutoRAG checks the versions of Drive documents selected from retrieval memory or cited in the answer. Checks within that search share one metadata request per document. When the version differs, the checker compares the saved quote to the current export. It retains matching quotes and withholds changed or unverifiable evidence. Catalog citations compare the metadata text, including its modification time. Run refresh to index the new text.

[Google desktop OAuth](https://developers.google.com/identity/protocols/oauth2/native-app) · [Google Workspace export formats](https://developers.google.com/workspace/drive/api/guides/ref-export-formats)
