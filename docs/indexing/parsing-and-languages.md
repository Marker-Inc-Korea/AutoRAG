---
title: "Parsing and languages"
description: "Which file formats AutoRAG parses, how it selects OCR languages, and how it bounds, cancels, and resumes parsing."
---

# Parsing and languages

This page documents the parsers AutoRAG uses for each format, how the global `languages` setting selects OCR, and how a parse is bounded, cancelled, and resumed across refreshes.

## Document languages

One global `languages` setting describes the corpus. It is resolved from `--languages`, then `AUTORAG_LANGUAGES`, then `languages` in the config file, and falls back to `["ko", "en"]`. The first entry is the primary language.

Supported tags: `ko`, `en`, `ja`, `zh-hans`, `zh-hant`, `fr`, `de`, `es`, `ru`, `it`, `pt`, `vi`, `th`, `ar`, `hi`. The set is curated because every tag must map to a Tesseract traineddata code. Format parsing itself is language-agnostic; `languages` only selects the OCR engine (below).

## Parsers by extension

| Extension | Parser |
| --- | --- |
| `.hwp` `.hwpx` `.hml` `.hwpml` `.pdf` `.docx` | `kordoc` (nested tables, no Java) |
| `.xlsx` `.xlsm` `.xlsb` `.xls` `.ods` | built-in spreadsheet reader (SheetJS) |
| `.csv` `.tsv` | built-in CSV reader (CP949/EUC-KR aware) |
| `.sqlite` `.sqlite3` `.db` | built-in SQLite reader (table schemas and a bounded row preview) |
| `.pptx` | built-in PPTX reader (paragraphs, tables, charts, SmartArt, and speaker notes in slide order) |
| `.eml` | built-in mail reader |
| `.html` `.htm` `.xhtml` | built-in HTML reader (`<meta>` charset and CP949/EUC-KR aware) |
| `.txt` `.text` `.md` `.markdown` | plain text (CP949/EUC-KR aware) |
| `.png` `.jpg` `.jpeg` `.webp` | `kordoc` image OCR when `parserOptions.ocr.enabled` is `true`, or direct multimodal embedding under `native-multimodal:google/embeddinggemma-2` |
| `.mp3` `.m4a` `.wav` `.flac` `.ogg` `.opus` `.aac` `.mp4` `.m4v` `.mov` `.mkv` `.webm` | direct multimodal time-window embedding, only when `native-multimodal:google/embeddinggemma-2` is configured and `ffmpeg` is available |

`.bmp` and `.tiff` are not parsed: kordoc rejects both as unsupported. A file with no registered parser is not parsed. A source larger than the parse-size cap (default 50 MiB), or an image too small to OCR, is skipped with a `parser-skipped` diagnostic.

`.html`, `.htm`, and `.xhtml` files are converted to markdown with the same converter web fetch uses: headings, lists, tables with a header row, and links are kept, and `<script>` and `<style>` content is dropped. Text is written without markdown escapes, so an exact grep finds `config_file_name`, and a `data:` image or link keeps only its alt or link text. In `.xhtml` files, `<![CDATA[...]]>` content is kept as text. The encoding is the byte-order mark when there is one; otherwise a declared ISO-2022-JP charset when the bytes contain its escape sequences; otherwise UTF-8 when the bytes are valid UTF-8 or have at most one bad byte per hundred non-ASCII characters, even if the page declares another charset; otherwise the `<meta>` charset unless it names a UTF encoding; otherwise UTF-8 with stray bytes; otherwise, from the first MiB, chardet's Shift_JIS, EUC-JP, GB18030 or Big5 guess at confidence 50 or more, or, when its guess is a single-byte encoding and the non-ASCII bytes do not all pair up as KS X 1001 Korean, the single-byte encoding the text outside tags, script and style points to, so a page whose server named the charset only in the HTTP header still reads; otherwise the detection `.txt` files use (UTF-8, then CP949/EUC-KR, then chardet on the whole file). A UTF-8 page under a wrong legacy label with more stray bytes than that, such as a short page with one stray byte, is read as the label says.

## Spreadsheets, CSV, and TSV

The spreadsheet reader emits each sheet under a `## <sheet>` heading (with `(hidden)` for hidden sheets) and emits table titles once above the block as `### <title>`. Detected tables render as compact GFM Markdown tables with a single header row per table and a `Row` column preserving the exact 1-based Excel/CSV row number so MinSync's Markdown table chunker can repeat the header once per chunk and inject sheet/table headings via `HeadingContext`:

```markdown
## 예산총괄

### 2026년 연구개발비 편성표 (단위: 천원)

| Row | 구분 | 비목 | 산출근거 | 편성액 | 비율(%) | 비고 |
|---|---|---|---|---|---|---|
| 4 | 직접비 | 인건비 | 책임 1명 × 12월 / 참여 2명 × 12월 | 742,000 | 32.1% | 내부 |
```

Values are what the spreadsheet shows: cached formula results with their number formats (`742,000`, `32.1%`, dates). A format that scales the stored number keeps that number too (`742천원 (742000)`); a formula saved without a result shows its formula (`=SUM(B2:B3)`). Titles above a table become its `###` caption heading, merged group headers become `상반기 > 1월`, literal `|` characters in table headers and cells are escaped as `\|`, and several tables on one sheet are kept apart. Wide tables whose header or rows exceed the chunker token budget are sliced horizontally into column-group sub-tables that repeat `Row` and the first key column (when space allows), each with its own single header row. Oversized single cells are split across continuation table rows without dropping text. A first row counts as the header only with clear evidence (a merged group header, or at least three rows below it with a mostly numeric, date, or formula column); otherwise rows stay headerless as `[<sheet>!<range>] <val1> | <val2> | ...` (with any title emitted once as `### <title>` above), so a form's label/value cells are never relabelled. Sheets are read up to 100,000 rows each; a longer sheet is indexed partially with a `parser-warning` diagnostic.

`.csv` and `.tsv` produce the same Markdown tables and headerless blocks, with the file name in place of the sheet name. Bytes decode as UTF-8 (with or without BOM) or CP949/EUC-KR, quoted fields keep separators, line breaks, and doubled quotes, and values stay exactly as written (`00123` and `=1+2` are not converted). `.tsv` is tab-separated; a `.csv` follows Excel's `sep=;` first line when present and otherwise picks the separator (`,` `;` tab `|`) that splits its first lines most consistently. CSV and TSV rows are capped at 100,000 per file.

## SQLite databases

SQLite previews are enabled by default in search folders. Preview text is stored in the local mirror and index. Retrieved text can reach a remote model if you use one. Exclude private application databases before the first refresh, for example with `"excludePaths": ["**/cookies.sqlite", "**/private-app/**"]` in your [configuration](../reference/configuration.md).

The parser keeps column definitions but omits values for common credential names such as `password`, `access_token`, `api_key` and `session_id`. It also omits `value` in tables named `cookies` or `moz_cookies`. Names alone cannot identify every secret. Other fields, including URLs, notes and generic key-value stores, can still contain private data.

A `.sqlite`, `.sqlite3`, or `.db` file becomes one section per table: its columns with their types, primary keys, and foreign keys, the row count, and a preview of its rows. The preview makes a database findable; it is not a full copy. A question that needs every row, such as a total or a maximum, has to query the source file.

| Limit | Value |
| --- | --- |
| Tables per file | 200 |
| Columns per table | 100 |
| Rows per table | the last 500 by `rowid`, or the first 500 for a `WITHOUT ROWID` table |
| Characters per text value | 300 |
| Preview characters per table | 64,000 |
| Characters per table or column name | 100 |
| Row count | exact up to 1,000,000 |
| Characters per file | about 512,000 (table structures come first, then the row previews that still fit) |

- **Row order.** The last rows are found through `rowid`, `_rowid_`, or `oid`, whichever no column of the table uses as its name, including columns past the 100 shown. When columns use all three, there is no ordering guarantee: the preview may not be the last rows.
- **Preview budget.** Each table gets up to 64,000 characters of cell text. The first row may exceed this per-table limit if it fits the file budget. When a row ID is available, the parser selects the highest IDs first and displays them in ascending order.
- **File budget.** The parser reserves space for schemas first, then divides the remaining space among tables with rows and previewable columns. Unused space carries forward. Only complete rows that fit with their Markdown headers are shown. A table may have no preview if even one row does not fit. A failed count or row read produces a warning and keeps the readable schema.
- **Skipped content.** Views, virtual tables, their shadow tables, and SQLite's own tables are not listed. A binary value is shown as its size, and a virtual generated column is listed without its values.
- **The source is never written.** The file is opened read-only without creating `-wal` or `-shm` files next to it. When a `-wal` file holds changes that are not merged yet, the database is read from a temporary copy so those changes are included.
- **Databases in use.** A database with an unfinished rollback-journal transaction, one that changes while it is read, or one with a `-wal` file and more than 50 MiB in total is skipped with `source-read-failed` (`EBUSY`). Its last good text is kept and the next refresh tries again.
- **Refresh only.** A database is not re-read on demand when the agent opens it, and two databases are never reported as identical versions or duplicate text from their previews.
- **Change detection follows the database file.** A change that only reaches the `-wal` file is picked up by the first refresh after the application merges it.
- **Other `.db` files.** Refresh reports a `parser-warning` and indexes no text for encrypted or non-SQLite files such as `Thumbs.db`. The `read` tool can still open a regular UTF-8 text file with a `.db` suffix up to 1 MiB when it has no mirror.
- **Size.** SQLite files are read in place, so they follow the 2 GiB media cap instead of the 50 MiB parse-size cap.

## Presentations (PPTX)

The PPTX reader writes one page per slide, in the order the presentation lists the slides, and keeps the content of a slide in document order:

- **Headings and bullets.** A title placeholder becomes a `#` heading. Paragraphs of a body placeholder become list items indented by their level, unless the paragraph or the slide layout switches the bullet off. A paragraph with an explicit bullet or number is listed wherever it sits.
- **Tables.** A table becomes a Markdown table with its first row as the header. Merged cells keep every row at the same column count; the cells a merge covers stay empty.
- **Charts.** An embedded chart becomes its title, its axis titles, and a Markdown table of its cached series, at the chart's place on the slide. Numbers follow the chart's number formats (percentages, dates). Scatter and bubble charts list an `x` column, the series values, and the bubble `size`.
- **SmartArt.** A diagram becomes a nested list that follows its hierarchy.
- **Speaker notes** follow the content of their slide.

A deck is read up to 2,200 slide, notes, layout, chart, and diagram parts, 20 MB of XML, and 20,000 text chunks; a deck past a cap is skipped as `parser-failed`. A chart or SmartArt diagram that is missing, broken, or over budget is left out with a `parser-warning` diagnostic, and the rest of the deck is still indexed.

## Images and scanned pages

Image files and scanned PDF pages become searchable through one switch, `parserOptions.ocr.enabled` (default `false`). It is off by default so indexing downloads no recognition model and never OCRs a photo library. With it off, image files are not parsed and scanned pages stay unrecognized. A document whose parsed body is empty and whose parser flagged it as needing OCR (a scanned PDF) is recorded as skipped with reason `needs-ocr` instead of committed as an empty mirror; `autorag refresh` and a later `autorag status` name the file with a `needs-ocr` warning until a refresh reads it. An empty mirror committed before this skip existed stays unflagged until it is read again; after upgrading, run `autorag refresh --force` once to turn those entries into `needs-ocr` skips.

```json
{ "languages": ["ko", "en"], "parserOptions": { "ocr": { "enabled": true } } }
```

`kordoc` owns both inputs. The configured `languages` pick the engine:

| `languages` | Engine | First-use download |
| --- | --- | --- |
| only `ko` and/or `en` | kordoc built-in PP-OCRv5 (local CPU) | ~18 MB from Hugging Face, cached in `~/.cache/kordoc/models` |
| any other tag (`ja`, `zh-hans`, `fr`, `de`, …) | Tesseract, all configured languages at once (e.g. `kor+jpn`) | traineddata per language from the jsDelivr CDN, cached under `<workspace>/.autorag/models/tessdata` |

The built-in model has no kana, han, Cyrillic, Thai, Arabic, or Devanagari characters and drops diacritics in accented Latin text, so those languages need Tesseract. Set `parserOptions.ocr.cachePath` to store the Tesseract models elsewhere, or `KORDOC_OFFLINE=1` to block the built-in model download. An explicit `parserOptions.kordoc.ocr` overrides the language-based choice.

Photos and videos are also reachable through the `clawgallery` datasource. With the multimodal embedder (`native-multimodal:google/embeddinggemma-2`) and `ffmpeg` on `PATH` (or `INL_FFMPEG`), standalone audio and video files are indexed as overlapping time windows (30 s windows every 25 s) into the shared dense vector space so text queries find them with their time range (`startSec`/`endSec`). Without that embedder they are not indexed. A text reranker cannot judge a window (it has no prose), so windows, and image hits without a visual mirror, are never cut by `rerank.topN`: they follow the reranked text candidates in the candidate list.

### Embedded images in PPTX and DOCX

`visualParse.embeddedImages` (default `false`) lets the visual stage (`autorag refresh --method visual`) read the pictures inside Office files. It is opt-in because every extracted image goes through the visual gate and, when routed, a VLM or OCR call.

```json
{ "visualParse": { "embeddedImages": true } }
```

- `.pptx`: the images each slide links to, in presentation order. Slide master and layout images are not read.
- `.docx`: the images of the document body, as page 1. Header and footer images are not read.

Only PNG, JPEG, and WebP images are extracted; other formats (`.wmf`, `.emf`, …) and empty files are skipped. An image that repeats in a file (same SHA-256) is extracted once, at its first occurrence. The images of one slide are parts of that page: the visual mirror gathers what is read from them under one `## Page N` block. One image is capped at 10 MB, and one file at 50 MB of images and at `visualParse.maxPagesPerFile` images. Skipped images and reached caps are reported as `visual-render-warning` diagnostics.

## Bounding and cancelling a parse

`kordoc` (PDF, HWP/HWPX, DOCX, images), the spreadsheet, CSV, and SQLite readers, `.pptx`, `.eml`, and HTML parse in a worker thread during a refresh, so one corrupt or hostile file cannot hang or crash the run. A `Promise.race` deadline cannot stop a synchronous parse; terminating the worker can.

| `parserOptions` key | Default | Effect |
| --- | --- | --- |
| `fileTimeoutMs` | `120000` | Per-file deadline. A parse still running is killed with its worker. |
| `maxHeapMb` | Node's default | V8 old-generation limit for the worker. An out-of-memory parse is caught, not a host crash. |

A timeout, a heap overrun, and a worker crash each become one `parser-failed` skip for that file; the diagnostic message says which. The rest of the corpus is still indexed. Plain-text files and parsers configured with a function (`parserOptions.kordoc.parse`, a custom OCR provider) parse in-process.

```json
{ "parserOptions": { "fileTimeoutMs": 60000, "maxHeapMb": 2048 } }
```

To stop a long first index entirely, send `SIGINT` or `SIGTERM` to `autorag refresh`; see [Refresh operations](refresh-operations.md#cancelling-a-refresh).

## Durable incremental parsing

Completion is recorded only after the final Markdown file exists and MinSync has measured and verified it. Parsed mirrors require MinSync's extended stage protocol (protocol 2). AutoRAG probes capabilities before opening a run and refuses an older build before mutating stage state.

- Unchanged, verified mirrors are not read or parsed again. Their document-level timestamps stay stable, so warm refreshes do not copy the whole corpus into the retrieval workspace again. The durable source revision uses nanosecond mtime and size; `chmod`, xattr, inode, and device changes alone do not reparse a file. As with other stat-based scans, a content edit that preserves both source mtime and size between runs is not detected.
- Parser name/version and output-affecting options invalidate completed work. Execution deadlines, worker heap limits, and OCR cache location only invalidate recorded failure skips, not healthy outputs. Language and OCR enablement changes still invalidate output. Stage keys are fixed-length SHA-256 IDs.
- A source changed during parsing is not committed. Its last good mirror stays available, remains reported as stale, and is retried on the next refresh.
- Missing or damaged mirrors are rebuilt. MinSync's fast verification hashes an output when its modification time changes; it does not detect deliberate edits that preserve both size and modification time.
- An interruption leaves committed items in MinSync's journal. The next matching refresh resumes them, including an interrupted forced refresh. There is no AutoRAG-specific periodic full-index checkpoint.
- AutoRAG no longer writes a separate `.autorag/parsed/index.json` or reads MinSync's private snapshot/journal formats. Downstream source mappings come from MinSync's verified `inspect` response, including committed work left by a hard host crash.
- Failed work is never a successful completion. Permission failures are paced with a skip record until the source, parser, or retry policy changes or `--retry-failed` is requested.

## Related pages

- [Overview](overview.md) — the whole pipeline and workspace layout.
- [Refresh operations](refresh-operations.md) — diagnostics, retries, and cancellation.
- [Embedding backends](embedding-backends.md) — the embedding model and daemon.
- [Datasources overview](../datasources/overview.md) — parsing inside datasource skills.
