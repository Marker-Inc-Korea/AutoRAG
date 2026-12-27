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

## Presentations (PPTX)

The PPTX reader writes one page per slide, in the order the presentation lists the slides, and keeps the content of a slide in document order:

- **Headings and bullets.** A title placeholder becomes a `#` heading. Paragraphs of a body placeholder become list items indented by their level, unless the paragraph or the slide layout switches the bullet off. A paragraph with an explicit bullet or number is listed wherever it sits.
- **Tables.** A table becomes a Markdown table with its first row as the header. Merged cells keep every row at the same column count; the cells a merge covers stay empty.
- **Charts.** An embedded chart becomes its title, its axis titles, and a Markdown table of its cached series, at the chart's place on the slide. Numbers follow the chart's number formats (percentages, dates). Scatter and bubble charts list an `x` column, the series values, and the bubble `size`.
- **SmartArt.** A diagram becomes a nested list that follows its hierarchy.
- **Speaker notes** follow the content of their slide.

A deck is read up to 2,200 slide, notes, layout, chart, and diagram parts, 20 MB of XML, and 20,000 text chunks; a deck past a cap is skipped as `parser-failed`. A chart or SmartArt diagram that is missing, broken, or over budget is left out with a `parser-warning` diagnostic, and the rest of the deck is still indexed.

## Tables in PDF, HWP, HWPX, and DOCX

`kordoc` writes a table with merged cells as an HTML `<table>`. The mirror replaces each such table with one line per row, so a chunk that holds only a few rows still says which table, column, and condition each value belongs to:

```text
[라. 전형유형별 지원자격] 구분: 일반계 > 과학고 | 학생부종합 > 기회균형: △ | 학생부교과 > 추천인재: O (O=지원 가능; △=세부 지원자격에 따라 다름)
```

**Caption.** The short line right above the table becomes its caption; a `(단위: …)` line in between is skipped. A line that reads as a note, a source, a legend, contact details, or part of a sentence is not used. A first row that is one cell spanning the whole table is a title: it joins the caption, or is written once above the rows when it is longer than 80 characters or is itself a note.

**Column labels.** `kordoc` marks the first row of every table as `<th>`, whatever it holds, so the mirror decides from the layout and the cell text whether that row is a header:

- Label and value pairs (`계약명 | 청사 보안 용역` above `계약금액 | …`), contact details, and cells merged down into the data rows are data. The table is then written without column labels.
- A header can have up to three levels, joined with `>`. Under a title, the next row is the header when its cells read as column names or stand above columns of numbers.
- A grid of marks (`O`, `X`, `○`, `△`, `★`, `-`) can take up to two more text rows above it into the header.
- When a label would not appear in any row, because its column is empty or merged into another, the header rows are written once above the data.

These are heuristics. A table that gives no clear sign can be written without labels, and an unusual form can still be read as a table with a header.

**Merged and long cells.** A vertically merged cell of up to 40 characters is repeated in every row it covers. A longer one is written in full once, and only a merged first column is repeated, shortened to 40 characters. Adjacent values under one header join with `>`. A row that is too long for one chunk continues on more lines, and each line after the first cell ends starts with that cell, shortened the same way.

**Legends and footnotes.** A bracket legend (`[ ○ : 지원 가능 ]`) or a quoted legend (`‘★’는 …`) near the table, and numbered or starred footnotes right below it (`11) …`, `* …`), are appended to the rows that use that mark, at most three per row. The legend and footnote lines themselves stay in the mirror.

A table nested inside another table is kept as HTML. Text after the closing tag of a rewritten table stays on a separate line below its rows. Page citations are aligned on the original text and then moved to the rewritten lines.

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

`kordoc` (PDF, HWP/HWPX, DOCX, images), the spreadsheet and CSV readers, `.pptx`, `.eml`, and HTML parse in a worker thread during a refresh, so one corrupt or hostile file cannot hang or crash the run. A `Promise.race` deadline cannot stop a synchronous parse; terminating the worker can.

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
