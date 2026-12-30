import {
	closeSync,
	constants,
	copyFileSync,
	mkdtempSync,
	openSync,
	readFileSync,
	readSync,
	realpathSync,
	rmSync,
	statSync,
} from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join, sep } from "node:path";

const MAX_OUTPUT_BYTES = 15 * 1024 * 1024;
const SNAPSHOT_ATTEMPTS = 8;
const SNAPSHOT_RETRY_MS = 250;
const WAL_HEADER_BYTES = 32;
const EXCERPT_CHARS = 1000;
const PASSAGE_CHARS = 1990;
const PASSAGE_TITLE_CHARS = 200;
const PASSAGE_AUTHORS = 3;
const PDF_CONTENT_TYPE = "application/pdf";
const TEXT_FILE = ".zotero-ft-cache";
const SYNCED_TEXT_FILE = ".zotero-ft-unprocessed";
const ANNOTATION_LABELS = {
	1: "highlight",
	2: "note",
	3: "image",
	4: "ink",
	5: "underline",
	6: "text",
};
const TITLE_FIELDS = ["title", "caseName", "nameOfAct", "subject"];
const DATE_FIELDS = ["date", "dateDecided", "dateEnacted", "issueDate"];
const VENUE_FIELDS = [
	"publicationTitle",
	"bookTitle",
	"proceedingsTitle",
	"encyclopediaTitle",
	"dictionaryTitle",
	"websiteTitle",
	"blogTitle",
	"forumTitle",
	"conferenceName",
];
const PUBLISHER_FIELDS = ["publisher", "university", "institution", "repository"];

class ZoteroError extends Error {
	constructor(reason, message) {
		super(message);
		this.reason = reason;
	}
}

function readRequest() {
	const raw = readFileSync(0, "utf8").trim();
	if (raw.length === 0) return { op: "healthcheck", config: {} };
	return JSON.parse(raw);
}

function writeResponse(payload) {
	process.stdout.write(`${JSON.stringify(payload)}\n`);
}

function errorText(error) {
	return error instanceof Error ? error.message : String(error);
}

function resolveDataDir(config) {
	const raw = typeof config.zoteroDir === "string" ? config.zoteroDir.trim() : "";
	if (raw.length === 0) return join(homedir(), "Zotero");
	if (raw === "~") return homedir();
	return /^~[\\/]/u.test(raw) ? join(homedir(), raw.slice(2)) : raw;
}

function fileState(path) {
	const stats = statSync(path, { bigint: true, throwIfNoEntry: false });
	return stats === undefined ? null : `${stats.ino}:${stats.size}:${stats.mtimeNs}`;
}

function walGeneration(path) {
	let descriptor;
	try {
		descriptor = openSync(path, "r");
	} catch (error) {
		if (error?.code === "ENOENT") return null;
		throw error;
	}
	try {
		const header = Buffer.alloc(WAL_HEADER_BYTES);
		const length = readSync(descriptor, header, 0, WAL_HEADER_BYTES, 0);
		return header.toString("hex", 0, length);
	} finally {
		closeSync(descriptor);
	}
}

function databaseState(database) {
	return {
		"": fileState(database),
		"-wal": walGeneration(`${database}-wal`),
		"-journal": fileState(`${database}-journal`),
	};
}

function copyDatabase(database, target) {
	const before = databaseState(database);
	for (const [suffix, state] of Object.entries(before)) {
		rmSync(`${target}${suffix}`, { force: true });
		if (state === null) continue;
		copyFileSync(`${database}${suffix}`, `${target}${suffix}`, constants.COPYFILE_FICLONE);
	}
	const after = databaseState(database);
	return Object.keys(before).every((suffix) => before[suffix] === after[suffix]);
}

async function snapshotDatabase(database, target) {
	let lastError;
	for (let attempt = 0; attempt < SNAPSHOT_ATTEMPTS; attempt += 1) {
		if (attempt > 0) await new Promise((resolve) => setTimeout(resolve, SNAPSHOT_RETRY_MS));
		try {
			if (statSync(database, { throwIfNoEntry: false })?.isFile() !== true) {
				throw new ZoteroError(
					"not-configured",
					`No Zotero database at ${database}. Set config.zoteroDir to your Zotero data directory.`,
				);
			}
			if (copyDatabase(database, target)) return;
			lastError = undefined;
		} catch (error) {
			if (error instanceof ZoteroError) throw error;
			if (error?.code === "EACCES" || error?.code === "EPERM") throw new ZoteroError("permission", errorText(error));
			if (error?.code !== "ENOENT" && error?.code !== "EBUSY") throw error;
			lastError = error;
		}
	}
	const detail = lastError === undefined ? "" : `: ${errorText(lastError)}`;
	throw new ZoteroError(
		"unavailable",
		`${database} kept changing during ${SNAPSHOT_ATTEMPTS} copy attempts${detail}`,
	);
}

async function withDatabase(config, read) {
	const database = join(resolveDataDir(config), "zotero.sqlite");
	const scratch = mkdtempSync(join(process.env.AUTORAG_EXT_SCRATCH || tmpdir(), "zotero-local-"));
	try {
		const copy = join(scratch, "zotero.sqlite");
		await snapshotDatabase(database, copy);
		const { DatabaseSync } = await import("node:sqlite");
		let db;
		try {
			db = new DatabaseSync(copy);
			return read(db, database);
		} catch (error) {
			throw new ZoteroError("invalid-data", `Cannot read ${database}: ${errorText(error)}`);
		} finally {
			db?.close();
		}
	} finally {
		rmSync(scratch, { recursive: true, force: true });
	}
}

function hasTable(db, name) {
	return db.prepare("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?").get(name) !== undefined;
}

function groupBy(rows, key) {
	const groups = new Map();
	for (const row of rows) {
		const existing = groups.get(row[key]);
		if (existing === undefined) groups.set(row[key], [row]);
		else existing.push(row);
	}
	return groups;
}

function decodeCodePoint(code) {
	return Number.isInteger(code) && code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : " ";
}

function htmlToText(html) {
	return String(html ?? "")
		.replace(/<(script|style)\b[\s\S]*?<\/\1>/giu, " ")
		.replace(/<br\s*\/?>/giu, "\n")
		.replace(/<li\b[^>]*>/giu, "- ")
		.replace(/<\/(?:p|div|li|tr|h[1-6]|blockquote|pre)>/giu, "\n")
		.replace(/<\/t[dh]>/giu, " ")
		.replace(/<\/?[a-z][^>]*>/giu, "")
		.replace(/&nbsp;/giu, " ")
		.replace(/&#x([0-9a-f]+);/giu, (_, hex) => decodeCodePoint(Number.parseInt(hex, 16)))
		.replace(/&#(\d+);/gu, (_, digits) => decodeCodePoint(Number(digits)))
		.replace(/&lt;/giu, "<")
		.replace(/&gt;/giu, ">")
		.replace(/&quot;/giu, '"')
		.replace(/&apos;/giu, "'")
		.replace(/&amp;/giu, "&")
		.replace(/[ \t]{2,}/gu, " ")
		.replace(/\s*\n\s*\n\s*/gu, "\n\n")
		.trim();
}

function parseEpoch(raw) {
	const ms = typeof raw === "string" ? Date.parse(`${raw.replace(" ", "T")}Z`) : Number.NaN;
	return Number.isFinite(ms) ? ms : undefined;
}

function parseDate(raw) {
	if (raw === undefined) return {};
	const multipart = /^(\d{4})-\d{2}-\d{2}(?: (.+))?$/u.exec(raw);
	const text = multipart?.[2] ?? raw;
	const year = multipart?.[1] ?? /\b\d{4}\b/u.exec(raw)?.[0];
	return { text, ...(year !== undefined && year !== "0000" ? { year } : {}) };
}

function creatorName(row) {
	const first = String(row.firstName ?? "").trim();
	const last = String(row.lastName ?? "").trim();
	if (first.length === 0 || last.length === 0) return first || last;
	const eastAsian = /^[\p{Script=Hangul}\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]+$/u;
	return eastAsian.test(first) && eastAsian.test(last) ? `${last}${first}` : `${first} ${last}`;
}

function firstField(fields, names) {
	return names.map((name) => fields.get(name)).find((value) => value !== undefined);
}

function readLibraries(db, includeGroups) {
	const libraries = new Map();
	for (const row of db.prepare("SELECT libraryID FROM libraries WHERE type = 'user'").all()) {
		libraries.set(row.libraryID, { name: "My Library", hierarchy: ["library"], uri: "library" });
	}
	if (!includeGroups) return libraries;
	for (const row of db.prepare("SELECT groupID, libraryID, name FROM groups").all()) {
		const id = String(row.groupID);
		libraries.set(row.libraryID, { name: String(row.name), hierarchy: ["groups", id], uri: `groups/${id}` });
	}
	return libraries;
}

function readCollections(db) {
	const rows = db
		.prepare("SELECT collectionID, collectionName, parentCollectionID FROM collections")
		.all();
	const byId = new Map(rows.map((row) => [row.collectionID, row]));
	const deleted = new Set(
		hasTable(db, "deletedCollections")
			? db.prepare("SELECT collectionID FROM deletedCollections").all().map((row) => row.collectionID)
			: [],
	);
	const paths = new Map();
	for (const row of rows) {
		const names = [];
		const visited = new Set();
		let current = row;
		while (current !== undefined && !visited.has(current.collectionID) && !deleted.has(current.collectionID)) {
			visited.add(current.collectionID);
			names.unshift(String(current.collectionName));
			current = byId.get(current.parentCollectionID);
		}
		if (current === undefined) paths.set(row.collectionID, names.join(" / "));
	}
	const byItem = new Map();
	for (const row of db.prepare("SELECT collectionID, itemID FROM collectionItems ORDER BY itemID, collectionID").all()) {
		const path = paths.get(row.collectionID);
		if (path !== undefined) byItem.set(row.itemID, [...(byItem.get(row.itemID) ?? []), path]);
	}
	return byItem;
}

function readLibrary(db, config) {
	const libraries = readLibraries(db, config.includeGroups === true);
	const deleted = new Set(db.prepare("SELECT itemID FROM deletedItems").all().map((row) => row.itemID));
	const parents = new Map();
	const rowsById = (sql) => new Map(db.prepare(sql).all().map((row) => [row.itemID, row]));
	const notes = rowsById("SELECT itemID, parentItemID, note, title FROM itemNotes");
	const attachments = rowsById("SELECT itemID, parentItemID, contentType, path FROM itemAttachments");
	const annotations = hasTable(db, "itemAnnotations")
		? rowsById(
				"SELECT itemID, parentItemID, type, text, comment, color, pageLabel, position FROM itemAnnotations ORDER BY parentItemID, sortIndex",
			)
		: new Map();
	for (const table of [notes, attachments, annotations]) {
		for (const row of table.values()) {
			if (row.parentItemID !== null) parents.set(row.itemID, row.parentItemID);
		}
	}
	const pageCounts = hasTable(db, "fulltextItems")
		? rowsById("SELECT itemID, indexedPages, totalPages FROM fulltextItems")
		: new Map();
	const isTrashed = (itemID) => {
		for (let current = itemID; current !== undefined; current = parents.get(current)) {
			if (deleted.has(current)) return true;
		}
		return false;
	};

	const items = new Map();
	const itemRows = db
		.prepare(
			"SELECT i.itemID, i.libraryID, i.key, i.dateModified, t.typeName FROM items i JOIN itemTypes t ON t.itemTypeID = i.itemTypeID",
		)
		.all();
	for (const row of itemRows) {
		if (libraries.has(row.libraryID) && !isTrashed(row.itemID)) items.set(row.itemID, row);
	}

	const fields = new Map();
	const fieldRows = db
		.prepare(
			"SELECT d.itemID, f.fieldName, v.value FROM itemData d JOIN fields f ON f.fieldID = d.fieldID JOIN itemDataValues v ON v.valueID = d.valueID",
		)
		.all();
	for (const row of fieldRows) {
		const value = String(row.value ?? "").trim();
		if (value.length === 0 || !items.has(row.itemID)) continue;
		if (!fields.has(row.itemID)) fields.set(row.itemID, new Map());
		fields.get(row.itemID).set(row.fieldName, value);
	}

	return {
		libraries,
		items,
		fields,
		notes,
		attachments,
		annotations,
		pageCounts,
		attachmentsByParent: groupBy(attachments.values(), "parentItemID"),
		creators: groupBy(
			db
				.prepare(
					"SELECT ic.itemID, c.firstName, c.lastName, ct.creatorType FROM itemCreators ic JOIN creators c ON c.creatorID = ic.creatorID JOIN creatorTypes ct ON ct.creatorTypeID = ic.creatorTypeID ORDER BY ic.itemID, ic.orderIndex",
				)
				.all(),
			"itemID",
		),
		tags: groupBy(
			db
				.prepare("SELECT it.itemID, t.name FROM itemTags it JOIN tags t ON t.tagID = it.tagID ORDER BY it.itemID, t.name")
				.all(),
			"itemID",
		),
		collections: readCollections(db),
	};
}

function describeItem(library, itemID) {
	const row = library.items.get(itemID);
	const fields = library.fields.get(itemID) ?? new Map();
	const path = String(library.attachments.get(itemID)?.path ?? "");
	const fileName = path.replace(/^(?:storage|attachments):/u, "").split(/[\\/]/u).pop();
	const note = library.notes.get(itemID);
	const date = parseDate(firstField(fields, DATE_FIELDS));
	const creators = (library.creators.get(itemID) ?? [])
		.map((creator) => ({ name: creatorName(creator), role: creator.creatorType }))
		.filter((creator) => creator.name.length > 0);
	return {
		row,
		fields,
		fileName,
		date,
		creators,
		title: firstField(fields, TITLE_FIELDS) || String(note?.title ?? "").trim() || fileName || `Untitled ${row.typeName}`,
		tags: (library.tags.get(itemID) ?? []).map((tag) => String(tag.name)),
		collections: library.collections.get(itemID) ?? [],
	};
}

function baseMetadata(library, item, kind) {
	const doi = item.fields.get("DOI");
	return {
		kind,
		itemType: item.row.typeName,
		library: library.libraries.get(item.row.libraryID).name,
		itemTitle: item.title,
		creators: item.creators.map((creator) => creator.name),
		collections: item.collections,
		tags: item.tags,
		...(item.date.year !== undefined ? { year: item.date.year } : {}),
		...(doi !== undefined ? { doi } : {}),
	};
}

function labelled(label, value) {
	const text = Array.isArray(value) ? value.join(", ") : value;
	return text === undefined || text.length === 0 ? [] : [`${label}: ${text}`];
}

function creatorLines(creators) {
	return [...groupBy(creators, "role")].flatMap(([role, group]) =>
		labelled(
			role === "author" ? "Authors" : role.replace(/^./u, (letter) => letter.toUpperCase()),
			group.map((creator) => creator.name),
		),
	);
}

function toDocument(library, row, path, body) {
	const { hierarchy } = library.libraries.get(row.libraryID);
	const segments = [...hierarchy, "items", ...path];
	const publishedAt = parseEpoch(row.dateModified);
	return {
		docId: segments.join("-"),
		hierarchy: segments,
		...body,
		...(publishedAt !== undefined ? { publishedAt } : {}),
	};
}

function itemDocument(library, itemID) {
	const item = describeItem(library, itemID);
	const { fields, row } = item;
	const files = (library.attachmentsByParent.get(itemID) ?? [])
		.filter((attachment) => library.items.has(attachment.itemID))
		.map((attachment) => describeItem(library, attachment.itemID))
		.map((attachment) => attachment.fileName || attachment.title);
	const abstract = fields.get("abstractNote");
	const lines = [
		`# ${item.title}`,
		...creatorLines(item.creators),
		...labelled("Type", row.typeName),
		...labelled("Date", item.date.text),
		...labelled("Published in", firstField(fields, VENUE_FIELDS)),
		...labelled("Publisher", firstField(fields, PUBLISHER_FIELDS)),
		...labelled("DOI", fields.get("DOI")),
		...labelled("ISBN", fields.get("ISBN")),
		...labelled("URL", fields.get("url")),
		...labelled("Citation key", fields.get("citationKey")),
		...labelled("Collections", item.collections),
		...labelled("Tags", item.tags),
		...labelled("Files", files),
		...labelled("Extra", fields.get("extra")),
		...(abstract === undefined ? [] : ["", abstract]),
	];
	return toDocument(library, row, [row.key], {
		title: item.title,
		content: lines.join("\n"),
		metadata: {
			...baseMetadata(library, item, "item"),
			url: `zotero://select/${library.libraries.get(row.libraryID).uri}/items/${row.key}`,
		},
	});
}

function inheritFrom(library, parentID, own) {
	if (parentID === undefined) return own;
	const parent = describeItem(library, parentID);
	return { ...parent, tags: [...new Set([...own.tags, ...parent.tags])] };
}

function noteDocument(library, itemID) {
	const text = htmlToText(library.notes.get(itemID).note);
	if (text.length === 0) return null;
	const own = describeItem(library, itemID);
	const parentID = library.notes.get(itemID).parentItemID ?? undefined;
	const source = inheritFrom(library, parentID, own);
	const title = parentID === undefined ? own.title : `${source.title} — ${own.title}`;
	const lines = [
		`# ${title}`,
		...labelled("Collections", source.collections),
		...labelled("Tags", source.tags),
		"",
		text,
	];
	const path = parentID === undefined ? [own.row.key] : [source.row.key, "notes", own.row.key];
	return toDocument(library, own.row, path, {
		title,
		content: lines.join("\n"),
		metadata: {
			...baseMetadata(library, source, "note"),
			url: `zotero://select/${library.libraries.get(own.row.libraryID).uri}/items/${own.row.key}`,
		},
	});
}

function pageIndexOf(position) {
	try {
		const index = JSON.parse(String(position)).pageIndex;
		return Number.isInteger(index) ? index : undefined;
	} catch {
		return undefined;
	}
}

function annotationDocument(library, itemID) {
	const annotation = library.annotations.get(itemID);
	const quote = String(annotation.text ?? "").trim();
	const comment = htmlToText(annotation.comment);
	const attachment = library.items.get(annotation.parentItemID);
	if ((quote.length === 0 && comment.length === 0) || attachment === undefined) return null;
	const own = describeItem(library, itemID);
	const paperID = library.attachments.get(annotation.parentItemID)?.parentItemID ?? annotation.parentItemID;
	const source = inheritFrom(library, paperID, own);
	const type = ANNOTATION_LABELS[annotation.type] ?? "annotation";
	const pageIndex = pageIndexOf(annotation.position);
	const pageNumber = pageIndex === undefined ? undefined : String(pageIndex + 1);
	const page = String(annotation.pageLabel ?? "").trim() || pageNumber;
	const title = `${source.title} — ${type}${page === undefined ? "" : ` (p. ${page})`}`;
	const lines = [
		`# ${title}`,
		...labelled("Tags", source.tags),
		...(quote.length === 0 ? [] : ["", ...quote.split(/\r?\n/u).map((line) => `> ${line}`)]),
		...(comment.length === 0 ? [] : ["", `Comment: ${comment}`]),
	];
	const query = `${pageNumber === undefined ? "" : `page=${pageNumber}&`}annotation=${own.row.key}`;
	return toDocument(library, own.row, [source.row.key, "annotations", own.row.key], {
		title,
		content: lines.join("\n"),
		metadata: {
			...baseMetadata(library, source, "annotation"),
			annotationType: type,
			...(page !== undefined ? { page } : {}),
			...(annotation.color ? { color: String(annotation.color) } : {}),
			url: `zotero://open-pdf/${library.libraries.get(own.row.libraryID).uri}/items/${attachment.key}?${query}`,
		},
	});
}

function buildDocuments(library, config) {
	const documents = [];
	for (const itemID of library.items.keys()) {
		if (library.annotations.has(itemID)) {
			if (config.includeAnnotations !== false) documents.push(annotationDocument(library, itemID));
		} else if (library.notes.has(itemID)) {
			if (config.includeNotes !== false) documents.push(noteDocument(library, itemID));
		} else if ((library.attachments.get(itemID)?.parentItemID ?? null) === null) {
			documents.push(itemDocument(library, itemID));
		}
	}
	return documents
		.filter((document) => document !== null)
		.sort((a, b) => (b.publishedAt ?? 0) - (a.publishedAt ?? 0) || a.docId.localeCompare(b.docId));
}

function readStorageFile(dataDir, key, name) {
	if (!/^[A-Z0-9]{8}$/u.test(key)) throw new Error(`Unexpected Zotero attachment key: ${key}`);
	const path = join(dataDir, "storage", key, name);
	let resolved;
	try {
		resolved = realpathSync(path);
	} catch (error) {
		if (error?.code === "ENOENT") return undefined;
		throw error;
	}
	if (!resolved.startsWith(realpathSync(dataDir) + sep)) throw new Error(`${path} leads outside ${dataDir}`);
	return readFileSync(resolved, "utf8");
}

function readPdfText(dataDir, key) {
	const text = readStorageFile(dataDir, key, TEXT_FILE);
	if (text !== undefined) return text;
	const synced = readStorageFile(dataDir, key, SYNCED_TEXT_FILE);
	return synced === undefined ? "" : String(JSON.parse(synced).text ?? "");
}

function splitPassages(text, limit) {
	const passages = [];
	let rest = text;
	while (rest.length > limit) {
		const head = rest.slice(0, limit);
		const breaks = ["\n", ". ", " "].map((mark) => head.lastIndexOf(mark) + mark.length);
		const cut = breaks.find((position) => position > limit / 2) ?? limit;
		passages.push(rest.slice(0, cut).trim());
		rest = rest.slice(cut);
	}
	passages.push(rest.trim());
	return passages.filter((passage) => passage.length > 0);
}

function shortCredit(source) {
	const names = source.creators.slice(0, PASSAGE_AUTHORS).map((creator) => creator.name);
	if (source.creators.length > PASSAGE_AUTHORS) names.push("et al.");
	return [names.join(", "), source.date.year].filter(Boolean).join(", ");
}

function pdfPageDocuments(library, itemID, text) {
	const attachment = describeItem(library, itemID);
	const source = inheritFrom(library, library.attachments.get(itemID).parentItemID ?? undefined, attachment);
	const metadata = baseMetadata(library, source, "fulltext");
	const uri = `${library.libraries.get(attachment.row.libraryID).uri}/items/${attachment.row.key}`;
	const credit = shortCredit(source);
	return text.split("\f").flatMap((rawPage, index) => {
		const page = String(index + 1);
		const body = rawPage
			.replace(/[^\S\n]+/gu, " ")
			.replace(/\s*\n\s*/gu, "\n")
			.trim();
		if (body.length === 0) return [];
		const heading = `# ${source.title.slice(0, PASSAGE_TITLE_CHARS)} — PDF page ${page}${credit.length === 0 ? "" : ` (${credit})`}`;
		const passages = splitPassages(body, Math.max(PASSAGE_CHARS - heading.length, PASSAGE_CHARS / 2));
		return toDocument(library, attachment.row, [source.row.key, "fulltext", attachment.row.key, page], {
			title: `${source.title} — PDF page ${page}`,
			content: passages.map((passage) => `${heading}\n${passage}`).join("\n\n"),
			metadata: { ...metadata, page, url: `zotero://open-pdf/${uri}?page=${page}` },
		});
	});
}

function listPdfs(library, config) {
	if (config.includeFullText === false) return [];
	return [...library.attachments.values()]
		.filter((attachment) => attachment.contentType === PDF_CONTENT_TYPE && library.items.has(attachment.itemID))
		.map((attachment) => library.items.get(attachment.itemID))
		.sort((a, b) => String(b.dateModified).localeCompare(String(a.dateModified)) || a.key.localeCompare(b.key));
}

function createOutput() {
	const documents = [];
	let bytes = 0;
	return {
		documents,
		add(group) {
			const size = group.reduce((total, document) => total + Buffer.byteLength(JSON.stringify(document)) + 1, 0);
			if (bytes + size > MAX_OUTPUT_BYTES) return false;
			bytes += size;
			documents.push(...group);
			return true;
		},
	};
}

function addPdfText(library, config, output) {
	const dataDir = resolveDataDir(config);
	const counts = { indexed: 0, omitted: 0, empty: 0, partial: 0 };
	const errors = [];
	for (const { itemID, key } of listPdfs(library, config)) {
		let documents;
		try {
			documents = pdfPageDocuments(library, itemID, readPdfText(dataDir, key));
		} catch (error) {
			errors.push(errorText(error));
			continue;
		}
		if (documents.length === 0) counts.empty += 1;
		else if (!output.add(documents)) counts.omitted += 1;
		else {
			counts.indexed += 1;
			const pages = library.pageCounts.get(itemID);
			if (pages !== undefined && pages.indexedPages < pages.totalPages) counts.partial += 1;
		}
	}
	return { ...counts, errors };
}

function pdfWarnings({ indexed, omitted, empty, partial, errors }) {
	const total = indexed + omitted + empty + errors.length;
	return [
		...(omitted > 0
			? [
					`Left out the text of ${omitted} of ${total} PDFs: output limit is ${MAX_OUTPUT_BYTES} bytes. Their titles, notes, and annotations have priority over PDF text`,
				]
			: []),
		...(empty > 0
			? [
					`${empty} of ${total} PDFs have no text from Zotero: not indexed by Zotero yet, not downloaded, or scanned without a text layer`,
				]
			: []),
		...(partial > 0 ? [`${partial} of ${total} PDFs are cut short by the page limit in Zotero's search settings`] : []),
		...(errors.length > 0 ? [`Could not read the text of ${errors.length} of ${total} PDFs: ${errors[0]}`] : []),
	];
}

async function handleHealthcheck(config) {
	const message = await withDatabase(config, (db, database) => {
		const library = readLibrary(db, config);
		const counts = { item: 0, note: 0, annotation: 0 };
		for (const document of buildDocuments(library, config)) counts[document.metadata.kind] += 1;
		const pdfs = config.includeFullText === false ? "" : `, ${listPdfs(library, config).length} PDFs`;
		return `Read ${database}: ${counts.item} items, ${counts.note} notes, ${counts.annotation} annotations${pdfs}`;
	});
	writeResponse({ ok: true, message });
}

async function handleFetch(config) {
	const { documents, warnings } = await withDatabase(config, (db) => {
		const library = readLibrary(db, config);
		const output = createOutput();
		const entries = buildDocuments(library, config);
		const omitted = entries.filter((document) => !output.add([document])).length;
		const pdfs = addPdfText(library, config, output);
		return {
			documents: output.documents,
			warnings: [
				...(omitted > 0
					? [`Left out ${omitted} of ${entries.length} Zotero entries: output limit is ${MAX_OUTPUT_BYTES} bytes`]
					: []),
				...pdfWarnings(pdfs),
			],
		};
	});
	writeResponse({ ok: true, changed: true, documents, ...(warnings.length > 0 ? { warnings } : {}) });
}

async function handleSearchFilters(config) {
	const libraries = await withDatabase(config, (db) => [...readLibraries(db, config.includeGroups === true).values()]);
	writeResponse({
		ok: true,
		filters: [
			{
				name: "library",
				description: "Narrow search to one Zotero library",
				values: libraries.map(({ hierarchy, name }) => ({
					// Retrieval re-checks the scope against chunk sources, so filter on those.
					id: `/zotero-local/default/chunks/${hierarchy.join("-")}-*`,
					detail: name,
				})),
			},
		],
	});
}

async function handlePreview(config, params) {
	const source = typeof params?.source === "string" ? params.source : "";
	const chunkOwner = /\/chunks\/([^/]+?)(?:-p\d+)?$/u.exec(source)?.[1];
	const pdfKey = /[-/]fulltext[-/]([A-Z0-9]{8})[-/]\d+$/u.exec(chunkOwner ?? source)?.[1];
	const candidates = await withDatabase(config, (db) => {
		const library = readLibrary(db, config);
		if (pdfKey === undefined) return buildDocuments(library, config);
		return listPdfs(library, config)
			.filter(({ key }) => key === pdfKey)
			.flatMap(({ itemID, key }) => pdfPageDocuments(library, itemID, readPdfText(resolveDataDir(config), key)));
	});
	const document = candidates.find(({ docId, hierarchy }) =>
		chunkOwner === undefined ? source.endsWith(`/${hierarchy.join("/")}`) : docId === chunkOwner,
	);
	if (document === undefined) {
		writeResponse({ ok: true, preview: null });
		return;
	}
	const { creators, url } = document.metadata;
	writeResponse({
		ok: true,
		preview: {
			kind: "web",
			title: document.title,
			url,
			domain: "zotero",
			excerpt: document.content.slice(0, EXCERPT_CHARS),
			...(creators.length > 0 ? { author: creators.join(", ") } : {}),
			...(document.publishedAt !== undefined ? { timestamp: new Date(document.publishedAt).toISOString() } : {}),
		},
	});
}

try {
	const req = readRequest();
	const config = req.config && typeof req.config === "object" ? req.config : {};
	if (req.op === "healthcheck") await handleHealthcheck(config);
	else if (req.op === "fetch") await handleFetch(config);
	else if (req.op === "searchFilters") await handleSearchFilters(config);
	else if (req.op === "preview") await handlePreview(config, req.params);
	else writeResponse({ ok: false, reason: "invalid-data", message: `Unsupported op: ${String(req.op)}` });
} catch (error) {
	writeResponse({
		ok: false,
		reason: error instanceof ZoteroError ? error.reason : "api-error",
		message: errorText(error),
	});
}
