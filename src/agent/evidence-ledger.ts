import { createHash } from "node:crypto";
import { closeSync, openSync, readSync, statSync } from "node:fs";
import { isAbsolute } from "node:path";
import { type Static, Type } from "typebox";
import { Value } from "typebox/value";
import { EVIDENCE_CONTENT_CHARS } from "../retrieval/evidence-id.ts";
import type { RetrievalResult } from "../retrieval/types.ts";
import type { AutoRAGEvidenceRef } from "./results.ts";

const MAX_CONTENT_CHARS = EVIDENCE_CONTENT_CHARS;

export interface LedgerEvidenceInput {
	readonly method: string;
	readonly source: string;
	readonly content: string;
	readonly retrievalResultId?: string;
	readonly chunkIndex?: number;
	readonly lineNumber?: number;
	readonly lineEnd?: number;
	readonly pageStart?: number;
	readonly pageEnd?: number;
	readonly startSec?: number;
	readonly endSec?: number;
	readonly mediaKind?: "audio" | "video";
	readonly section?: string;
	readonly parserType?: string;
	readonly documentType?: string;
	readonly documentArea?: string;
	readonly evidenceType?: string;
}

export const EVIDENCE_ENTRY_TYPE = "autorag.evidence";

const ledgerEntrySchema = Type.Object({
	id: Type.String({ pattern: "^e[1-9][0-9]*$" }),
	key: Type.String(),
	method: Type.String(),
	source: Type.String(),
	content: Type.String(),
	retrieverMix: Type.Array(Type.String()),
	retrievalResultId: Type.Optional(Type.String()),
	chunkIndex: Type.Optional(Type.Number()),
	lineNumber: Type.Optional(Type.Number()),
	lineEnd: Type.Optional(Type.Number()),
	pageStart: Type.Optional(Type.Number()),
	pageEnd: Type.Optional(Type.Number()),
	startSec: Type.Optional(Type.Number()),
	endSec: Type.Optional(Type.Number()),
	mediaKind: Type.Optional(Type.Union([Type.Literal("audio"), Type.Literal("video")])),
	section: Type.Optional(Type.String()),
	parserType: Type.Optional(Type.String()),
	documentType: Type.Optional(Type.String()),
	documentArea: Type.Optional(Type.String()),
	evidenceType: Type.Optional(Type.String()),
});

export type LedgerEntry = Static<typeof ledgerEntrySchema>;

const persistedEvidenceSchema = Type.Object({ entries: Type.Array(Type.Unknown()) });

export function parseLedgerEntries(data: unknown): LedgerEntry[] {
	if (!Value.Check(persistedEvidenceSchema, data)) return [];
	return data.entries.filter((entry): entry is LedgerEntry => Value.Check(ledgerEntrySchema, entry));
}

export function highestOrdinal(entries: readonly LedgerEntry[]): number {
	let highest = 0;
	for (const entry of entries) highest = Math.max(highest, Number(entry.id.slice(1)));
	return highest;
}

export interface LookupEvidenceOptions {
	readonly allowLocalFiles: boolean;
}

function metadataString(metadata: Record<string, unknown>, key: string): string | undefined {
	const value = metadata[key];
	return typeof value === "string" && value.trim().length > 0 ? value : undefined;
}

function metadataNumber(metadata: Record<string, unknown>, key: string): number | undefined {
	const value = metadata[key];
	return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

export function isRegularFile(path: string): boolean {
	try {
		return statSync(path).isFile();
	} catch {
		return false;
	}
}

function readFileExcerpt(path: string): string {
	let descriptor: number | undefined;
	try {
		descriptor = openSync(path, "r");
		const buffer = Buffer.alloc(MAX_CONTENT_CHARS * 4);
		const bytes = readSync(descriptor, buffer, 0, buffer.length, 0);
		const head = buffer.subarray(0, bytes);
		return head.includes(0) ? path : head.toString("utf8").slice(0, MAX_CONTENT_CHARS);
	} catch {
		return path;
	} finally {
		if (descriptor !== undefined) closeSync(descriptor);
	}
}

function toEvidenceRef(entry: LedgerEntry): AutoRAGEvidenceRef {
	return {
		method: entry.method,
		source: entry.source,
		content: entry.content,
		retrieverMix: [...entry.retrieverMix],
		...(entry.retrievalResultId !== undefined ? { retrievalResultId: entry.retrievalResultId } : {}),
		...(entry.chunkIndex !== undefined ? { chunkIndex: entry.chunkIndex } : {}),
		...(entry.lineNumber !== undefined ? { lineNumber: entry.lineNumber } : {}),
		...(entry.lineEnd !== undefined ? { lineEnd: entry.lineEnd } : {}),
		...(entry.pageStart !== undefined ? { pageStart: entry.pageStart } : {}),
		...(entry.pageEnd !== undefined ? { pageEnd: entry.pageEnd } : {}),
		...(entry.startSec !== undefined ? { startSec: entry.startSec } : {}),
		...(entry.endSec !== undefined ? { endSec: entry.endSec } : {}),
		...(entry.mediaKind !== undefined ? { mediaKind: entry.mediaKind } : {}),
		...(entry.section !== undefined ? { section: entry.section } : {}),
		...(entry.parserType !== undefined ? { parserType: entry.parserType } : {}),
		...(entry.documentType !== undefined ? { documentType: entry.documentType } : {}),
		...(entry.documentArea !== undefined ? { documentArea: entry.documentArea } : {}),
		...(entry.evidenceType !== undefined ? { evidenceType: entry.evidenceType } : {}),
	};
}

export type EvidenceResultsObserver = (tool: string, query: string, results: readonly RetrievalResult[]) => void;

function ledgerEvidenceKey(
	input: Pick<LedgerEvidenceInput, "source" | "content" | "pageStart" | "pageEnd">,
	savedKey?: string,
): string {
	const key =
		savedKey ??
		`${input.source}\0${createHash("sha256").update(input.content.replace(/\s+/gu, " ").trim()).digest("hex")}`;
	const page = input.pageStart;
	const end = input.pageEnd;
	const location =
		page !== undefined &&
		end !== undefined &&
		Number.isInteger(page) &&
		Number.isInteger(end) &&
		page > 0 &&
		end >= page
			? `\0page:${page}-${end}`
			: "";
	return key.endsWith(location) ? key : `${key}${location}`;
}

export class EvidenceLedger {
	private entries: LedgerEntry[] = [];
	private readonly byKey = new Map<string, LedgerEntry>();
	private readonly byId = new Map<string, LedgerEntry>();
	private readonly unsaved = new Set<LedgerEntry>();
	private lastOrdinal = 0;
	private resultsObserver: EvidenceResultsObserver | undefined;

	observeResults(observer: EvidenceResultsObserver | undefined): void {
		this.resultsObserver = observer;
	}

	registerResults(tool: string, query: string, results: readonly RetrievalResult[]): string[] {
		const ids = results.map((result) => this.registerResult(tool, result));
		this.resultsObserver?.(tool, query, results);
		return ids;
	}

	private readonly shown = new Set<string>();

	hasShown(id: string): boolean {
		return this.shown.has(id);
	}

	markShown(id: string): boolean {
		const had = this.shown.has(id);
		this.shown.add(id);
		return had;
	}

	beginRun(): void {
		this.shown.clear();
	}

	register(input: LedgerEvidenceInput): string {
		const content = input.content.slice(0, MAX_CONTENT_CHARS);
		const key = ledgerEvidenceKey(input);
		const existing = this.byKey.get(key);
		if (existing !== undefined) {
			if (!existing.retrieverMix.includes(input.method)) {
				existing.retrieverMix.push(input.method);
				this.unsaved.add(existing);
			}
			return existing.id;
		}
		const entry: LedgerEntry = {
			...input,
			content,
			id: `e${++this.lastOrdinal}`,
			key,
			retrieverMix: [input.method],
		};
		this.entries.push(entry);
		this.byKey.set(key, entry);
		this.byId.set(entry.id, entry);
		this.unsaved.add(entry);
		return entry.id;
	}

	registerResult(tool: string, result: RetrievalResult): string {
		const metadata = result.metadata;
		const chunkIndex = metadataNumber(metadata, "chunkIndex");
		const lineNumber = metadataNumber(metadata, "lineNumber");
		const lineEnd = metadataNumber(metadata, "lineEnd");
		const pageStart = metadataNumber(metadata, "pageStart");
		const pageEnd = metadataNumber(metadata, "pageEnd");
		const startSec = metadataNumber(metadata, "startSec");
		const endSec = metadataNumber(metadata, "endSec");
		const rawMediaKind = metadataString(metadata, "mediaKind");
		const mediaKind = rawMediaKind === "audio" || rawMediaKind === "video" ? rawMediaKind : undefined;
		const section = metadataString(metadata, "section");
		const parserType = metadataString(metadata, "parserType");
		const documentType = metadataString(metadata, "documentType");
		const documentArea = metadataString(metadata, "documentArea");
		const evidenceType = metadataString(metadata, "evidenceType");
		return this.register({
			method: metadataString(metadata, "method") ?? tool,
			source: result.source,
			content: result.content,
			retrievalResultId: result.id,
			...(chunkIndex !== undefined ? { chunkIndex } : {}),
			...(lineNumber !== undefined ? { lineNumber } : {}),
			...(lineEnd !== undefined ? { lineEnd } : {}),
			...(pageStart !== undefined && pageEnd !== undefined ? { pageStart, pageEnd } : {}),
			...(startSec !== undefined && endSec !== undefined ? { startSec, endSec } : {}),
			...(mediaKind !== undefined ? { mediaKind } : {}),
			...(section !== undefined ? { section } : {}),
			...(parserType !== undefined ? { parserType } : {}),
			...(documentType !== undefined ? { documentType } : {}),
			...(documentArea !== undefined ? { documentArea } : {}),
			...(evidenceType !== undefined ? { evidenceType } : {}),
		});
	}

	lookup(raw: string, options: LookupEvidenceOptions): AutoRAGEvidenceRef[] {
		const trimmed = raw.trim();
		const ref = trimmed.startsWith("[") && trimmed.endsWith("]") ? trimmed.slice(1, -1).trim() : trimmed;
		const byId = this.byId.get(ref);
		if (byId !== undefined) return [toEvidenceRef(byId)];
		const bySource = this.entries.filter((entry) => entry.source === ref);
		if (bySource.length > 0) return bySource.map(toEvidenceRef);
		if (options.allowLocalFiles && isAbsolute(ref) && isRegularFile(ref)) {
			return [{ method: "bash", source: ref, content: readFileExcerpt(ref) }];
		}
		return [];
	}

	clear(): void {
		this.entries = [];
		this.byKey.clear();
		this.byId.clear();
		this.unsaved.clear();
		this.shown.clear();
	}

	takeUnsaved(): LedgerEntry[] {
		const entries = [...this.unsaved];
		this.unsaved.clear();
		return entries;
	}

	restore(entries: readonly LedgerEntry[], ordinalFloor = 0): void {
		this.clear();
		const latest = new Map<string, LedgerEntry>();
		for (const entry of entries) latest.set(entry.id, { ...entry, retrieverMix: [...entry.retrieverMix] });
		for (const entry of latest.values()) {
			this.entries.push(entry);
			this.byKey.set(ledgerEvidenceKey(entry, entry.key), entry);
			this.byId.set(entry.id, entry);
		}
		this.lastOrdinal = Math.max(this.lastOrdinal, ordinalFloor, highestOrdinal(this.entries));
	}
}
