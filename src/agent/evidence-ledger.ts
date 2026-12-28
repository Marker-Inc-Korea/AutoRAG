import { createHash } from "node:crypto";
import { closeSync, openSync, readSync, realpathSync, statSync } from "node:fs";
import { basename, dirname, isAbsolute, join, posix, resolve, win32 } from "node:path";
import { type Static, Type } from "typebox";
import { Value } from "typebox/value";
import { createPathExclusionMatcher, isGlobExclusion } from "../filesystem/path-exclusions.ts";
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
	readonly isAllowedLocalFile?: (path: string) => boolean;
}

export function canCiteLocalFile(path: string, options: LookupEvidenceOptions): boolean {
	if (!options.allowLocalFiles || !isAbsolute(path) || !isRegularFile(path)) return false;
	return options.isAllowedLocalFile === undefined || options.isAllowedLocalFile(path);
}

function canonicalizeExclusionPath(entry: string): string[] {
	if (isGlobExclusion(entry)) return [entry];
	const resolved = resolve(entry);
	const variants = [resolved];
	try {
		const real = realpathSync(resolved);
		if (real !== resolved) variants.push(real);
		return variants;
	} catch {}
	try {
		const parentReal = realpathSync(dirname(resolved));
		const joined = join(parentReal, basename(resolved));
		if (joined !== resolved) variants.push(joined);
	} catch {}
	return variants;
}

export function createLocalFileCitationGuard(
	searchPaths: readonly string[],
	excludePaths: readonly string[],
	platform: NodeJS.Platform = process.platform,
): (path: string) => boolean {
	if (searchPaths.length === 0) return () => false;
	const paths = platform === "win32" ? win32 : posix;
	const normalize = (target: string): string => {
		const absolute = paths.resolve(target).normalize("NFC");
		return platform === "win32" ? absolute.toLowerCase() : absolute;
	};
	const expandedExclusions = excludePaths.flatMap(canonicalizeExclusionPath);
	const isExcluded = createPathExclusionMatcher(expandedExclusions, platform);
	const roots = searchPaths.map((root) => {
		const resolved = resolve(root);
		let canonical = resolved;
		try {
			canonical = realpathSync(resolved);
		} catch {}
		const normalized = normalize(canonical);
		return {
			normalized,
			prefix: normalized.endsWith(paths.sep) ? normalized : `${normalized}${paths.sep}`,
		};
	});
	return (candidate: string): boolean => {
		if (!isAbsolute(candidate)) return false;
		const resolvedCandidate = resolve(candidate);
		let canonicalCandidate: string;
		try {
			canonicalCandidate = realpathSync(resolvedCandidate);
		} catch {
			return false;
		}
		if (!isRegularFile(canonicalCandidate)) return false;
		if (isExcluded(resolvedCandidate) || isExcluded(canonicalCandidate)) return false;
		const normalizedCandidate = normalize(canonicalCandidate);
		return roots.some(
			(root) => normalizedCandidate === root.normalized || normalizedCandidate.startsWith(root.prefix),
		);
	};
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
		const digest = createHash("sha256").update(input.content.replace(/\s+/gu, " ").trim()).digest("hex");
		const key = `${input.source}\0${digest}`;
		const existing = this.byKey.get(key.normalize("NFC"));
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
		this.byKey.set(key.normalize("NFC"), entry);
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
		const sourceKey = ref.normalize("NFC");
		const bySource = this.entries.filter((entry) => entry.source.normalize("NFC") === sourceKey);
		if (bySource.length > 0) return bySource.map(toEvidenceRef);
		if (canCiteLocalFile(ref, options)) {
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
			this.byKey.set(entry.key.normalize("NFC"), entry);
			this.byId.set(entry.id, entry);
		}
		this.lastOrdinal = Math.max(this.lastOrdinal, ordinalFloor, highestOrdinal(this.entries));
	}
}
