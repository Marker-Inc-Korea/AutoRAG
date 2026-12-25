import { basename, dirname, extname } from "node:path";
import type { VersionFamilyLookup } from "../dupey/version-family-index.ts";
import type { RetrievalResult } from "../retrieval/types.ts";

export type EvidenceBoardStage = "discovering" | "reranking" | "verifying" | "analyzing" | "settled";

export type EvidenceCandidateActivity =
	| "matched"
	| "reading"
	| "comparing-versions"
	| "verifying-numbers"
	| "verified"
	| "superseded";

export type EvidenceVersionRelation = "latest" | "older" | "near-duplicate" | "exact-duplicate";

export type EvidenceBoardActionKind = "code" | "media" | "search";

export interface EvidenceBoardActiveAction {
	readonly kind: EvidenceBoardActionKind;
	readonly label: string;
}

export interface EvidenceBoardCandidate {
	readonly id: string;
	readonly source: string;
	readonly title: string;
	readonly locationLabel: string;
	readonly rank: number;
	readonly previousRank?: number;
	readonly activity: EvidenceCandidateActivity;
	readonly statusLabel?: string;
	readonly excerpt?: string;
	readonly locator?: string;
	readonly methods: readonly string[];
	readonly versionRelation?: EvidenceVersionRelation;
	readonly citationNumber?: number;
	readonly discoveredLate?: boolean;
}

export interface EvidenceBoardSnapshot {
	readonly stage: EvidenceBoardStage;
	readonly candidates: readonly EvidenceBoardCandidate[];
	readonly totalScanned: number;
	readonly elapsedMs: number;
	readonly activeCandidateId?: string;
	readonly activeAction?: EvidenceBoardActiveAction;
}

export interface ReadingFocusUpdate {
	readonly candidateId: string;
	readonly activity: EvidenceCandidateActivity;
	readonly statusLabel: string;
	readonly excerpt?: string;
	readonly locator?: string;
}

export interface LightFindBoardHit {
	readonly path: string;
	readonly name?: string;
	readonly score?: number;
}

export interface EvidenceBoardTrackerOptions {
	readonly maxCandidates?: number;
	readonly throttleMs?: number;
	readonly now?: () => number;
	readonly versionLookup?: (sourcePath: string) => VersionFamilyLookup | undefined;
	readonly onBoard: (board: EvidenceBoardSnapshot) => void;
	readonly onFocus: (focus: ReadingFocusUpdate) => void;
}

interface InternalCandidate {
	readonly id: string;
	source: string;
	title: string;
	locationLabel: string;
	score: number;
	order: number;
	rank: number;
	previousRank?: number;
	activity: EvidenceCandidateActivity;
	statusLabel?: string;
	excerpt?: string;
	locator?: string;
	readonly methods: Set<string>;
	versionRelation?: EvidenceVersionRelation;
	citationNumber?: number;
	discoveredLate?: boolean;
	promotedRank?: number;
}

const DEFAULT_MAX_CANDIDATES = 200;
const DEFAULT_THROTTLE_MS = 120;
const MAX_EXCERPT_CHARS = 180;
const NUMERIC_EXTENSIONS = new Set([".xlsx", ".xls", ".ods", ".csv", ".tsv"]);
const MEDIA_EXTENSIONS = new Set([
	".png",
	".jpg",
	".jpeg",
	".webp",
	".gif",
	".heic",
	".mp3",
	".wav",
	".m4a",
	".mp4",
	".mov",
]);
const NUMERIC_INTENT_PATTERN =
	/\b(?:sum|total|amount|count|revenue|budget|ratio|table|sheet|calculate|margin|percent)\b|합계|총액|금액|수치|표|비율|계산|정산/iu;
const VERSION_INTENT_PATTERN = /\b(?:version|latest|revision|amendment|diff|supersede)\b|최신|버전|개정|변경|대조/iu;

export function normalizeEvidenceCandidateId(source: string): string {
	return source.trim().normalize("NFC");
}

function isMarkdownTableRuleLine(line: string): boolean {
	const trimmed = line.trim();
	if (trimmed.length === 0 || !trimmed.includes("-") || !trimmed.includes("|")) return false;
	for (let i = 0; i < trimmed.length; i += 1) {
		const ch = trimmed[i];
		if (ch !== "|" && ch !== "-" && ch !== ":" && ch !== " " && ch !== "\t") return false;
	}
	return true;
}

export function cleanExcerptSnippet(raw: string, maxChars = MAX_EXCERPT_CHARS): string {
	const lines = raw.split(/\r?\n/u);
	let start = 0;
	if (lines.length > 0) {
		const first = lines[0]?.trim() ?? "";
		if (first.startsWith("files/") && first.endsWith(".md")) {
			start = 1;
			while (start < lines.length && lines[start]?.trim() === "") start += 1;
		}
	}
	const kept: string[] = [];
	for (let i = start; i < lines.length; i += 1) {
		const line = lines[i] ?? "";
		if (isMarkdownTableRuleLine(line)) continue;
		const cleaned = line.replace(/^#{1,6}[ \t]+/u, "").replaceAll("|", " ");
		if (cleaned.trim().length > 0) kept.push(cleaned);
	}
	const collapsed = kept.join(" ").replace(/\s+/gu, " ").trim();
	if (collapsed.length <= maxChars) return collapsed;
	return `${collapsed.slice(0, Math.max(0, maxChars - 1)).trimEnd()}…`;
}

function titleForSource(source: string, explicitTitle?: string): string {
	if (explicitTitle !== undefined && explicitTitle.trim().length > 0) return explicitTitle.trim();
	if (/^https?:\/\//iu.test(source)) {
		try {
			const parsed = new URL(source);
			const tail = parsed.pathname.split("/").filter(Boolean).at(-1);
			return tail ? decodeURIComponent(tail) : parsed.hostname;
		} catch {
			return source;
		}
	}
	const base = basename(source);
	return base.length > 0 ? base : source;
}

function locationLabelForSource(source: string): string {
	if (/^https?:\/\//iu.test(source)) {
		try {
			return new URL(source).hostname;
		} catch {
			return "web";
		}
	}
	if (source.startsWith("/") && !source.includes(".") && source.split("/").length >= 3) {
		const parts = source.split("/").filter(Boolean);
		if (parts.length >= 2) return `${parts[0]} · ${parts[1]}`;
	}
	const dir = dirname(source);
	if (dir === "." || dir === "/" || dir === "") return "";
	const segments = dir.split(/[\\/]/u).filter(Boolean);
	return segments.slice(-2).join("/");
}

function formatSec(sec: number): string {
	const total = Math.max(0, Math.floor(sec));
	const minutes = Math.floor(total / 60);
	const seconds = total % 60;
	return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
}

function extractLocator(metadata: Record<string, unknown> | undefined): string | undefined {
	if (metadata === undefined) return undefined;
	const pageStart = typeof metadata.pageStart === "number" ? metadata.pageStart : undefined;
	const pageEnd = typeof metadata.pageEnd === "number" ? metadata.pageEnd : undefined;
	if (pageStart !== undefined) {
		return pageEnd !== undefined && pageEnd > pageStart ? `p.${pageStart}-${pageEnd}` : `p.${pageStart}`;
	}
	const startSec = typeof metadata.startSec === "number" ? metadata.startSec : undefined;
	if (startSec !== undefined) return formatSec(startSec);
	const lineNumber = typeof metadata.lineNumber === "number" ? metadata.lineNumber : undefined;
	if (lineNumber !== undefined) return `L${lineNumber}`;
	const section =
		typeof metadata.section === "string" && metadata.section.trim().length > 0 ? metadata.section.trim() : undefined;
	if (section !== undefined) return section.slice(0, 32);
	return undefined;
}

function mapVersionRelation(lookup: VersionFamilyLookup | undefined): EvidenceVersionRelation | undefined {
	if (lookup === undefined || lookup.familySize <= 1) return undefined;
	if (lookup.isLatest) return "latest";
	if (lookup.relation === "exact") return "exact-duplicate";
	if (lookup.relation === "near") return "near-duplicate";
	return "older";
}

function extractStringArg(args: unknown, keys: readonly string[]): string | undefined {
	if (typeof args !== "object" || args === null) return undefined;
	const record = args as Record<string, unknown>;
	for (const key of keys) {
		const value = record[key];
		if (typeof value === "string" && value.trim().length > 0) return value.trim();
	}
	return undefined;
}

function statusLabelForActivity(activity: EvidenceCandidateActivity): string {
	switch (activity) {
		case "reading":
			return "Reading";
		case "comparing-versions":
			return "Checking latest version";
		case "verifying-numbers":
			return "Verifying figures";
		case "verified":
			return "Verified";
		case "superseded":
			return "Older version";
		case "matched":
			return "Matched";
	}
}

export class EvidenceBoardTracker {
	private readonly maxCandidates: number;
	private readonly throttleMs: number;
	private readonly now: () => number;
	private readonly versionLookup: ((sourcePath: string) => VersionFamilyLookup | undefined) | undefined;
	private readonly onBoard: (board: EvidenceBoardSnapshot) => void;
	private readonly onFocus: (focus: ReadingFocusUpdate) => void;
	private readonly startedAt: number;
	private readonly byId = new Map<string, InternalCandidate>();
	private readonly activeToolTargets = new Map<string, string>();
	private readonly lastPublishedRanks = new Map<string, number>();
	private stage: EvidenceBoardStage = "discovering";
	private activeCandidateId: string | undefined;
	private activeAction: EvidenceBoardActiveAction | undefined;
	private reranked = false;
	private sequence = 0;
	private lastEmitAt = -Infinity;
	private dirty = false;
	private settled = false;

	constructor(options: EvidenceBoardTrackerOptions) {
		this.maxCandidates = options.maxCandidates ?? DEFAULT_MAX_CANDIDATES;
		this.throttleMs = options.throttleMs ?? DEFAULT_THROTTLE_MS;
		this.now = options.now ?? (() => Date.now());
		this.versionLookup = options.versionLookup;
		this.onBoard = options.onBoard;
		this.onFocus = options.onFocus;
		this.startedAt = this.now();
	}

	addLightFindHits(hits: readonly LightFindBoardHit[]): void {
		if (this.settled || hits.length === 0) return;
		for (const [index, hit] of hits.entries()) {
			const id = normalizeEvidenceCandidateId(hit.path);
			if (id.length === 0) continue;
			const score = hit.score ?? Math.max(0.1, 0.9 - index * 0.05);
			this.upsertCandidate(id, {
				source: hit.path,
				title: titleForSource(hit.path, hit.name),
				score,
				method: "lightfind",
			});
		}
		this.refreshVersionStates();
		this.emit(false);
	}

	addRetrievalResults(surface: string, results: readonly RetrievalResult[], discoveredLate = false): void {
		if (this.settled || results.length === 0) return;
		for (const [index, result] of results.entries()) {
			const id = normalizeEvidenceCandidateId(result.source);
			if (id.length === 0) continue;
			const method =
				typeof result.metadata?.method === "string" && result.metadata.method.trim().length > 0
					? result.metadata.method.trim()
					: surface;
			const score = Number.isFinite(result.score) ? result.score : Math.max(0.1, 0.85 - index * 0.04);
			const excerpt = cleanExcerptSnippet(result.content);
			const locator = extractLocator(result.metadata);
			this.upsertCandidate(id, {
				source: result.source,
				score,
				method,
				...(excerpt.length > 0 ? { excerpt } : {}),
				...(locator !== undefined ? { locator } : {}),
				...(discoveredLate ? { discoveredLate: true } : {}),
			});
		}
		this.refreshVersionStates();
		this.emit(discoveredLate);
	}

	applyReranked(results: readonly RetrievalResult[]): void {
		if (this.settled || results.length === 0) return;
		this.reranked = true;
		this.stage = "reranking";
		const seenIds = new Set<string>();
		let rankOrder = 0;
		for (const result of results) {
			const id = normalizeEvidenceCandidateId(result.source);
			if (id.length === 0 || seenIds.has(id)) continue;
			seenIds.add(id);
			rankOrder += 1;
			const method =
				typeof result.metadata?.method === "string" && result.metadata.method.trim().length > 0
					? result.metadata.method.trim()
					: "rerank";
			const excerpt = cleanExcerptSnippet(result.content);
			const locator = extractLocator(result.metadata);
			const existing = this.upsertCandidate(id, {
				source: result.source,
				score: Number.isFinite(result.score) ? result.score : 1 - rankOrder * 0.01,
				method,
				...(excerpt.length > 0 ? { excerpt } : {}),
				...(locator !== undefined ? { locator } : {}),
			});
			existing.order = rankOrder;
			existing.promotedRank = undefined;
		}
		for (const candidate of this.byId.values()) {
			if (!seenIds.has(candidate.id)) {
				rankOrder += 1;
				candidate.order = rankOrder;
			}
		}
		this.refreshVersionStates();
		this.emit(true);
	}

	onToolStart(toolCallId: string, toolName: string, args: unknown, intent?: string): void {
		if (this.settled) return;
		if (toolName === "bash" || toolName === "powershell") {
			const command = extractStringArg(args, ["command", "cmd"]) ?? "";
			const isMedia =
				MEDIA_EXTENSIONS.has(extname(command).toLowerCase()) ||
				/pil|pillow|cv2|ffmpeg|ffprobe|image|alpha/iu.test(command);
			this.stage = "analyzing";
			this.activeAction = {
				kind: isMedia ? "media" : "code",
				label:
					intent && intent.trim().length > 0
						? intent.trim()
						: isMedia
							? "Inspecting media"
							: "Verifying with code",
			};
			this.emit(true);
			return;
		}

		const targetPath = extractStringArg(args, ["path", "file_path", "filePath", "target", "url"]);
		if (targetPath === undefined) {
			if (
				toolName.startsWith("search_") ||
				toolName === "lightfind_search" ||
				toolName === "web_search" ||
				toolName === "grep"
			) {
				this.stage = "verifying";
				this.activeAction = {
					kind: "search",
					label: intent && intent.trim().length > 0 ? intent.trim() : `Searching via ${toolName}`,
				};
				this.emit(true);
			}
			return;
		}

		const id = normalizeEvidenceCandidateId(targetPath);
		const existed = this.byId.has(id);
		const candidate = this.upsertCandidate(id, {
			source: targetPath,
			score: 0.95,
			method: toolName,
			...(!existed ? { discoveredLate: true } : {}),
		});
		if (!existed || candidate.rank > 4) {
			candidate.promotedRank = 1;
		}
		const activity = this.activityForTool(toolName, targetPath, intent);
		candidate.activity = activity;
		candidate.statusLabel = statusLabelForActivity(activity);
		this.activeToolTargets.set(toolCallId, id);
		this.activeCandidateId = id;
		this.activeAction = undefined;
		this.stage = "verifying";
		this.refreshVersionStates();
		this.emit(true);
		this.onFocus({
			candidateId: id,
			activity,
			statusLabel: candidate.statusLabel,
			...(candidate.excerpt !== undefined ? { excerpt: candidate.excerpt } : {}),
			...(candidate.locator !== undefined ? { locator: candidate.locator } : {}),
		});
	}

	onToolEnd(toolCallId: string, toolName: string, args: unknown, resultText?: string): void {
		if (this.settled) return;
		if (toolName === "bash" || toolName === "powershell") {
			this.activeAction = undefined;
			if (this.stage === "analyzing") this.stage = "verifying";
			this.emit(true);
			return;
		}
		const id =
			this.activeToolTargets.get(toolCallId) ??
			(() => {
				const raw = extractStringArg(args, ["path", "file_path", "filePath", "target", "url"]);
				return raw === undefined ? undefined : normalizeEvidenceCandidateId(raw);
			})();
		this.activeToolTargets.delete(toolCallId);
		if (id === undefined) {
			if (this.activeAction?.kind === "search") {
				this.activeAction = undefined;
				this.emit(false);
			}
			return;
		}
		const candidate = this.byId.get(id);
		if (candidate === undefined) return;
		if (resultText !== undefined && resultText.trim().length > 0) {
			const cleaned = cleanExcerptSnippet(resultText);
			if (cleaned.length > 0) candidate.excerpt = cleaned;
		}
		if (candidate.activity !== "superseded") {
			candidate.activity = "verified";
			candidate.statusLabel = statusLabelForActivity("verified");
		}
		if (this.activeCandidateId === id) this.activeCandidateId = undefined;
		this.refreshVersionStates();
		this.emit(true);
		this.onFocus({
			candidateId: id,
			activity: candidate.activity,
			statusLabel: candidate.statusLabel ?? statusLabelForActivity(candidate.activity),
			...(candidate.excerpt !== undefined ? { excerpt: candidate.excerpt } : {}),
			...(candidate.locator !== undefined ? { locator: candidate.locator } : {}),
		});
	}

	flushIfDirty(): void {
		if (!this.dirty || this.settled) return;
		this.emit(true);
	}

	settle(cited: readonly { readonly number: number; readonly source?: string }[]): EvidenceBoardSnapshot {
		this.settled = true;
		this.stage = "settled";
		this.activeCandidateId = undefined;
		this.activeAction = undefined;

		for (const item of cited) {
			if (item.source === undefined || item.source.trim().length === 0) continue;
			const id = normalizeEvidenceCandidateId(item.source);
			const candidate = this.upsertCandidate(id, {
				source: item.source,
				score: 1,
				method: "cited",
			});
			candidate.citationNumber = item.number;
			if (candidate.activity !== "superseded") {
				candidate.activity = "verified";
				candidate.statusLabel = statusLabelForActivity("verified");
			}
		}

		this.refreshVersionStates();
		const snapshot = this.buildSnapshot();
		this.onBoard(snapshot);
		return snapshot;
	}

	snapshot(): EvidenceBoardSnapshot {
		return this.buildSnapshot();
	}

	private activityForTool(toolName: string, targetPath: string, intent?: string): EvidenceCandidateActivity {
		if (toolName === "inspect_document_versions" || toolName === "scan_duplicate_documents") {
			return "comparing-versions";
		}
		if (intent !== undefined && VERSION_INTENT_PATTERN.test(intent)) {
			return "comparing-versions";
		}
		const ext = extname(targetPath).toLowerCase();
		if (NUMERIC_EXTENSIONS.has(ext) || (intent !== undefined && NUMERIC_INTENT_PATTERN.test(intent))) {
			return "verifying-numbers";
		}
		return "reading";
	}

	private upsertCandidate(
		id: string,
		input: {
			readonly source: string;
			readonly title?: string;
			readonly score: number;
			readonly method: string;
			readonly excerpt?: string;
			readonly locator?: string;
			readonly discoveredLate?: boolean;
		},
	): InternalCandidate {
		const existing = this.byId.get(id);
		if (existing !== undefined) {
			existing.methods.add(input.method);
			if (input.score > existing.score) existing.score = input.score;
			if (input.excerpt !== undefined && (existing.excerpt === undefined || existing.excerpt.length < 16)) {
				existing.excerpt = input.excerpt;
			}
			if (input.locator !== undefined && existing.locator === undefined) {
				existing.locator = input.locator;
			}
			return existing;
		}
		this.sequence += 1;
		const created: InternalCandidate = {
			id,
			source: input.source,
			title: titleForSource(input.source, input.title),
			locationLabel: locationLabelForSource(input.source),
			score: input.score,
			order: this.sequence,
			rank: this.byId.size + 1,
			activity: "matched",
			methods: new Set([input.method]),
			...(input.excerpt !== undefined ? { excerpt: input.excerpt } : {}),
			...(input.locator !== undefined ? { locator: input.locator } : {}),
			...(input.discoveredLate === true ? { discoveredLate: true } : {}),
		};
		this.byId.set(id, created);
		return created;
	}

	private refreshVersionStates(): void {
		if (this.versionLookup === undefined) return;
		const presentIds = new Set(this.byId.keys());
		for (const candidate of this.byId.values()) {
			const lookup = this.versionLookup(candidate.source);
			candidate.versionRelation = mapVersionRelation(lookup);
			if (
				lookup !== undefined &&
				!lookup.isLatest &&
				lookup.familySize > 1 &&
				presentIds.has(normalizeEvidenceCandidateId(lookup.head))
			) {
				candidate.activity = "superseded";
				candidate.statusLabel = statusLabelForActivity("superseded");
			}
		}
	}

	private sortedCandidates(): InternalCandidate[] {
		const all = Array.from(this.byId.values());
		all.sort((a, b) => {
			if (this.settled) {
				const aCited = a.citationNumber ?? Number.MAX_SAFE_INTEGER;
				const bCited = b.citationNumber ?? Number.MAX_SAFE_INTEGER;
				if (aCited !== bCited) return aCited - bCited;
			}
			const aPromoted = a.promotedRank ?? Number.MAX_SAFE_INTEGER;
			const bPromoted = b.promotedRank ?? Number.MAX_SAFE_INTEGER;
			if (aPromoted !== bPromoted) return aPromoted - bPromoted;
			if (this.reranked) {
				if (a.order !== b.order) return a.order - b.order;
			}
			if (b.score !== a.score) return b.score - a.score;
			return a.order - b.order;
		});
		return all;
	}

	private buildSnapshot(): EvidenceBoardSnapshot {
		const sorted = this.sortedCandidates();
		const top = sorted.slice(0, this.maxCandidates);
		const candidates: EvidenceBoardCandidate[] = top.map((candidate, index) => {
			const rank = index + 1;
			const previousRank = this.lastPublishedRanks.get(candidate.id);
			candidate.rank = rank;
			if (previousRank !== undefined && previousRank !== rank) {
				candidate.previousRank = previousRank;
			}
			return {
				id: candidate.id,
				source: candidate.source,
				title: candidate.title,
				locationLabel: candidate.locationLabel,
				rank,
				...(previousRank !== undefined && previousRank !== rank ? { previousRank } : {}),
				activity: candidate.activity,
				...(candidate.statusLabel !== undefined ? { statusLabel: candidate.statusLabel } : {}),
				...(candidate.excerpt !== undefined ? { excerpt: candidate.excerpt } : {}),
				...(candidate.locator !== undefined ? { locator: candidate.locator } : {}),
				methods: Array.from(candidate.methods),
				...(candidate.versionRelation !== undefined ? { versionRelation: candidate.versionRelation } : {}),
				...(candidate.citationNumber !== undefined ? { citationNumber: candidate.citationNumber } : {}),
				...(candidate.discoveredLate === true ? { discoveredLate: true } : {}),
			};
		});
		for (const candidate of candidates) {
			this.lastPublishedRanks.set(candidate.id, candidate.rank);
		}
		return {
			stage: this.stage,
			candidates,
			totalScanned: this.byId.size,
			elapsedMs: Math.max(0, this.now() - this.startedAt),
			...(this.activeCandidateId !== undefined ? { activeCandidateId: this.activeCandidateId } : {}),
			...(this.activeAction !== undefined ? { activeAction: this.activeAction } : {}),
		};
	}

	private emit(immediate: boolean): void {
		const now = this.now();
		if (!immediate && this.lastEmitAt !== -Infinity && now - this.lastEmitAt < this.throttleMs) {
			this.dirty = true;
			return;
		}
		this.dirty = false;
		this.lastEmitAt = now;
		this.onBoard(this.buildSnapshot());
	}
}
