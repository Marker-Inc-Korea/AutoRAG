import { lstatSync, realpathSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, extname, isAbsolute, join, relative, resolve, sep } from "node:path";
import type { VersionFamilyLookup } from "../dupey/version-family-index.ts";
import { planSourceRoots } from "../filesystem/source-paths.ts";
import { MINSYNC_VISUAL_SUFFIX, minSyncWorkspaceRoot } from "../minsync/paths.ts";
import { loadMirrorIndex } from "../mirror/index-store.ts";
import { parsedMirrorRoot, parsedVisualOutputPath } from "../mirror/paths.ts";
import type { RetrievalResult } from "../retrieval/types.ts";
import { createParsedMirrorMapper } from "./parsed-mirror-tools.ts";

export type EvidenceBoardStage = "discovering" | "reranking" | "verifying" | "analyzing" | "settled";

export type EvidenceCandidateActivity =
	| "matched"
	| "reading"
	| "comparing-versions"
	| "verifying-numbers"
	| "verified"
	| "superseded";

export type EvidenceVersionRelation = "latest" | "older" | "near-duplicate" | "exact-duplicate";

export type EvidenceSourceKind = "file" | "datasource" | "web";

export type EvidenceBoardActionKind = "code" | "media" | "search";

export interface EvidenceBoardActiveAction {
	readonly kind: EvidenceBoardActionKind;
	readonly label: string;
}

export interface EvidenceBoardCandidate {
	readonly id: string;
	readonly source: string;
	readonly sourceKind?: EvidenceSourceKind;
	readonly contentType?: string;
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
	readonly timestampMs?: number;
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

export interface WorkspaceMirrorResolverOptions {
	readonly workspaceRoot: string;
	readonly searchPaths: readonly string[] | (() => readonly string[]);
	readonly minSyncWorkspacePath?: string;
	readonly minSyncBinaryPath?: string;
}

export interface EvidenceBoardTrackerOptions {
	readonly maxCandidates?: number;
	readonly throttleMs?: number;
	readonly now?: () => number;
	readonly workspaceRoot?: string;
	readonly resolveMirrorSource?: (path: string) => string | null | undefined;
	readonly versionLookup?: (sourcePath: string) => VersionFamilyLookup | undefined;
	readonly datasourceContentTypes?: ReadonlyMap<string, string>;
	readonly onBoard: (board: EvidenceBoardSnapshot) => void;
	readonly onFocus: (focus: ReadingFocusUpdate) => void;
}

interface ResolvedEvidenceSource {
	readonly id: string;
	readonly source: string;
	readonly sourceKind: EvidenceSourceKind;
	readonly contentType?: string;
	readonly title: string;
	readonly locationLabel: string;
	readonly timestampMs?: number;
}

interface InternalCandidate {
	readonly id: string;
	source: string;
	sourceKind: EvidenceSourceKind;
	contentType?: string;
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
	timestampMs?: number;
}

const DEFAULT_MAX_CANDIDATES = 200;
const DEFAULT_THROTTLE_MS = 120;
const MAX_EXCERPT_CHARS = 180;
const MAX_TITLE_CHARS = 120;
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
const SEARCH_ONLY_TOOLS = new Set([
	"ls",
	"find",
	"filename_search",
	"lightfind_search",
	"web_search",
	"scan_duplicate_documents",
]);
const OPAQUE_DATASOURCE_SURFACES = new Set(["chunks", "messages", "images", "pages", "notes", "docs"]);
const KNOWN_DATASOURCE_PREFIXES = new Set([
	"wombat",
	"mailcrawl",
	"markr_mail",
	"mail",
	"gmail",
	"slack",
	"discord",
	"nomadamas",
	"kakao",
	"telegram",
	"whatsapp",
	"imessage",
	"teams",
	"obsidian",
	"notion",
	"clawgallery",
	"browser",
	"nogon",
	"bookmarks",
	"lark",
]);
const OS_ROOT_SEGMENTS = new Set([
	"users",
	"home",
	"volumes",
	"tmp",
	"var",
	"private",
	"opt",
	"etc",
	"mnt",
	"media",
	"applications",
	"library",
	"system",
	"root",
	"srv",
	"usr",
	"bin",
	"sbin",
]);
const FILE_BACKED_DATASOURCES = new Set(["obsidian", "clawgallery"]);
const NUMERIC_INTENT_PATTERN =
	/\b(?:sum|total|amount|count|revenue|budget|ratio|table|sheet|calculate|margin|percent)\b|합계|총액|금액|수치|표|비율|계산|정산/iu;
const VERSION_INTENT_PATTERN = /\b(?:version|latest|revision|amendment|diff|supersede)\b|최신|버전|개정|변경|대조/iu;
const INTERNAL_MIRROR_PATTERN =
	/(?:^|[\\/])\.autorag[\\/](?:parsed|minsync|lightfind|fsearch)[\\/]|(?:^|[\\/])\.minsync[\\/]/iu;
const RELATIVE_STAGED_MIRROR_PATTERN = /^files[\\/].+/iu;
const WINDOWS_ABSOLUTE_PATTERN = /^(?:[A-Za-z]:[\\/]|\\\\)/u;

export function normalizeEvidenceCandidateId(source: string): string {
	return source.trim().normalize("NFC");
}

function safeRealpath(targetPath: string): string {
	try {
		return realpathSync(targetPath);
	} catch {
		return resolve(targetPath);
	}
}

function isInsideDir(target: string, dir: string): boolean {
	const rel = relative(dir, target);
	return rel === "" || (!rel.startsWith("..") && !isAbsolute(rel));
}

function expandLocalInputPath(rawPath: string, workspaceRoot?: string): string {
	const trimmed = rawPath.trim().replace(/^@+/u, "");
	if (trimmed === "~") return homedir();
	if (trimmed.startsWith("~/") || trimmed.startsWith("~\\")) {
		return join(homedir(), trimmed.slice(2));
	}
	if (isAbsolute(trimmed) || WINDOWS_ABSOLUTE_PATTERN.test(trimmed)) return trimmed;
	return workspaceRoot !== undefined ? resolve(workspaceRoot, trimmed) : trimmed;
}

function isAbsoluteFilesystemPath(value: string): boolean {
	return isAbsolute(value) || WINDOWS_ABSOLUTE_PATTERN.test(value);
}

function statSafe(
	targetPath: string,
): { readonly isFile: boolean; readonly isDirectory: boolean; readonly mtimeMs: number } | undefined {
	try {
		const info = statSync(targetPath);
		return { isFile: info.isFile(), isDirectory: info.isDirectory(), mtimeMs: info.mtimeMs };
	} catch {
		return undefined;
	}
}

function isInternalMirrorPath(targetPath: string): boolean {
	const normalized = targetPath.trim();
	return INTERNAL_MIRROR_PATTERN.test(normalized) || RELATIVE_STAGED_MIRROR_PATTERN.test(normalized);
}

export function createWorkspaceMirrorSourceResolver(
	options: WorkspaceMirrorResolverOptions,
): (targetPath: string) => string | null | undefined {
	const workspaceRoot = resolve(options.workspaceRoot);
	const workspaceReal = safeRealpath(workspaceRoot);
	const minSyncRoot = resolve(options.minSyncWorkspacePath ?? minSyncWorkspaceRoot(workspaceRoot));
	const minSyncFilesRoot = join(minSyncRoot, "files");
	const minSyncFilesReal = safeRealpath(minSyncFilesRoot);
	const parsedRoot = resolve(parsedMirrorRoot(workspaceRoot));
	const parsedRootReal = safeRealpath(parsedRoot);
	const autoragDir = join(workspaceRoot, ".autorag");
	const autoragDirReal = safeRealpath(autoragDir);
	const legacyMinSyncDir = join(workspaceRoot, ".minsync");
	const legacyMinSyncDirReal = safeRealpath(legacyMinSyncDir);
	const readSearchPaths =
		typeof options.searchPaths === "function" ? options.searchPaths : () => options.searchPaths as readonly string[];
	const mapper = createParsedMirrorMapper({
		workspaceRoot,
		searchPaths: readSearchPaths,
	});
	let parsedIndexByOutput: Map<string, string> | undefined;

	const ensureParsedIndex = (): Map<string, string> => {
		if (parsedIndexByOutput !== undefined) return parsedIndexByOutput;
		const map = new Map<string, string>();
		try {
			const index = loadMirrorIndex(workspaceRoot, {
				...(options.minSyncBinaryPath !== undefined ? { minSyncBinaryPath: options.minSyncBinaryPath } : {}),
			});
			for (const entry of Object.values(index.entries)) {
				const sourcePath = entry.sourcePath;
				map.set(resolve(entry.outputPath).normalize("NFC"), sourcePath);
				map.set(safeRealpath(entry.outputPath).normalize("NFC"), sourcePath);
				const visualPath = parsedVisualOutputPath(workspaceRoot, entry.virtualPath);
				map.set(resolve(visualPath).normalize("NFC"), sourcePath);
				map.set(safeRealpath(visualPath).normalize("NFC"), sourcePath);
				const legacyVirtual = join(parsedRoot, "files", `${entry.virtualPath.replace(/^\/+/u, "")}.md`);
				map.set(resolve(legacyVirtual).normalize("NFC"), sourcePath);
			}
		} catch {}
		parsedIndexByOutput = map;
		return map;
	};

	const mapStagedRelative = (posixRel: string): string | undefined => {
		const isVisual = posixRel.endsWith(MINSYNC_VISUAL_SUFFIX);
		const withoutSuffix = isVisual
			? posixRel.slice(0, -MINSYNC_VISUAL_SUFFIX.length)
			: posixRel.endsWith(".md")
				? posixRel.slice(0, -".md".length)
				: posixRel;
		const slash = withoutSuffix.indexOf("/");
		if (slash <= 0) return undefined;
		const prefixSegment = withoutSuffix.slice(0, slash);
		const rest = withoutSuffix.slice(slash + 1);
		if (rest.length === 0) return undefined;
		for (const root of planSourceRoots(readSearchPaths())) {
			const prefix = root.prefix.replace(/^\/+/u, "");
			if (prefix === prefixSegment) {
				return resolve(root.rootPath, ...rest.split("/"));
			}
		}
		return undefined;
	};

	return (targetPath: string): string | null | undefined => {
		const trimmed = targetPath.trim();
		if (trimmed.length === 0) return undefined;
		const posixTrimmed = trimmed.replaceAll("\\", "/");
		if (posixTrimmed.startsWith("files/")) {
			const rel = posixTrimmed.slice("files/".length);
			return mapStagedRelative(rel) ?? null;
		}
		if (!isAbsoluteFilesystemPath(trimmed)) return undefined;
		const abs = resolve(trimmed);
		const real = safeRealpath(abs);

		if (isInsideDir(abs, minSyncFilesRoot) || isInsideDir(real, minSyncFilesReal)) {
			const mapped = mapper.toSourcePath(abs) ?? mapper.toSourcePath(real);
			if (mapped !== undefined) return mapped.sourcePath;
			const base = isInsideDir(real, minSyncFilesReal) ? minSyncFilesReal : minSyncFilesRoot;
			const rel = relative(base, isInsideDir(real, minSyncFilesReal) ? real : abs)
				.split(sep)
				.join("/");
			return mapStagedRelative(rel) ?? null;
		}

		if (isInsideDir(abs, parsedRoot) || isInsideDir(real, parsedRootReal)) {
			const byOutput = ensureParsedIndex();
			const hit = byOutput.get(abs.normalize("NFC")) ?? byOutput.get(real.normalize("NFC"));
			if (hit !== undefined) return hit;
			const base = isInsideDir(real, parsedRootReal) ? parsedRootReal : parsedRoot;
			const rel = relative(base, isInsideDir(real, parsedRootReal) ? real : abs)
				.split(sep)
				.join("/");
			if (rel.startsWith("files/")) {
				const mapped = mapStagedRelative(rel.slice("files/".length));
				if (mapped !== undefined) return mapped;
			}
			return null;
		}

		if (
			isInsideDir(abs, autoragDir) ||
			isInsideDir(real, autoragDirReal) ||
			isInsideDir(abs, legacyMinSyncDir) ||
			isInsideDir(real, legacyMinSyncDirReal)
		) {
			if (abs === workspaceRoot || real === workspaceReal) return undefined;
			return null;
		}

		return undefined;
	};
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

function trimTitle(raw: string): string {
	const collapsed = raw.replace(/\s+/gu, " ").trim().normalize("NFC");
	if (collapsed.length <= MAX_TITLE_CHARS) return collapsed;
	return `${collapsed.slice(0, Math.max(0, MAX_TITLE_CHARS - 1)).trimEnd()}…`;
}

function pickMetadataString(
	metadata: Record<string, unknown> | undefined,
	keys: readonly string[],
): string | undefined {
	if (metadata === undefined) return undefined;
	for (const key of keys) {
		const value = metadata[key];
		if (typeof value === "string" && value.trim().length > 0) return value.trim();
	}
	return undefined;
}

function extractTimestampMs(metadata: Record<string, unknown> | undefined): number | undefined {
	if (metadata === undefined) return undefined;
	for (const key of ["publishedAt", "sourceMtimeMs"]) {
		const value = metadata[key];
		if (typeof value === "number" && Number.isFinite(value) && value > 0) {
			return value < 1e11 ? Math.round(value * 1000) : Math.round(value);
		}
	}
	for (const key of ["timestamp", "startedAt", "date", "visitedAt", "endedAt"]) {
		const value = metadata[key];
		if (typeof value === "number" && Number.isFinite(value) && value > 0) {
			return value < 1e11 ? Math.round(value * 1000) : Math.round(value);
		}
		if (typeof value === "string" && value.trim().length > 0) {
			const numeric = Number(value.trim());
			if (Number.isFinite(numeric) && numeric > 1_000_000_000) {
				return numeric < 1e11 ? Math.round(numeric * 1000) : Math.round(numeric);
			}
			const parsed = Date.parse(value.trim());
			if (Number.isFinite(parsed) && parsed > 0) return parsed;
		}
	}
	return undefined;
}

function titleForSource(source: string, explicitTitle?: string): string {
	if (explicitTitle !== undefined && explicitTitle.trim().length > 0) return trimTitle(explicitTitle);
	if (/^https?:\/\//iu.test(source)) {
		try {
			const parsed = new URL(source);
			const tail = parsed.pathname.split("/").filter(Boolean).at(-1);
			return trimTitle(tail ? decodeURIComponent(tail) : parsed.hostname);
		} catch {
			return trimTitle(source);
		}
	}
	const base = basename(source);
	return trimTitle(base.length > 0 ? base : source);
}

function locationLabelForSource(source: string): string {
	if (/^https?:\/\//iu.test(source)) {
		try {
			return new URL(source).hostname;
		} catch {
			return "web";
		}
	}
	const dir = dirname(source);
	if (dir === "." || dir === "/" || dir === "") return "";
	const segments = dir.split(/[\\/]/u).filter(Boolean);
	return segments.slice(-2).join("/").normalize("NFC");
}

function parseDatasourceVirtualPath(
	source: string,
	metadata?: Record<string, unknown>,
	knownDatasources?: ReadonlyMap<string, string>,
):
	| {
			readonly datasourceId: string;
			readonly instanceId: string;
			readonly surface?: string;
			readonly hierarchyBeforeChunks?: string;
			readonly isBareScope: boolean;
	  }
	| undefined {
	if (!source.startsWith("/") || /^https?:\/\//iu.test(source)) return undefined;
	const parts = source.split("/").filter((segment) => segment.length > 0);
	if (parts.length === 0) return undefined;
	const firstLower = parts[0]!.toLowerCase();
	if (OS_ROOT_SEGMENTS.has(firstLower)) return undefined;
	const metaDs = pickMetadataString(metadata, ["datasourceId"]);
	if (metaDs === undefined && statSafe(source) !== undefined) return undefined;
	if (parts[0] === "datasources" && parts.length === 1) {
		return { datasourceId: "datasources", instanceId: "all", isBareScope: true };
	}
	const chunksIndex = parts.indexOf("chunks");
	if (chunksIndex >= 2 && chunksIndex < parts.length - 1) {
		const datasourceId = metaDs ?? parts[0]!;
		const instanceId = pickMetadataString(metadata, ["instanceId"]) ?? parts[1]!;
		const between = parts.slice(2, chunksIndex);
		return {
			datasourceId,
			instanceId,
			surface: "chunks",
			...(between.length > 0 ? { hierarchyBeforeChunks: between.join("/") } : {}),
			isBareScope: false,
		};
	}
	const third = parts[2];
	const isKnownConfigured = knownDatasources?.has(parts[0]!) === true || knownDatasources?.has(firstLower) === true;
	if (
		parts.length >= 4 &&
		third !== undefined &&
		OPAQUE_DATASOURCE_SURFACES.has(third) &&
		(metaDs !== undefined || isKnownConfigured || KNOWN_DATASOURCE_PREFIXES.has(firstLower))
	) {
		const datasourceId = metaDs ?? parts[0]!;
		const instanceId = pickMetadataString(metadata, ["instanceId"]) ?? parts[1]!;
		return {
			datasourceId,
			instanceId,
			surface: third,
			isBareScope: false,
		};
	}
	if (metaDs !== undefined && parts[0] === metaDs) {
		return {
			datasourceId: metaDs,
			instanceId: pickMetadataString(metadata, ["instanceId"]) ?? parts[1] ?? "default",
			...(third !== undefined ? { surface: third } : {}),
			isBareScope: parts.length <= 2,
		};
	}
	return undefined;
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
	private readonly workspaceRoot: string | undefined;
	private readonly resolveMirrorSource: ((path: string) => string | null | undefined) | undefined;
	private readonly versionLookup: ((sourcePath: string) => VersionFamilyLookup | undefined) | undefined;
	private readonly datasourceContentTypes: ReadonlyMap<string, string> | undefined;
	private readonly onBoard: (board: EvidenceBoardSnapshot) => void;
	private readonly onFocus: (focus: ReadingFocusUpdate) => void;
	private readonly startedAt: number;
	private readonly byId = new Map<string, InternalCandidate>();
	private readonly rawSourceToId = new Map<string, string>();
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
		this.workspaceRoot = options.workspaceRoot;
		this.resolveMirrorSource = options.resolveMirrorSource;
		this.versionLookup = options.versionLookup;
		this.datasourceContentTypes = options.datasourceContentTypes;
		this.onBoard = options.onBoard;
		this.onFocus = options.onFocus;
		this.startedAt = this.now();
	}

	addLightFindHits(hits: readonly LightFindBoardHit[]): void {
		if (this.settled || hits.length === 0) return;
		let added = false;
		for (const [index, hit] of hits.entries()) {
			const resolved = this.resolveCandidate(hit.path, undefined, hit.name);
			if (resolved === null) continue;
			const score = hit.score ?? Math.max(0.1, 0.9 - index * 0.05);
			this.upsertResolved(resolved, {
				score,
				method: "lightfind",
			});
			added = true;
		}
		if (!added) return;
		this.refreshVersionStates();
		this.emit(false);
	}

	addRetrievalResults(surface: string, results: readonly RetrievalResult[], discoveredLate = false): void {
		if (this.settled || results.length === 0) return;
		let added = false;
		for (const [index, result] of results.entries()) {
			const resolved = this.resolveCandidate(result.source, result.metadata);
			if (resolved === null) continue;
			const method =
				typeof result.metadata?.method === "string" && result.metadata.method.trim().length > 0
					? result.metadata.method.trim()
					: surface;
			const score = Number.isFinite(result.score) ? result.score : Math.max(0.1, 0.85 - index * 0.04);
			const excerpt = cleanExcerptSnippet(result.content);
			const locator = extractLocator(result.metadata);
			this.upsertResolved(resolved, {
				score,
				method,
				...(excerpt.length > 0 ? { excerpt } : {}),
				...(locator !== undefined ? { locator } : {}),
				...(discoveredLate ? { discoveredLate: true } : {}),
			});
			added = true;
		}
		if (!added) return;
		this.refreshVersionStates();
		this.emit(discoveredLate);
	}

	applyReranked(results: readonly RetrievalResult[]): void {
		if (this.settled || results.length === 0) return;
		const resolvedList: { readonly resolved: ResolvedEvidenceSource; readonly result: RetrievalResult }[] = [];
		const seenIds = new Set<string>();
		for (const result of results) {
			const resolved = this.resolveCandidate(result.source, result.metadata);
			if (resolved === null || seenIds.has(resolved.id)) continue;
			seenIds.add(resolved.id);
			resolvedList.push({ resolved, result });
		}
		if (resolvedList.length === 0) return;
		this.reranked = true;
		this.stage = "reranking";
		let rankOrder = 0;
		for (const { resolved, result } of resolvedList) {
			rankOrder += 1;
			const method =
				typeof result.metadata?.method === "string" && result.metadata.method.trim().length > 0
					? result.metadata.method.trim()
					: "rerank";
			const excerpt = cleanExcerptSnippet(result.content);
			const locator = extractLocator(result.metadata);
			const existing = this.upsertResolved(resolved, {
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

		const isSearchTool = toolName.startsWith("search_") || SEARCH_ONLY_TOOLS.has(toolName);
		if (isSearchTool) {
			this.stage = "verifying";
			this.activeAction = {
				kind: "search",
				label: intent && intent.trim().length > 0 ? intent.trim() : `Searching via ${toolName}`,
			};
			this.emit(true);
			return;
		}

		const targetPath = extractStringArg(args, ["path", "file_path", "filePath", "target", "url"]);
		if (targetPath === undefined) {
			if (toolName === "grep") {
				this.stage = "verifying";
				this.activeAction = {
					kind: "search",
					label: intent && intent.trim().length > 0 ? intent.trim() : "Searching via grep",
				};
				this.emit(true);
			}
			return;
		}

		const resolved = this.resolveCandidate(targetPath, undefined, undefined, { forToolStart: true });
		if (resolved === null) {
			if (toolName === "grep") {
				this.stage = "verifying";
				this.activeAction = {
					kind: "search",
					label: intent && intent.trim().length > 0 ? intent.trim() : "Searching via grep",
				};
				this.emit(true);
			}
			return;
		}

		const existed = this.byId.has(resolved.id);
		const candidate = this.upsertResolved(resolved, {
			score: 0.95,
			method: toolName,
			...(!existed ? { discoveredLate: true } : {}),
		});
		if (!existed || candidate.rank > 4) {
			candidate.promotedRank = 1;
		}
		const activity = this.activityForTool(toolName, resolved.source, intent);
		candidate.activity = activity;
		candidate.statusLabel = statusLabelForActivity(activity);
		this.activeToolTargets.set(toolCallId, resolved.id);
		this.activeCandidateId = resolved.id;
		this.activeAction = undefined;
		this.stage = "verifying";
		this.refreshVersionStates();
		this.emit(true);
		this.onFocus({
			candidateId: resolved.id,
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
				if (raw === undefined) return undefined;
				return this.rawSourceToId.get(raw.trim().normalize("NFC")) ?? this.resolveCandidate(raw)?.id;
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
			const resolved = this.resolveCandidate(item.source);
			if (resolved === null) continue;
			const candidate = this.upsertResolved(resolved, {
				score: 1,
				method: "cited",
			});
			if (candidate.citationNumber === undefined || item.number < candidate.citationNumber) {
				candidate.citationNumber = item.number;
			}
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

	private resolveCandidate(
		rawSource: string,
		metadata?: Record<string, unknown>,
		explicitTitle?: string,
		options?: { readonly forToolStart?: boolean },
	): ResolvedEvidenceSource | null {
		const trimmed = rawSource.trim();
		if (trimmed.length === 0) return null;
		const rawKey = trimmed.normalize("NFC");

		if (metadata === undefined) {
			const rememberedId = this.rawSourceToId.get(rawKey);
			if (rememberedId !== undefined) {
				const existing = this.byId.get(rememberedId);
				if (existing !== undefined) {
					return {
						id: existing.id,
						source: existing.source,
						sourceKind: existing.sourceKind,
						...(existing.contentType !== undefined ? { contentType: existing.contentType } : {}),
						title: existing.title,
						locationLabel: existing.locationLabel,
						...(existing.timestampMs !== undefined ? { timestampMs: existing.timestampMs } : {}),
					};
				}
			}
		}

		if (/^https?:\/\//iu.test(trimmed)) {
			const resolved: ResolvedEvidenceSource = {
				id: normalizeEvidenceCandidateId(trimmed),
				source: trimmed,
				sourceKind: "web",
				title: titleForSource(trimmed, pickMetadataString(metadata, ["title"]) ?? explicitTitle),
				locationLabel: locationLabelForSource(trimmed),
				...(extractTimestampMs(metadata) !== undefined ? { timestampMs: extractTimestampMs(metadata) } : {}),
			};
			this.rawSourceToId.set(rawKey, resolved.id);
			return resolved;
		}

		const virtual = parseDatasourceVirtualPath(trimmed, metadata, this.datasourceContentTypes);
		if (virtual !== undefined) {
			if (virtual.isBareScope) return null;
			const resolved = this.resolveDatasourceCandidate(trimmed, virtual, metadata, explicitTitle);
			if (resolved !== null) this.rawSourceToId.set(rawKey, resolved.id);
			return resolved;
		}

		if (options?.forToolStart === true && /^\/[^/]+$/u.test(trimmed) && statSafe(trimmed) === undefined) {
			return null;
		}

		const local = this.resolveLocalFileCandidate(trimmed, metadata, explicitTitle);
		if (local !== null) this.rawSourceToId.set(rawKey, local.id);
		return local;
	}

	private resolveDatasourceCandidate(
		rawSource: string,
		virtual: NonNullable<ReturnType<typeof parseDatasourceVirtualPath>>,
		metadata: Record<string, unknown> | undefined,
		explicitTitle?: string,
	): ResolvedEvidenceSource | null {
		const localPath = pickMetadataString(metadata, ["path", "filePath"]);
		if (localPath !== undefined && isAbsoluteFilesystemPath(localPath) && !localPath.includes("#")) {
			const stat = statSafe(localPath);
			if (stat?.isFile === true || (stat === undefined && FILE_BACKED_DATASOURCES.has(virtual.datasourceId))) {
				const local = this.resolveLocalFileCandidate(localPath, metadata, explicitTitle);
				if (local !== null) return local;
			}
		}

		const metaUrl = pickMetadataString(metadata, ["url"]);
		if (metaUrl !== undefined && /^https?:\/\//iu.test(metaUrl)) {
			const ts = extractTimestampMs(metadata);
			return {
				id: normalizeEvidenceCandidateId(metaUrl),
				source: metaUrl,
				sourceKind: "web",
				title: titleForSource(metaUrl, pickMetadataString(metadata, ["title"]) ?? explicitTitle),
				locationLabel: locationLabelForSource(metaUrl),
				...(ts !== undefined ? { timestampMs: ts } : {}),
			};
		}

		const ds = virtual.datasourceId;
		const inst = virtual.instanceId;
		const ts = extractTimestampMs(metadata);
		const contentType =
			pickMetadataString(metadata, ["contentType"]) ??
			this.datasourceContentTypes?.get(ds) ??
			this.datasourceContentTypes?.get(ds.toLowerCase());
		const contentTypeProp = contentType !== undefined ? { contentType } : {};
		const defaultLocation = `${ds} · ${inst}`;

		const sessionKey = pickMetadataString(metadata, ["sessionKey", "sessionId"]);
		if (sessionKey !== undefined) {
			const agent = pickMetadataString(metadata, ["agent"]);
			const title = trimTitle(pickMetadataString(metadata, ["title"]) ?? sessionKey);
			return {
				id: normalizeEvidenceCandidateId(`ds:${ds}:${inst}:session:${sessionKey}`),
				source: rawSource,
				sourceKind: "datasource",
				...contentTypeProp,
				title,
				locationLabel: agent !== undefined ? `${ds} · ${agent}` : defaultLocation,
				...(ts !== undefined ? { timestampMs: ts } : {}),
			};
		}

		const mailKey = pickMetadataString(metadata, ["threadId", "messageId"]);
		const subject = pickMetadataString(metadata, ["subject"]);
		const from = pickMetadataString(metadata, ["from"]);
		if (mailKey !== undefined && (subject !== undefined || from !== undefined || ds.includes("mail"))) {
			return {
				id: normalizeEvidenceCandidateId(`ds:${ds}:${inst}:mail:${mailKey}`),
				source: rawSource,
				sourceKind: "datasource",
				...contentTypeProp,
				title: trimTitle(subject ?? pickMetadataString(metadata, ["title"]) ?? from ?? defaultLocation),
				locationLabel: from !== undefined ? `${ds} · ${from}` : defaultLocation,
				...(ts !== undefined ? { timestampMs: ts } : {}),
			};
		}

		const channelId = pickMetadataString(metadata, ["channelId"]);
		const channelName = pickMetadataString(metadata, ["channelName"]);
		const guildId = pickMetadataString(metadata, ["guildId"]);
		const guildName = pickMetadataString(metadata, ["guildName"]);
		if (channelId !== undefined || channelName !== undefined) {
			const parentKey = `${guildId ?? guildName ?? ""}:${channelId ?? channelName ?? ""}`;
			const channelLabel = channelName !== undefined ? `#${channelName.replace(/^#+/u, "")}` : undefined;
			const title = trimTitle(
				channelLabel !== undefined
					? guildName !== undefined
						? `${guildName} / ${channelLabel}`
						: channelLabel
					: (pickMetadataString(metadata, ["title"]) ?? defaultLocation),
			);
			return {
				id: normalizeEvidenceCandidateId(`ds:${ds}:${inst}:channel:${parentKey}`),
				source: rawSource,
				sourceKind: "datasource",
				...contentTypeProp,
				title,
				locationLabel: defaultLocation,
				...(ts !== undefined ? { timestampMs: ts } : {}),
			};
		}

		const chatId = pickMetadataString(metadata, ["chatId"]);
		const chatName = pickMetadataString(metadata, ["chatName"]);
		if (chatId !== undefined || chatName !== undefined) {
			return {
				id: normalizeEvidenceCandidateId(`ds:${ds}:${inst}:chat:${chatId ?? chatName ?? ""}`),
				source: rawSource,
				sourceKind: "datasource",
				...contentTypeProp,
				title: trimTitle(chatName ?? pickMetadataString(metadata, ["title"]) ?? defaultLocation),
				locationLabel: defaultLocation,
				...(ts !== undefined ? { timestampMs: ts } : {}),
			};
		}

		const docKey = pickMetadataString(metadata, ["docId", "pageId", "file"]);
		if (docKey !== undefined) {
			return {
				id: normalizeEvidenceCandidateId(`ds:${ds}:${inst}:doc:${docKey}`),
				source: rawSource,
				sourceKind: "datasource",
				...contentTypeProp,
				title: trimTitle(pickMetadataString(metadata, ["title"]) ?? basename(docKey) ?? defaultLocation),
				locationLabel: defaultLocation,
				...(ts !== undefined ? { timestampMs: ts } : {}),
			};
		}

		const hierarchy = pickMetadataString(metadata, ["hierarchy"]) ?? virtual.hierarchyBeforeChunks;
		if (hierarchy !== undefined && hierarchy.length > 0) {
			const leaf = hierarchy.split("/").filter(Boolean).at(-1);
			return {
				id: normalizeEvidenceCandidateId(`ds:${ds}:${inst}:hier:${hierarchy}`),
				source: rawSource,
				sourceKind: "datasource",
				...contentTypeProp,
				title: trimTitle(pickMetadataString(metadata, ["title"]) ?? leaf ?? defaultLocation),
				locationLabel: defaultLocation,
				...(ts !== undefined ? { timestampMs: ts } : {}),
			};
		}

		const metaTitle = pickMetadataString(metadata, ["title"]);
		return {
			id: normalizeEvidenceCandidateId(
				metaTitle !== undefined ? `ds:${ds}:${inst}:title:${metaTitle}` : `ds:${ds}:${inst}`,
			),
			source: rawSource,
			sourceKind: "datasource",
			...contentTypeProp,
			title: trimTitle(metaTitle ?? defaultLocation),
			locationLabel: defaultLocation,
			...(ts !== undefined ? { timestampMs: ts } : {}),
		};
	}

	private resolveLocalFileCandidate(
		rawSource: string,
		metadata: Record<string, unknown> | undefined,
		explicitTitle?: string,
	): ResolvedEvidenceSource | null {
		let candidatePath = expandLocalInputPath(rawSource, this.workspaceRoot);
		const mirrorMapped = this.resolveMirrorSource?.(candidatePath);
		if (mirrorMapped === null) return null;
		if (typeof mirrorMapped === "string" && mirrorMapped.trim().length > 0) {
			candidatePath = mirrorMapped.trim();
		} else if (this.resolveMirrorSource !== undefined && rawSource !== candidatePath) {
			const rawMapped = this.resolveMirrorSource(rawSource);
			if (rawMapped === null) return null;
			if (typeof rawMapped === "string" && rawMapped.trim().length > 0) {
				candidatePath = rawMapped.trim();
			}
		}

		if (isInternalMirrorPath(candidatePath)) return null;

		const stat = statSafe(candidatePath);
		if (stat?.isDirectory === true) return null;
		const canonicalReal = stat?.isFile === true ? safeRealpath(candidatePath) : candidatePath;
		if (isInternalMirrorPath(canonicalReal)) return null;
		let isDirectSymlink = false;
		try {
			isDirectSymlink = lstatSync(candidatePath).isSymbolicLink();
		} catch {}
		const displaySource = isDirectSymlink ? canonicalReal : candidatePath;

		const id = normalizeEvidenceCandidateId(canonicalReal);
		if (id.length === 0) return null;
		const ts = extractTimestampMs(metadata) ?? stat?.mtimeMs;
		const useExplicitTitle =
			explicitTitle !== undefined &&
			explicitTitle.trim().length > 0 &&
			displaySource.normalize("NFC") === rawSource.trim().normalize("NFC");
		return {
			id,
			source: displaySource,
			sourceKind: "file",
			title: titleForSource(displaySource, useExplicitTitle ? explicitTitle : undefined),
			locationLabel: locationLabelForSource(displaySource),
			...(ts !== undefined ? { timestampMs: ts } : {}),
		};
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

	private upsertResolved(
		resolved: ResolvedEvidenceSource,
		input: {
			readonly score: number;
			readonly method: string;
			readonly excerpt?: string;
			readonly locator?: string;
			readonly discoveredLate?: boolean;
		},
	): InternalCandidate {
		const existing = this.byId.get(resolved.id);
		if (existing !== undefined) {
			existing.methods.add(input.method);
			if (input.score > existing.score) existing.score = input.score;
			if (input.excerpt !== undefined && (existing.excerpt === undefined || existing.excerpt.length < 16)) {
				existing.excerpt = input.excerpt;
			}
			if (input.locator !== undefined && existing.locator === undefined) {
				existing.locator = input.locator;
			}
			if (resolved.timestampMs !== undefined && existing.timestampMs === undefined) {
				existing.timestampMs = resolved.timestampMs;
			}
			if (resolved.contentType !== undefined && existing.contentType === undefined) {
				existing.contentType = resolved.contentType;
			}
			return existing;
		}
		this.sequence += 1;
		const created: InternalCandidate = {
			id: resolved.id,
			source: resolved.source,
			sourceKind: resolved.sourceKind,
			...(resolved.contentType !== undefined ? { contentType: resolved.contentType } : {}),
			title: resolved.title,
			locationLabel: resolved.locationLabel,
			score: input.score,
			order: this.sequence,
			rank: this.byId.size + 1,
			activity: "matched",
			methods: new Set([input.method]),
			...(input.excerpt !== undefined ? { excerpt: input.excerpt } : {}),
			...(input.locator !== undefined ? { locator: input.locator } : {}),
			...(input.discoveredLate === true ? { discoveredLate: true } : {}),
			...(resolved.timestampMs !== undefined ? { timestampMs: resolved.timestampMs } : {}),
		};
		this.byId.set(resolved.id, created);
		return created;
	}

	private refreshVersionStates(): void {
		if (this.versionLookup === undefined) return;
		const presentIds = new Set(this.byId.keys());
		for (const candidate of this.byId.values()) {
			if (candidate.sourceKind !== "file") continue;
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
		const visible = this.settled ? sorted.filter((candidate) => candidate.citationNumber !== undefined) : sorted;
		const top = visible.slice(0, this.maxCandidates);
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
				sourceKind: candidate.sourceKind,
				...(candidate.contentType !== undefined ? { contentType: candidate.contentType } : {}),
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
				...(candidate.timestampMs !== undefined ? { timestampMs: candidate.timestampMs } : {}),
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
