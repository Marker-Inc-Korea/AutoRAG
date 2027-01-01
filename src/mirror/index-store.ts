import { createHash } from "node:crypto";
import { existsSync, lstatSync, readdirSync, realpathSync } from "node:fs";
import { lstat, readdir } from "node:fs/promises";
import { join, resolve } from "node:path";
import { z } from "zod";
import { lookupMinSyncInPath } from "../minsync/binary.ts";
import { minSyncBinaryMissingError } from "../minsync/errors.ts";
import { executableName } from "../minsync/installer.ts";
import { type MinSyncStageInspectReport, readMinSyncStage, readMinSyncStageAsync } from "../minsync/stage.ts";
import { parsedMirrorRoot } from "./paths.ts";

interface CachedMirrorIndex {
	readonly rootKey: string;
	readonly stamp: string;
	readonly index: ParsedMirrorIndex;
}

const MAX_MIRROR_INDEX_CACHE_ENTRIES = 32;
const mirrorIndexCache = new Map<string, CachedMirrorIndex>();
const inFlightMirrorIndexLoads = new Map<string, Promise<ParsedMirrorIndex>>();

function canonicalRootPath(root: string): string {
	const absolute = resolve(root);
	try {
		return realpathSync(absolute);
	} catch {
		return absolute;
	}
}

function mirrorIndexCacheKey(root: string, binaryPath: string): { readonly rootKey: string; readonly key: string } {
	const rootKey = canonicalRootPath(root);
	return { rootKey, key: `${rootKey}\0${binaryPath}` };
}

function cacheMirrorIndexEntry(key: string, entry: CachedMirrorIndex): void {
	mirrorIndexCache.delete(key);
	mirrorIndexCache.set(key, entry);
	while (mirrorIndexCache.size > MAX_MIRROR_INDEX_CACHE_ENTRIES) {
		const oldest = mirrorIndexCache.keys().next().value;
		if (oldest === undefined) break;
		mirrorIndexCache.delete(oldest);
	}
}

function isStageLockFile(name: string): boolean {
	return name === "lock" || name.endsWith(".lock");
}

function computeStageStampSync(stateDir: string): string | undefined {
	const dirStat = lstatSync(stateDir, { throwIfNoEntry: false });
	if (!dirStat?.isDirectory()) return undefined;
	let names: string[];
	try {
		names = readdirSync(stateDir)
			.filter((name) => !isStageLockFile(name))
			.sort();
	} catch {
		return undefined;
	}
	const parts: string[] = [];
	for (const name of names) {
		const childStat = lstatSync(join(stateDir, name), { throwIfNoEntry: false });
		parts.push(
			childStat
				? `${name}:${childStat.ino}:${childStat.size}:${childStat.mtimeMs}:${childStat.ctimeMs}`
				: `${name}:x`,
		);
	}
	return parts.length > 0 ? parts.join(",") : `empty:${dirStat.ino}:${dirStat.mtimeMs}`;
}

async function computeStageStampAsync(stateDir: string): Promise<string | undefined> {
	const dirStat = await lstat(stateDir).catch(() => undefined);
	if (!dirStat?.isDirectory()) return undefined;
	let names: string[];
	try {
		names = (await readdir(stateDir)).filter((name) => !isStageLockFile(name)).sort();
	} catch {
		return undefined;
	}
	const stats = await Promise.all(names.map((name) => lstat(join(stateDir, name)).catch(() => undefined)));
	const parts: string[] = [];
	for (let i = 0; i < names.length; i += 1) {
		const childStat = stats[i];
		parts.push(
			childStat
				? `${names[i]}:${childStat.ino}:${childStat.size}:${childStat.mtimeMs}:${childStat.ctimeMs}`
				: `${names[i]}:x`,
		);
	}
	return parts.length > 0 ? parts.join(",") : `empty:${dirStat.ino}:${dirStat.mtimeMs}`;
}

export function invalidateMirrorIndexCache(root?: string): void {
	if (root === undefined) {
		mirrorIndexCache.clear();
		inFlightMirrorIndexLoads.clear();
		return;
	}
	const rootKey = canonicalRootPath(root);
	for (const [key, entry] of mirrorIndexCache) {
		if (entry.rootKey === rootKey) mirrorIndexCache.delete(key);
	}
	const inFlightPrefix = `${rootKey}\0`;
	for (const key of inFlightMirrorIndexLoads.keys()) {
		if (key.startsWith(inFlightPrefix)) inFlightMirrorIndexLoads.delete(key);
	}
}

const mirrorSourceSchema = z.object({
	virtualPath: z.string(),
	sourcePath: z.string(),
	parserName: z.string(),
	sourceMtimeNs: z.number(),
	sourceSizeBytes: z.number(),
	parserVersion: z.string().optional(),
	sourceVersion: z.string().optional(),
});

export interface ParsedMirrorEntry {
	readonly virtualPath: string;
	readonly sourcePath: string;
	readonly outputPath: string;
	readonly parserName: string;
	readonly sourceMtimeNs: number;
	readonly sourceSizeBytes: number;
	readonly updatedAt: string;
	readonly parserVersion?: string;
	readonly sourceVersion?: string;
	readonly parserFingerprint?: string;
}

export type ParsedMirrorSkipReason =
	"duplicate-excluded" | "user-excluded" | "parser-skipped" | "parser-failed" | "source-unreadable" | "needs-ocr";

export interface ParsedMirrorSkipEntry {
	readonly virtualPath: string;
	readonly sourcePath: string;
	readonly reason: ParsedMirrorSkipReason;
	readonly sourceMtimeNs: number;
	readonly sourceSizeBytes: number;
	readonly parserName?: string;
	readonly parserVersion?: string;
	readonly parserFingerprint?: string;
}

export interface ParsedMirrorIndex {
	readonly version: 1;
	readonly entries: Readonly<Record<string, ParsedMirrorEntry>>;
	readonly skipped?: Readonly<Record<string, ParsedMirrorSkipEntry>>;
	readonly known?: readonly string[];
}

export function emptyMirrorIndex(): ParsedMirrorIndex {
	return { version: 1, entries: {} };
}

export function mirrorStageKey(virtualPath: string): string {
	return createHash("sha256").update(virtualPath).digest("hex");
}

export function loadMirrorIndex(
	root: string,
	options: { readonly minSyncBinaryPath?: string } = {},
): ParsedMirrorIndex {
	const stateDir = join(parsedMirrorRoot(root), "stage");
	const stamp = computeStageStampSync(stateDir);
	if (stamp === undefined) return emptyMirrorIndex();
	const binaryPath =
		options.minSyncBinaryPath ??
		lookupMinSyncInPath(process.env) ??
		join(root, ".autorag", "bin", executableName(process.platform));
	if (!existsSync(binaryPath)) throw minSyncBinaryMissingError();
	const { rootKey, key } = mirrorIndexCacheKey(root, binaryPath);
	const cached = mirrorIndexCache.get(key);
	if (cached !== undefined && cached.stamp === stamp) {
		cacheMirrorIndexEntry(key, cached);
		return cached.index;
	}
	const index = mirrorIndexFromStage(
		root,
		readMinSyncStage(binaryPath, stateDir, root, {
			stage: "parse",
			source_id: "autorag-parsed-mirror",
			output_root: join(parsedMirrorRoot(root), "files"),
		}),
	);
	const postStamp = computeStageStampSync(stateDir) ?? stamp;
	cacheMirrorIndexEntry(key, { rootKey, stamp: postStamp, index });
	return index;
}

export async function loadMirrorIndexAsync(
	root: string,
	options: { readonly minSyncBinaryPath?: string } = {},
): Promise<ParsedMirrorIndex> {
	const stateDir = join(parsedMirrorRoot(root), "stage");
	const stamp = await computeStageStampAsync(stateDir);
	if (stamp === undefined) return emptyMirrorIndex();
	const binaryPath =
		options.minSyncBinaryPath ??
		lookupMinSyncInPath(process.env) ??
		join(root, ".autorag", "bin", executableName(process.platform));
	if (!existsSync(binaryPath)) throw minSyncBinaryMissingError();
	const { rootKey, key } = mirrorIndexCacheKey(root, binaryPath);
	const cached = mirrorIndexCache.get(key);
	if (cached !== undefined && cached.stamp === stamp) {
		cacheMirrorIndexEntry(key, cached);
		return cached.index;
	}
	const inFlightKey = `${key}\0${stamp}`;
	const existing = inFlightMirrorIndexLoads.get(inFlightKey);
	if (existing !== undefined) return existing;
	const loadPromise = readMinSyncStageAsync(binaryPath, stateDir, root, {
		stage: "parse",
		source_id: "autorag-parsed-mirror",
		output_root: join(parsedMirrorRoot(root), "files"),
	}).then(async (report) => {
		const index = mirrorIndexFromStage(root, report);
		const postStamp = (await computeStageStampAsync(stateDir)) ?? stamp;
		cacheMirrorIndexEntry(key, { rootKey, stamp: postStamp, index });
		return index;
	});
	inFlightMirrorIndexLoads.set(inFlightKey, loadPromise);
	try {
		return await loadPromise;
	} finally {
		if (inFlightMirrorIndexLoads.get(inFlightKey) === loadPromise) {
			inFlightMirrorIndexLoads.delete(inFlightKey);
		}
	}
}

export function mirrorSourceMetadata(
	version: string | null,
): Omit<ParsedMirrorEntry, "outputPath" | "updatedAt"> | undefined {
	if (version === null) return undefined;
	try {
		const parsed = mirrorSourceSchema.safeParse(JSON.parse(version));
		return parsed.success ? parsed.data : undefined;
	} catch {
		return undefined;
	}
}

export function mirrorIndexFromStage(root: string, report: MinSyncStageInspectReport): ParsedMirrorIndex {
	const entries: Record<string, ParsedMirrorEntry> = {};
	const skipped: Record<string, ParsedMirrorSkipEntry> = {};
	for (const item of report.items) {
		const source = mirrorSourceMetadata(item.version);
		if (source === undefined || mirrorStageKey(source.virtualPath) !== item.key) continue;
		entries[source.virtualPath] = {
			...source,
			outputPath: join(parsedMirrorRoot(root), "files", item.output.path),
			updatedAt: item.updated_at,
			parserFingerprint: item.fingerprint,
		};
	}
	for (const item of report.skipped) {
		const source = mirrorSourceMetadata(item.version);
		if (source === undefined || mirrorStageKey(source.virtualPath) !== item.key || !isSkipReason(item.reason))
			continue;
		skipped[source.virtualPath] = { ...source, reason: item.reason, parserFingerprint: item.fingerprint };
	}
	for (const item of report.failed) {
		if (!item.deferred || !isSkipReason(item.error)) continue;
		const source = mirrorSourceMetadata(item.version);
		if (source === undefined || mirrorStageKey(source.virtualPath) !== item.key) continue;
		skipped[source.virtualPath] = { ...source, reason: item.error };
	}
	const known = report.known.flatMap((item) => {
		const source = mirrorSourceMetadata(item.version);
		return source !== undefined && mirrorStageKey(source.virtualPath) === item.key ? [source.virtualPath] : [];
	});
	return { version: 1, entries, skipped, known };
}

function isSkipReason(value: string): value is ParsedMirrorSkipReason {
	return (
		value === "duplicate-excluded" ||
		value === "user-excluded" ||
		value === "parser-skipped" ||
		value === "parser-failed" ||
		value === "source-unreadable" ||
		value === "needs-ocr"
	);
}
