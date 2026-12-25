import { existsSync, mkdirSync, readFileSync, realpathSync, renameSync, statSync, writeFileSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { type DupeyCliOptions, type DupeyScanResult, scanWorkspaceMirrorsWithDupey } from "./cli.ts";

export const VERSION_FAMILY_CACHE_VERSION = 2;

export type VersionFamilyRelation = "exact" | "near" | "contains";

export interface StoredVersionFamilyMember {
	readonly path: string;
	readonly relation: VersionFamilyRelation;
}

export interface StoredVersionFamily {
	readonly head: string;
	readonly members: readonly StoredVersionFamilyMember[];
	readonly entries?: readonly Record<string, unknown>[];
}

export interface StoredVersionFamiliesPayload {
	readonly version: typeof VERSION_FAMILY_CACHE_VERSION;
	readonly scannedAt: string;
	readonly locations: readonly string[];
	readonly families: readonly StoredVersionFamily[];
	readonly [key: string]: unknown;
}

export interface VersionFamilyMemberSummary {
	readonly path: string;
	readonly relation: "latest" | VersionFamilyRelation;
}

export interface VersionFamilyLookup {
	readonly path: string;
	readonly head: string;
	readonly isLatest: boolean;
	readonly relation: "latest" | VersionFamilyRelation;
	readonly familySize: number;
	readonly others: readonly VersionFamilyMemberSummary[];
	readonly editedAfterHead: boolean;
	readonly scannedAt?: string;
}

export type RefreshVersionFamiliesResult =
	| {
			readonly ok: true;
			readonly familyCount: number;
			readonly path: string;
	  }
	| {
			readonly ok: false;
			readonly reason: "binary-missing" | "scan-failed";
			readonly message: string;
	  };

const STALE_MTIME_TOLERANCE_MS = 1_000;
const MAX_OLDER_BASENAMES = 3;

export function workspaceVersionFamiliesPath(workspaceRoot: string): string {
	return join(resolve(workspaceRoot), ".autorag", "dupey", "version-families.json");
}

function clampRelation(value: unknown): VersionFamilyRelation {
	return value === "exact" || value === "contains" ? value : "near";
}

function normalizeLookupKey(filePath: string, platform: NodeJS.Platform = process.platform): string {
	let target = resolve(filePath);
	try {
		target = realpathSync(target);
	} catch {}
	const nfc = target.normalize("NFC");
	return platform === "darwin" || platform === "win32" ? nfc.toLowerCase() : nfc;
}

function isStoredPayload(value: unknown): value is StoredVersionFamiliesPayload {
	if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
	const candidate = value as Partial<StoredVersionFamiliesPayload>;
	return candidate.version === VERSION_FAMILY_CACHE_VERSION && Array.isArray(candidate.families);
}

export function convertDupeyScanToStoredFamilies(
	scan: DupeyScanResult,
	locations: readonly string[] = [],
): StoredVersionFamiliesPayload {
	const families: StoredVersionFamily[] = [];
	for (const family of scan.families) {
		const ranked = (family.pick as { readonly ranked?: readonly { readonly path?: unknown }[] } | undefined)?.ranked;
		const headCandidate = ranked?.[0]?.path ?? family.files[0];
		if (typeof headCandidate !== "string" || headCandidate.length === 0) continue;
		const head = resolve(headCandidate);
		const memberInfoByPath = new Map<string, { readonly relation?: unknown; readonly exact_hash?: unknown }>();
		for (const raw of family.members) {
			const p = raw.path;
			if (typeof p === "string" && p.length > 0) {
				memberInfoByPath.set(resolve(p), { relation: raw.relation, exact_hash: raw.exact_hash });
			}
		}
		const headHash = memberInfoByPath.get(head)?.exact_hash;
		const rawPaths =
			family.files.length > 0
				? family.files
				: family.members.flatMap((member) => (typeof member.path === "string" ? [member.path] : []));
		const seen = new Set<string>([normalizeLookupKey(head)]);
		const members: StoredVersionFamilyMember[] = [];
		for (const rawPath of rawPaths) {
			const resolved = resolve(rawPath);
			const key = normalizeLookupKey(resolved);
			if (seen.has(key)) continue;
			seen.add(key);
			const info = memberInfoByPath.get(resolved);
			const sameHash = typeof headHash === "string" && headHash.length > 0 && info?.exact_hash === headHash;
			const relation: VersionFamilyRelation = sameHash ? "exact" : clampRelation(info?.relation ?? family.relation);
			members.push({ path: resolved, relation });
		}
		if (members.length === 0) continue;
		families.push({ head, members });
	}
	return {
		version: VERSION_FAMILY_CACHE_VERSION,
		scannedAt: new Date().toISOString(),
		locations: locations.map((loc) => resolve(loc)),
		families,
	};
}

export function saveWorkspaceVersionFamilies(workspaceRoot: string, payload: StoredVersionFamiliesPayload): string {
	const targetPath = workspaceVersionFamiliesPath(workspaceRoot);
	mkdirSync(dirname(targetPath), { recursive: true });
	const tmpPath = `${targetPath}.${process.pid}.tmp`;
	writeFileSync(tmpPath, `${JSON.stringify(payload, null, 2)}\n`, "utf8");
	renameSync(tmpPath, targetPath);
	return targetPath;
}

export function readWorkspaceVersionFamilies(workspaceRoot: string): StoredVersionFamiliesPayload | null {
	const targetPath = workspaceVersionFamiliesPath(workspaceRoot);
	if (!existsSync(targetPath)) return null;
	try {
		const parsed: unknown = JSON.parse(readFileSync(targetPath, "utf8"));
		return isStoredPayload(parsed) ? parsed : null;
	} catch {
		return null;
	}
}

export async function refreshWorkspaceVersionFamilies(
	workspaceRoot: string,
	options: DupeyCliOptions & {
		readonly locations?: readonly string[];
		readonly minSyncBinaryPath?: string;
	} = {},
): Promise<RefreshVersionFamiliesResult> {
	try {
		const scan = await scanWorkspaceMirrorsWithDupey(workspaceRoot, options);
		const payload = convertDupeyScanToStoredFamilies(scan, options.locations);
		const savedPath = saveWorkspaceVersionFamilies(workspaceRoot, payload);
		return { ok: true, familyCount: payload.families.length, path: savedPath };
	} catch (error) {
		const message = error instanceof Error ? error.message : String(error);
		const missing = /ENOENT|Unable to run dupey|not found/i.test(message);
		return { ok: false, reason: missing ? "binary-missing" : "scan-failed", message };
	}
}

export function formatVersionBadge(lookup: VersionFamilyLookup): string {
	if (lookup.isLatest) {
		const exactSiblings = lookup.others.filter((item) => item.relation === "exact");
		const containsSiblings = lookup.others.filter((item) => item.relation === "contains");
		const olderSiblings = lookup.others.filter((item) => item.relation === "near");
		const formatList = (items: readonly VersionFamilyMemberSummary[]): string => {
			const names = items.slice(0, MAX_OLDER_BASENAMES).map((item) => basename(item.path));
			const overflow = items.length > MAX_OLDER_BASENAMES ? ` +${items.length - MAX_OLDER_BASENAMES} more` : "";
			return `${names.join(", ")}${overflow}`;
		};
		if (olderSiblings.length === 0 && containsSiblings.length === 0) {
			return ` [canonical copy of ${lookup.familySize} identical files; exact duplicate: ${formatList(exactSiblings)}]`;
		}
		if (olderSiblings.length === 0 && exactSiblings.length === 0) {
			return ` [related overlapping family (${lookup.familySize} files); sibling: ${formatList(containsSiblings)}]`;
		}
		const parts: string[] = [];
		if (olderSiblings.length > 0) parts.push(`older: ${formatList(olderSiblings)}`);
		if (containsSiblings.length > 0) parts.push(`overlapping: ${formatList(containsSiblings)}`);
		if (exactSiblings.length > 0) parts.push(`exact duplicate: ${formatList(exactSiblings)}`);
		return ` [latest of ${lookup.familySize} versions; ${parts.join("; ")}]`;
	}
	if (lookup.editedAfterHead) {
		return ` [version family (${lookup.familySize} versions) — cached latest: ${lookup.head}; current file modified more recently]`;
	}
	if (lookup.relation === "exact") {
		return ` [exact duplicate (identical content) — canonical copy: ${lookup.head} (${lookup.familySize} copies)]`;
	}
	if (lookup.relation === "contains") {
		return ` [related overlapping file (contains) — sibling: ${lookup.head} (${lookup.familySize} files)]`;
	}
	return ` [older version (${lookup.relation}) — newer latest candidate: ${lookup.head} (${lookup.familySize} versions)]`;
}

interface IndexedFamilyEntry {
	readonly family: StoredVersionFamily;
	readonly relation: "latest" | VersionFamilyRelation;
}

export class WorkspaceVersionFamilyCache {
	private readonly cachePath: string;
	private readonly platform: NodeJS.Platform;
	private cachedMtimeMs: number | null = null;
	private scannedAt: string | undefined;
	private byPath = new Map<string, IndexedFamilyEntry>();

	constructor(workspaceRoot: string, platform: NodeJS.Platform = process.platform) {
		this.cachePath = workspaceVersionFamiliesPath(workspaceRoot);
		this.platform = platform;
	}

	private reloadIfNeeded(): void {
		let mtimeMs: number;
		try {
			mtimeMs = statSync(this.cachePath).mtimeMs;
		} catch {
			if (this.cachedMtimeMs !== null) {
				this.cachedMtimeMs = null;
				this.scannedAt = undefined;
				this.byPath.clear();
			}
			return;
		}
		if (this.cachedMtimeMs === mtimeMs) return;
		this.cachedMtimeMs = mtimeMs;
		this.byPath.clear();
		this.scannedAt = undefined;
		try {
			const parsed: unknown = JSON.parse(readFileSync(this.cachePath, "utf8"));
			if (!isStoredPayload(parsed)) return;
			this.scannedAt = parsed.scannedAt;
			for (const family of parsed.families) {
				if (typeof family?.head !== "string" || family.head.length === 0 || !Array.isArray(family.members))
					continue;
				const headKey = normalizeLookupKey(family.head, this.platform);
				this.byPath.set(headKey, { family, relation: "latest" });
				for (const member of family.members) {
					if (typeof member?.path !== "string" || member.path.length === 0) continue;
					const key = normalizeLookupKey(member.path, this.platform);
					if (key === headKey) continue;
					this.byPath.set(key, { family, relation: clampRelation(member.relation) });
				}
			}
		} catch {}
	}

	lookup(filePath: string): VersionFamilyLookup | undefined {
		if (filePath.trim().length === 0) return undefined;
		this.reloadIfNeeded();
		if (this.byPath.size === 0) return undefined;
		const key = normalizeLookupKey(filePath, this.platform);
		const entry = this.byPath.get(key);
		if (entry === undefined) return undefined;

		const liveHead = existsSync(entry.family.head);
		if (!liveHead) return undefined;

		const headKey = normalizeLookupKey(entry.family.head, this.platform);
		const isLatest = key === headKey;
		const others: VersionFamilyMemberSummary[] = [];
		if (!isLatest) {
			others.push({ path: entry.family.head, relation: "latest" });
		}
		for (const member of entry.family.members) {
			const memberKey = normalizeLookupKey(member.path, this.platform);
			if (memberKey === key || memberKey === headKey) continue;
			if (!existsSync(member.path)) continue;
			others.push({ path: member.path, relation: clampRelation(member.relation) });
		}
		if (others.length === 0) return undefined;

		let editedAfterHead = false;
		if (!isLatest) {
			try {
				const currentMtime = statSync(filePath).mtimeMs;
				const headMtime = statSync(entry.family.head).mtimeMs;
				if (currentMtime > headMtime + STALE_MTIME_TOLERANCE_MS) {
					editedAfterHead = true;
				}
			} catch {}
		}

		return {
			path: resolve(filePath),
			head: entry.family.head,
			isLatest,
			relation: entry.relation,
			familySize: others.length + 1,
			others,
			editedAfterHead,
			...(this.scannedAt === undefined ? {} : { scannedAt: this.scannedAt }),
		};
	}

	formatBadge(filePath: string): string {
		const found = this.lookup(filePath);
		return found === undefined ? "" : formatVersionBadge(found);
	}
}

export function lookupVersionFamilyInPayload(
	payload: StoredVersionFamiliesPayload,
	filePath: string,
	platform: NodeJS.Platform = process.platform,
): VersionFamilyLookup | undefined {
	if (filePath.trim().length === 0 || payload.families.length === 0) return undefined;
	const targetKey = normalizeLookupKey(filePath, platform);
	for (const family of payload.families) {
		const headKey = normalizeLookupKey(family.head, platform);
		const matchedMember = family.members.find((member) => normalizeLookupKey(member.path, platform) === targetKey);
		if (targetKey !== headKey && matchedMember === undefined) continue;
		if (!existsSync(family.head)) return undefined;
		const isLatest = targetKey === headKey;
		const others: VersionFamilyMemberSummary[] = [];
		if (!isLatest) {
			others.push({ path: family.head, relation: "latest" });
		}
		for (const member of family.members) {
			const memberKey = normalizeLookupKey(member.path, platform);
			if (memberKey === targetKey || memberKey === headKey) continue;
			if (!existsSync(member.path)) continue;
			others.push({ path: member.path, relation: clampRelation(member.relation) });
		}
		if (others.length === 0) return undefined;
		let editedAfterHead = false;
		if (!isLatest) {
			try {
				const currentMtime = statSync(filePath).mtimeMs;
				const headMtime = statSync(family.head).mtimeMs;
				if (currentMtime > headMtime + STALE_MTIME_TOLERANCE_MS) editedAfterHead = true;
			} catch {}
		}
		return {
			path: resolve(filePath),
			head: family.head,
			isLatest,
			relation: isLatest ? "latest" : clampRelation(matchedMember?.relation),
			familySize: others.length + 1,
			others,
			editedAfterHead,
			...(payload.scannedAt ? { scannedAt: payload.scannedAt } : {}),
		};
	}
	return undefined;
}
