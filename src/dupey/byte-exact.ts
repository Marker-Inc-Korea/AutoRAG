import { createHash } from "node:crypto";
import { createReadStream, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";

export interface ByteExactCandidate {
	readonly sourcePath: string;
	readonly sizeBytes: number;
	readonly mtimeMs: number;
}

export interface ExactDuplicateRecord {
	readonly duplicatePath: string;
	readonly keeperPath: string;
	readonly byteHash?: string;
}

export interface ByteExactDedupResult {
	readonly excluded: ReadonlySet<string>;
	readonly records: readonly ExactDuplicateRecord[];
}

interface PersistedExactDuplicates {
	readonly version: 1;
	readonly entries: readonly ExactDuplicateRecord[];
}

const EXACT_DUPLICATES_FILENAME = "exact-duplicates.json";

export function exactDuplicatesPath(workspaceRoot: string): string {
	return join(resolve(workspaceRoot), ".autorag", "parsed", EXACT_DUPLICATES_FILENAME);
}

export function loadExactDuplicateMap(workspaceRoot: string): readonly ExactDuplicateRecord[] {
	const path = exactDuplicatesPath(workspaceRoot);
	if (!existsSync(path)) return [];
	try {
		const parsed = JSON.parse(readFileSync(path, "utf8")) as Partial<PersistedExactDuplicates>;
		if (!Array.isArray(parsed.entries)) return [];
		return parsed.entries.filter(
			(entry): entry is ExactDuplicateRecord =>
				typeof entry === "object" &&
				entry !== null &&
				typeof entry.duplicatePath === "string" &&
				typeof entry.keeperPath === "string" &&
				entry.duplicatePath.length > 0 &&
				entry.keeperPath.length > 0,
		);
	} catch {
		return [];
	}
}

export function saveExactDuplicateMap(workspaceRoot: string, records: readonly ExactDuplicateRecord[]): void {
	const path = exactDuplicatesPath(workspaceRoot);
	mkdirSync(dirname(path), { recursive: true });
	const payload: PersistedExactDuplicates = { version: 1, entries: records };
	writeFileSync(path, JSON.stringify(payload), "utf8");
}

function hashFileSha256(path: string): Promise<string | null> {
	return new Promise((resolveHash) => {
		const hash = createHash("sha256");
		const stream = createReadStream(path);
		stream.on("data", (chunk) => hash.update(chunk));
		stream.on("error", () => resolveHash(null));
		stream.on("end", () => resolveHash(hash.digest("hex")));
	});
}

export function canonicalTextSha256(markdown: string): string | null {
	const normalized = markdown.replace(/\r\n?/gu, "\n").trim();
	if (normalized.length === 0) return null;
	return createHash("sha256").update(normalized, "utf8").digest("hex");
}

export async function findByteExactDuplicates(
	candidates: readonly ByteExactCandidate[],
): Promise<ByteExactDedupResult> {
	const bySize = new Map<number, ByteExactCandidate[]>();
	const seenPaths = new Set<string>();
	for (const candidate of candidates) {
		if (seenPaths.has(candidate.sourcePath)) continue;
		seenPaths.add(candidate.sourcePath);
		const group = bySize.get(candidate.sizeBytes);
		if (group === undefined) bySize.set(candidate.sizeBytes, [candidate]);
		else group.push(candidate);
	}
	const excluded = new Set<string>();
	const records: ExactDuplicateRecord[] = [];
	for (const group of bySize.values()) {
		if (group.length < 2) continue;
		const hashed = await Promise.all(
			group.map(async (item) => ({ item, hash: await hashFileSha256(item.sourcePath) })),
		);
		const byHash = new Map<string, ByteExactCandidate[]>();
		for (const { item, hash } of hashed) {
			if (hash === null) continue;
			const bucket = byHash.get(hash);
			if (bucket === undefined) byHash.set(hash, [item]);
			else bucket.push(item);
		}
		for (const [byteHash, bucket] of byHash) {
			if (bucket.length < 2) continue;
			const sorted = [...bucket].sort((a, b) => b.mtimeMs - a.mtimeMs || a.sourcePath.localeCompare(b.sourcePath));
			const keeper = sorted[0];
			if (keeper === undefined) continue;
			for (const dup of sorted.slice(1)) {
				excluded.add(dup.sourcePath);
				records.push({ duplicatePath: dup.sourcePath, keeperPath: keeper.sourcePath, byteHash });
			}
		}
	}
	return { excluded, records };
}
