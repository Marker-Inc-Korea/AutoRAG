import { existsSync, readFileSync } from "node:fs";
import { extname, join } from "node:path";
import type { ExactDuplicateFingerprint } from "../dupey/filter.ts";
import { writeFileAtomic } from "./atomic-write.ts";

export const CLOUD_FINGERPRINTS_FILE = "cloud-fingerprints.json";

export interface CloudFingerprint {
	readonly sourceVersion: string;
	readonly exact: string;
	readonly modified: string | null;
	readonly revision: string | null;
}

export interface CloudFingerprintStore {
	readonly version: 2;
	readonly entries: Readonly<Record<string, CloudFingerprint>>;
}

export function cloudFingerprintStorePath(root: string): string {
	return join(root, ".autorag", CLOUD_FINGERPRINTS_FILE);
}

export function emptyCloudFingerprints(): CloudFingerprintStore {
	return { version: 2, entries: {} };
}

function readCloudFingerprint(sourcePath: string, value: unknown, storeVersion: unknown): CloudFingerprint | undefined {
	if (typeof value !== "object" || value === null) return undefined;
	const record = value as Record<string, unknown>;
	const { sourceVersion, exact, modified, revision } = record;
	if (
		typeof sourceVersion !== "string" ||
		typeof exact !== "string" ||
		(modified !== null && typeof modified !== "string") ||
		(revision !== null && typeof revision !== "string")
	) {
		return undefined;
	}
	if (storeVersion !== 2 && (record.chars === 0 || extname(sourcePath).toLowerCase() === ".hwp")) return undefined;
	return { sourceVersion, exact, modified, revision };
}

export function loadCloudFingerprints(root: string): CloudFingerprintStore {
	const path = cloudFingerprintStorePath(root);
	if (!existsSync(path)) return emptyCloudFingerprints();
	try {
		const parsed: unknown = JSON.parse(readFileSync(path, "utf8"));
		if (typeof parsed !== "object" || parsed === null || !("entries" in parsed)) return emptyCloudFingerprints();
		const { entries } = parsed;
		if (typeof entries !== "object" || entries === null) return emptyCloudFingerprints();
		const storeVersion = "version" in parsed ? parsed.version : undefined;
		const valid: Record<string, CloudFingerprint> = {};
		for (const [sourcePath, value] of Object.entries(entries)) {
			const fingerprint = readCloudFingerprint(sourcePath, value, storeVersion);
			if (fingerprint !== undefined) valid[sourcePath] = fingerprint;
		}
		return { version: 2, entries: valid };
	} catch {
		return emptyCloudFingerprints();
	}
}

export function saveCloudFingerprints(root: string, entries: Readonly<Record<string, CloudFingerprint>>): void {
	writeFileAtomic(cloudFingerprintStorePath(root), `${JSON.stringify({ version: 2, entries }, null, 2)}\n`);
}

export function cloudFingerprintExclusions(
	store: CloudFingerprintStore,
): ReadonlyMap<string, ExactDuplicateFingerprint> {
	const map = new Map<string, ExactDuplicateFingerprint>();
	for (const [sourcePath, fingerprint] of Object.entries(store.entries)) {
		map.set(sourcePath, { exact: fingerprint.exact, modified: fingerprint.modified });
	}
	return map;
}
