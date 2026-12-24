import { existsSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { MINSYNC_SUBDIR } from "../minsync/paths.ts";
import type { HtMemDocMetadataEntry, HtMemLanceDbInfo } from "./types.ts";

export const HTMEM_DOC_METADATA_FILE = "doc_metadata.json";

interface CachedMetadata {
	readonly mtimeMs: number;
	readonly entries: Readonly<Record<string, HtMemDocMetadataEntry>>;
}

const metadataCache = new Map<string, CachedMetadata>();

export function normalizeHtMemBackboneId(modelId: string): string {
	const trimmed = modelId.trim();
	for (const prefix of ["native-multimodal:", "native:"]) {
		if (trimmed.startsWith(prefix)) {
			return trimmed.slice(prefix.length).trim();
		}
	}
	return trimmed;
}

export function inspectMinSyncLanceDb(workspacePath: string): HtMemLanceDbInfo {
	const minSyncRoot = join(workspacePath, MINSYNC_SUBDIR);
	const minSyncDir = join(minSyncRoot, ".minsync");
	const storeDir = join(minSyncDir, "store");
	const documentsTableDir = join(storeDir, "documents.lance");
	const identityPath = join(minSyncDir, "autorag-embedding-identity.json");
	const configPath = join(minSyncDir, "config.toml");

	if (!existsSync(documentsTableDir)) {
		return {
			ok: false,
			minSyncDir,
			storeDir,
			documentsTableDir,
			reason: `MinSync LanceDB table not found at ${documentsTableDir}. Run 'autorag refresh' first.`,
		};
	}

	let modelId: string | undefined;
	let dimension: number | undefined;
	let queryPrefix: string | undefined;

	if (existsSync(identityPath)) {
		try {
			const parsed = JSON.parse(readFileSync(identityPath, "utf8")) as Record<string, unknown>;
			if (typeof parsed.model === "string" && parsed.model.trim().length > 0) {
				modelId = normalizeHtMemBackboneId(parsed.model);
			}
			if (typeof parsed.dimension === "number" && Number.isFinite(parsed.dimension)) {
				dimension = parsed.dimension;
			}
			if (typeof parsed.queryPrefix === "string") {
				queryPrefix = parsed.queryPrefix;
			}
		} catch {}
	}

	return {
		ok: true,
		minSyncDir,
		storeDir,
		documentsTableDir,
		...(existsSync(identityPath) ? { identityPath } : {}),
		...(existsSync(configPath) ? { configPath } : {}),
		...(modelId !== undefined ? { modelId } : {}),
		...(dimension !== undefined ? { dimension } : {}),
		...(queryPrefix !== undefined ? { queryPrefix } : {}),
	};
}

export function loadHtMemDocMetadata(bundlePath: string): Readonly<Record<string, HtMemDocMetadataEntry>> | undefined {
	const metaPath = join(bundlePath, HTMEM_DOC_METADATA_FILE);
	if (!existsSync(metaPath)) return undefined;
	try {
		const mtimeMs = statSync(metaPath).mtimeMs;
		const cached = metadataCache.get(metaPath);
		if (cached !== undefined && cached.mtimeMs === mtimeMs) {
			return cached.entries;
		}
		const raw = JSON.parse(readFileSync(metaPath, "utf8")) as Record<string, HtMemDocMetadataEntry>;
		if (typeof raw !== "object" || raw === null) return undefined;
		metadataCache.set(metaPath, { mtimeMs, entries: raw });
		return raw;
	} catch {
		return undefined;
	}
}
