import { copyFileSync, existsSync, mkdirSync, statSync, utimesSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { lookupMinSyncInPath } from "../../src/minsync/binary.ts";
import { MinSyncStageSession } from "../../src/minsync/stage.ts";
import { mirrorStageKey, type ParsedMirrorEntry, type ParsedMirrorIndex } from "../../src/mirror/index-store.ts";
import { parsedMirrorRoot, parsedOutputPath } from "../../src/mirror/paths.ts";
import { parserOptionsFingerprint } from "../../src/mirror/sync.ts";

/** Seed through the engine contract, not by manufacturing its private state files. */
function asIndexedFromDisk(entry: ParsedMirrorEntry): ParsedMirrorEntry {
	if (!existsSync(entry.sourcePath)) return entry;
	const indexedAt = new Date(Math.floor(entry.sourceMtimeNs / 1_000_000));
	utimesSync(entry.sourcePath, indexedAt, indexedAt);
	const info = statSync(entry.sourcePath, { bigint: true });
	return { ...entry, sourceMtimeNs: Number(info.mtimeNs), sourceSizeBytes: Number(info.size) };
}

export async function seedMinSyncStage(root: string, index: ParsedMirrorIndex): Promise<void> {
	const binary = lookupMinSyncInPath(process.env);
	if (binary === undefined) throw new Error("test MinSync executable is missing");
	const entries = Object.values(index.entries).map(asIndexedFromDisk);
	const byKey = new Map(entries.map((entry) => [mirrorStageKey(entry.virtualPath), entry]));
	const items = entries.map((entry) => {
		const { outputPath: _output, updatedAt: _updated, parserFingerprint: _fingerprint, ...source } = entry;
		return { key: mirrorStageKey(entry.virtualPath), version: JSON.stringify(source) };
	});
	const session = new MinSyncStageSession(binary, join(parsedMirrorRoot(root), "stage"), root);
	try {
		const plan = await session.open({
			stage: "parse",
			source_id: "autorag-parsed-mirror",
			fingerprint: parserOptionsFingerprint(undefined),
			output_root: join(parsedMirrorRoot(root), "files"),
			items,
		});
		for (const decision of plan.decisions) {
			if (decision.action === "delete") {
				await session.delete(decision.key);
				continue;
			}
			if (decision.action !== "process" && decision.action !== "retry") continue;
			const entry = byKey.get(decision.key)!;
			const outputPath = parsedOutputPath(root, entry.virtualPath);
			mkdirSync(dirname(outputPath), { recursive: true });
			if (outputPath !== entry.outputPath) copyFileSync(entry.outputPath, outputPath);
			await session.commit(decision.key, decision.version!, { path: basename(outputPath) });
		}
		await session.finish();
	} finally {
		await session.close();
	}
}
