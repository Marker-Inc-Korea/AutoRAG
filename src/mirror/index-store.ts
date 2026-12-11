import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { z } from "zod";
import { lookupMinSyncInPath } from "../minsync/binary.ts";
import { minSyncBinaryMissingError } from "../minsync/errors.ts";
import { executableName } from "../minsync/installer.ts";
import { type MinSyncStageInspectReport, MinSyncStageSession, readMinSyncStage } from "../minsync/stage.ts";
import { parsedMirrorRoot } from "./paths.ts";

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
	| "duplicate-excluded"
	| "user-excluded"
	| "parser-skipped"
	| "parser-failed"
	| "source-unreadable";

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
	const stage = mirrorStageReaderInput(root, options.minSyncBinaryPath);
	if (stage === undefined) return emptyMirrorIndex();
	return mirrorIndexFromStage(root, readMinSyncStage(stage.binaryPath, stage.stateDir, root, stage.input));
}

function mirrorStageReaderInput(root: string, minSyncBinaryPath?: string) {
	const stateDir = join(parsedMirrorRoot(root), "stage");
	if (!existsSync(stateDir)) return undefined;
	const binaryPath =
		minSyncBinaryPath ??
		lookupMinSyncInPath(process.env) ??
		join(root, ".autorag", "bin", executableName(process.platform));
	if (!existsSync(binaryPath)) throw minSyncBinaryMissingError();
	return {
		binaryPath,
		stateDir,
		input: { stage: "parse", source_id: "autorag-parsed-mirror", output_root: join(parsedMirrorRoot(root), "files") },
	};
}

export type ReadMirrorIndex = (minSyncBinaryPath?: string) => Promise<ParsedMirrorIndex>;

export function createMirrorIndexReader(root: string, signal: AbortSignal) {
	let session: MinSyncStageSession | undefined;
	let sessionBinary: string | undefined;
	const read: ReadMirrorIndex = async (minSyncBinaryPath) => {
		signal.throwIfAborted();
		const stage = mirrorStageReaderInput(root, minSyncBinaryPath);
		if (stage === undefined) return emptyMirrorIndex();
		if (session !== undefined && sessionBinary !== stage.binaryPath) {
			await session.closeReader();
			session = undefined;
		}
		if (session === undefined) {
			session = new MinSyncStageSession(stage.binaryPath, stage.stateDir, root, signal);
			sessionBinary = stage.binaryPath;
		}
		try {
			return mirrorIndexFromStage(root, await session.inspectPersisted(stage.input));
		} catch (error) {
			await session.close();
			session = undefined;
			throw error;
		}
	};
	return { read, finish: () => session?.closeReader(), close: () => session?.close() };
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
		value === "source-unreadable"
	);
}
