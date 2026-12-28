import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { loadMirrorIndex } from "../mirror/index-store.ts";
import { portableSpawnCommand } from "../process/portable-spawn.ts";
import { loadExactDuplicateMap } from "./byte-exact.ts";
import { DUPEY_MIN_VERSION, isSupportedDupeyVersion, parseDupeyVersion } from "./version.ts";

export interface DupeyScanFile {
	readonly path: string;
	readonly content_hash?: string;
	readonly [key: string]: unknown;
}

export interface DupeyScanEdge {
	readonly relation: string;
	readonly a: string;
	readonly b: string;
	readonly [key: string]: unknown;
}

export interface DupeyScanFamily {
	readonly id: number;
	readonly relation: string;
	readonly files: readonly string[];
	readonly members: readonly Record<string, unknown>[];
	readonly edges: readonly DupeyScanEdge[];
	readonly pick?: Record<string, unknown>;
	readonly [key: string]: unknown;
}

export interface DupeyScanResult {
	readonly dir: string;
	readonly threshold?: number;
	readonly contains_threshold?: number;
	readonly contains_min_jaccard?: number;
	readonly files: readonly DupeyScanFile[];
	readonly families: readonly DupeyScanFamily[];
	readonly errors: readonly Record<string, unknown>[];
	readonly [key: string]: unknown;
}

export interface DupeyCliOptions {
	readonly executable?: string;
	readonly cwd?: string;
	readonly timeoutMs?: number;
	readonly run?: (args: readonly string[]) => Promise<string>;
}

export interface DupeyFingerprint {
	readonly path: string;
	readonly format: string;
	readonly chars: number;
	readonly exact: string;
	readonly minhashWidth: number;
	readonly modified: string | null;
	readonly revision: string | null;
}

export class DupeyCliError extends Error {
	readonly timedOut: boolean;

	constructor(message: string, options?: { readonly timedOut?: boolean }) {
		super(message);
		this.name = "DupeyCliError";
		this.timedOut = options?.timedOut ?? false;
	}
}

const versionChecks = new Map<string, Promise<void>>();

function checkDupeyVersion(executable: string, options: DupeyCliOptions): Promise<void> {
	const cached = versionChecks.get(executable);
	if (cached !== undefined) return cached;
	const check = spawnDupey(executable, ["--version"], options).then((stdout) => {
		const version = parseDupeyVersion(stdout);
		if (version !== undefined && !isSupportedDupeyVersion(version)) {
			throw new DupeyCliError(
				`dupey ${version} at ${executable} is older than the ${DUPEY_MIN_VERSION} AutoRAG requires; run \`cargo install dupey\` to update it.`,
			);
		}
	});
	check.catch(() => versionChecks.delete(executable));
	versionChecks.set(executable, check);
	return check;
}

async function runDupey(args: readonly string[], options: DupeyCliOptions): Promise<string> {
	if (options.run) return options.run(args);
	const executable = options.executable ?? "dupey";
	await checkDupeyVersion(executable, options);
	return spawnDupey(executable, args, options);
}

export interface MirrorScanEntry {
	readonly sourcePath: string;
	readonly textPath: string | null;
	readonly mtimeNs?: number;
	readonly byteHash?: string;
}

export async function scanWithDupey(
	dir: string,
	options: DupeyCliOptions & { readonly excludeDirs?: readonly string[]; readonly imagesOnly?: boolean } = {},
): Promise<DupeyScanResult> {
	const absoluteDir = resolve(dir);
	const args = ["scan", absoluteDir, "--json"];
	if (options.imagesOnly === true) args.push("--images-only");
	for (const name of options.excludeDirs ?? []) args.push("--exclude-dir", name);
	const stdout = await runDupey(args, options);
	let parsed: unknown;
	try {
		parsed = JSON.parse(stdout);
	} catch {
		throw new DupeyCliError("dupey returned invalid JSON.");
	}
	if (!isScanResult(parsed)) throw new DupeyCliError("dupey returned an unsupported scan result.");
	return parsed;
}

export async function scanMirrorsWithDupey(
	dir: string,
	entries: readonly MirrorScanEntry[],
	options: DupeyCliOptions = {},
): Promise<DupeyScanResult> {
	const absoluteDir = resolve(dir);
	if (entries.length === 0) {
		return { dir: absoluteDir, files: [], families: [], errors: [] };
	}
	const manifestPath = join(tmpdir(), `autorag-dupey-mirrors-${process.pid}-${randomUUID()}.json`);
	const payload = {
		dir: absoluteDir,
		entries: entries.map((entry) => ({
			source_path: resolve(entry.sourcePath),
			text_path: entry.textPath === null ? null : resolve(entry.textPath),
			...(entry.mtimeNs === undefined ? {} : { mtime_ns: entry.mtimeNs }),
			...(entry.byteHash === undefined ? {} : { byte_hash: entry.byteHash }),
		})),
	};
	writeFileSync(manifestPath, JSON.stringify(payload), "utf8");
	try {
		const stdout = await runDupey(["scan-mirrors", manifestPath, "--json"], options);
		let parsed: unknown;
		try {
			parsed = JSON.parse(stdout);
		} catch {
			throw new DupeyCliError("dupey returned invalid JSON.");
		}
		if (!isScanResult(parsed)) throw new DupeyCliError("dupey returned an unsupported scan result.");
		return parsed;
	} finally {
		try {
			unlinkSync(manifestPath);
		} catch {}
	}
}

export async function scanWorkspaceMirrorsWithDupey(
	workspaceRoot: string,
	options: DupeyCliOptions & {
		readonly extraEntries?: readonly MirrorScanEntry[];
		readonly minSyncBinaryPath?: string;
	} = {},
): Promise<DupeyScanResult> {
	const absoluteRoot = resolve(workspaceRoot);
	const index = loadMirrorIndex(absoluteRoot, {
		...(options.minSyncBinaryPath === undefined ? {} : { minSyncBinaryPath: options.minSyncBinaryPath }),
	});
	const entries: MirrorScanEntry[] = [];
	const mirrorBySource = new Map<string, string>();
	const seenSources = new Set<string>();
	for (const entry of Object.values(index.entries)) {
		const sourcePath = resolve(entry.sourcePath);
		mirrorBySource.set(sourcePath, entry.outputPath);
		seenSources.add(sourcePath);
		entries.push({
			sourcePath,
			textPath: entry.outputPath,
			mtimeNs: entry.sourceMtimeNs,
		});
	}
	for (const dup of loadExactDuplicateMap(absoluteRoot)) {
		const duplicatePath = resolve(dup.duplicatePath);
		if (seenSources.has(duplicatePath)) continue;
		seenSources.add(duplicatePath);
		const keeperMirror = mirrorBySource.get(resolve(dup.keeperPath)) ?? null;
		entries.push({
			sourcePath: duplicatePath,
			textPath: keeperMirror,
			...(dup.byteHash === undefined ? {} : { byteHash: dup.byteHash }),
		});
	}
	for (const extra of options.extraEntries ?? []) {
		const sourcePath = resolve(extra.sourcePath);
		if (seenSources.has(sourcePath)) continue;
		seenSources.add(sourcePath);
		entries.push(extra);
	}
	return scanMirrorsWithDupey(absoluteRoot, entries, options);
}

export async function fingerprintWithDupey(path: string, options: DupeyCliOptions = {}): Promise<DupeyFingerprint> {
	const absolute = resolve(path);
	const stdout = await runDupey(["fingerprint", absolute], options);
	const fields = new Map<string, string>();
	for (const line of stdout.split(/\r?\n/)) {
		const tab = line.indexOf("\t");
		if (tab > 0) fields.set(line.slice(0, tab), line.slice(tab + 1).trim());
	}
	const exact = fields.get("exact");
	if (exact === undefined || exact.length === 0) {
		throw new DupeyCliError("dupey fingerprint returned no exact hash.");
	}
	const chars = Number.parseInt(fields.get("chars") ?? "", 10);
	const minhashWidth = Number.parseInt(fields.get("minhash_width") ?? "", 10);
	const nullable = (value: string | undefined): string | null =>
		value === undefined || value === "" || value === "-" ? null : value;
	return {
		path: fields.get("path") ?? absolute,
		format: fields.get("format") ?? "",
		chars: Number.isFinite(chars) ? chars : 0,
		exact,
		minhashWidth: Number.isFinite(minhashWidth) ? minhashWidth : 0,
		modified: nullable(fields.get("modified")),
		revision: nullable(fields.get("revision")),
	};
}

const NEAR_JACCARD = 0.9;
const CONTAINS_CONTAINMENT = 0.96;
const CONTAINS_MIN_JACCARD = 0.4;

export type DupeyRelation = "exact" | "near" | "contains" | "different";

const IMAGE_NEAR_SIMILARITY = 0.9;

export type DupeyCompareResult =
	| {
			readonly relation: DupeyRelation;
			readonly nearScore: number;
			readonly jaccard: number;
			readonly containmentAInB?: number;
			readonly containmentBInA?: number;
	  }
	| {
			readonly relation: DupeyRelation;
			readonly similarity: number;
			readonly hamming?: number;
	  }
	| { readonly relation: "unsupported" };

export async function compareWithDupey(
	a: string,
	b: string,
	options: DupeyCliOptions = {},
): Promise<DupeyCompareResult> {
	let stdout: string;
	try {
		stdout = await runDupey(["compare", resolve(a), resolve(b)], options);
	} catch (error) {
		if (
			error instanceof DupeyCliError &&
			(error.message.includes("unsupported format") ||
				error.message.includes("cannot compare an image with a document"))
		) {
			return { relation: "unsupported" };
		}
		throw error;
	}
	const fields = new Map<string, string>();
	for (const line of stdout.split(/\r?\n/)) {
		const tab = line.indexOf("\t");
		if (tab > 0) fields.set(line.slice(0, tab), line.slice(tab + 1).trim());
	}
	const similarity = parseScore(fields.get("similarity"));
	if (similarity !== undefined && !fields.has("near_score")) {
		const hamming = parseScore(fields.get("hamming"));
		let imageRelation: DupeyRelation = "different";
		if (fields.get("exact_equal") === "true") imageRelation = "exact";
		else if (similarity >= IMAGE_NEAR_SIMILARITY) imageRelation = "near";
		return { relation: imageRelation, similarity, ...(hamming !== undefined ? { hamming } : {}) };
	}
	const nearScore = parseScore(fields.get("near_score"));
	const jaccard = parseScore(fields.get("jaccard"));
	if (nearScore === undefined || jaccard === undefined) {
		throw new DupeyCliError("dupey returned an unsupported compare result.");
	}
	const containmentAInB = parseScore(fields.get("containment_a_in_b"));
	const containmentBInA = parseScore(fields.get("containment_b_in_a"));
	const containment = Math.max(containmentAInB ?? 0, containmentBInA ?? 0);
	let relation: DupeyRelation = "different";
	if (fields.get("exact_equal") === "true") relation = "exact";
	else if (jaccard >= NEAR_JACCARD) relation = "near";
	else if (containment >= CONTAINS_CONTAINMENT && jaccard >= CONTAINS_MIN_JACCARD) relation = "contains";
	return {
		relation,
		nearScore,
		jaccard,
		...(containmentAInB !== undefined ? { containmentAInB } : {}),
		...(containmentBInA !== undefined ? { containmentBInA } : {}),
	};
}

function parseScore(value: string | undefined): number | undefined {
	if (value === undefined) return undefined;
	const parsed = Number(value);
	return Number.isFinite(parsed) ? parsed : undefined;
}

function isScanResult(value: unknown): value is DupeyScanResult {
	if (value === null || typeof value !== "object") return false;
	const record = value as Record<string, unknown>;
	return Array.isArray(record.files) && Array.isArray(record.families) && Array.isArray(record.errors);
}

function spawnDupey(executable: string, args: readonly string[], options: DupeyCliOptions): Promise<string> {
	return new Promise((resolveOutput, reject) => {
		const portable = portableSpawnCommand(executable, args);
		const child = spawn(portable.command, [...portable.args], {
			cwd: options.cwd,
			stdio: ["ignore", "pipe", "pipe"],
			windowsHide: true,
		});
		const stdoutChunks: Buffer[] = [];
		const stderrChunks: Buffer[] = [];
		let settled = false;
		const timeout =
			options.timeoutMs !== undefined && options.timeoutMs > 0
				? setTimeout(() => {
						child.kill("SIGTERM");
						if (!settled) {
							settled = true;
							reject(new DupeyCliError("dupey timed out.", { timedOut: true }));
						}
					}, options.timeoutMs)
				: undefined;
		child.stdout.on("data", (chunk: Buffer) => stdoutChunks.push(chunk));
		child.stderr.on("data", (chunk: Buffer) => stderrChunks.push(chunk));
		child.once("error", (error) => {
			if (timeout !== undefined) clearTimeout(timeout);
			if (!settled) {
				settled = true;
				reject(new DupeyCliError(`Unable to run dupey: ${error.message}`));
			}
		});
		child.once("close", (code) => {
			if (timeout !== undefined) clearTimeout(timeout);
			if (settled) return;
			settled = true;
			const stdout = Buffer.concat(stdoutChunks).toString("utf8");
			const stderr = Buffer.concat(stderrChunks).toString("utf8");
			if (code !== 0) {
				reject(
					new DupeyCliError(
						`dupey failed with exit code ${code ?? "unknown"}${stderr.trim() ? `: ${stderr.trim()}` : ""}`,
					),
				);
				return;
			}
			resolveOutput(stdout);
		});
	});
}
