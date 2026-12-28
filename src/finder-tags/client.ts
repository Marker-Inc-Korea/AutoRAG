import { spawn } from "node:child_process";
import { lstat as fsLstat } from "node:fs/promises";
import { basename, isAbsolute, resolve } from "node:path";
import { buildTagPredicate, isValidTagName, mergeFinderTags, parseFinderTag, validateFinderTagColor } from "./codec.ts";
import {
	type FinderTagColor,
	type FinderTagRunner,
	type FinderTagsAssignRequest,
	type FinderTagsAssignResult,
	type FinderTagsClientOptions,
	type FinderTagsListRequest,
	type FinderTagsListResult,
	type FinderTagsProvider,
	type FinderTagsSearchRequest,
	type FinderTagsSearchResult,
	type FinderTagsUnavailable,
	MAX_PATHS_PER_CALL,
	MAX_SEARCH_RESULTS,
} from "./types.ts";

export const FINDER_TAGS_XATTR = "com.apple.metadata:_kMDItemUserTags";
export const FINDER_TAGS_CONCURRENCY = 4;
export const XATTR_EXECUTABLE = "/usr/bin/xattr";
export const PLUTIL_EXECUTABLE = "/usr/bin/plutil";
export const MDFIND_EXECUTABLE = "/usr/bin/mdfind";

export type FinderTagLstat = (path: string) => Promise<{ isSymbolicLink(): boolean; isDirectory?(): boolean }>;

export interface FinderTagsClientRuntimeOptions extends FinderTagsClientOptions {
	lstat?: FinderTagLstat;
}

type StoredTagsRead = { ok: true; tags: unknown } | { ok: false; reason: string };

export class FinderTagsClient implements FinderTagsProvider {
	private readonly platform: NodeJS.Platform;
	private readonly runner: FinderTagRunner;
	private readonly lstat: FinderTagLstat;

	constructor(options: FinderTagsClientRuntimeOptions = {}) {
		this.platform = options.platform ?? process.platform;
		this.runner = options.runner ?? spawnFinderTagRunner;
		this.lstat = options.lstat ?? fsLstat;
	}

	async listTags(request: FinderTagsListRequest = {}): Promise<FinderTagsListResult> {
		const unavailable = this.unavailable();
		if (unavailable) return unavailable;
		const scope = await normalizeScope(request.scope, this.lstat);
		const paths = await this.mdfind('kMDItemUserTags == "*"', scope);
		const stored = await mapWithConcurrency(paths, FINDER_TAGS_CONCURRENCY, (path) =>
			this.readStoredTags(path).catch(
				(error: unknown): StoredTagsRead => ({ ok: false, reason: errorMessage(error) }),
			),
		);
		const entries = new Map<string, { name: string; paths: Set<string>; colors: Set<FinderTagColor> }>();
		const failed: { path: string; reason: string }[] = [];
		paths.forEach((path, index) => {
			const read = stored[index];
			if (!read.ok || !Array.isArray(read.tags)) {
				failed.push({ path, reason: read.ok ? "Expected a Finder tag array" : read.reason });
				return;
			}
			for (const raw of read.tags) {
				if (typeof raw !== "string") continue;
				let parsed: ReturnType<typeof parseFinderTag>;
				try {
					parsed = parseFinderTag(raw);
				} catch {
					continue;
				}
				const key = foldName(parsed.name);
				let entry = entries.get(key);
				if (!entry) {
					entry = { name: parsed.name, paths: new Set(), colors: new Set() };
					entries.set(key, entry);
				}
				entry.paths.add(path);
				if (parsed.color !== null) entry.colors.add(parsed.color);
			}
		});
		const first = failed[0];
		if (first && failed.length === paths.length) throw new Error(`${first.path}: ${first.reason}`);
		return {
			status: "ok",
			failed,
			colorSource: "file-suffix",
			tags: Array.from(entries.values(), (entry) => ({
				name: entry.name,
				count: entry.paths.size,
				colors: Array.from(entry.colors).sort((a, b) => a - b),
			})),
		};
	}

	async searchTags(request: FinderTagsSearchRequest): Promise<FinderTagsSearchResult> {
		const unavailable = this.unavailable();
		if (unavailable) return unavailable;
		const predicate = buildTagPredicate(request.tags, request.match ?? "any");
		const kind = request.kind;
		if (kind !== undefined && kind !== "files" && kind !== "folders") throw new TypeError("Invalid Finder tag kind");
		const filename = request.filename;
		if (filename !== undefined && typeof filename !== "string") throw new TypeError("Invalid filename filter");
		const maxResults = request.maxResults ?? MAX_SEARCH_RESULTS;
		if (!Number.isInteger(maxResults) || maxResults < 1 || maxResults > MAX_SEARCH_RESULTS) {
			throw new TypeError(`maxResults must be an integer from 1 to ${MAX_SEARCH_RESULTS}`);
		}
		const scope = await normalizeScope(request.scope, this.lstat);
		const query = kind === undefined ? predicate : `${predicate} && ${kindClause(kind)}`;
		const found = await this.mdfind(query, scope);
		const needle = filename === undefined ? undefined : foldName(filename);
		const matches = needle === undefined ? found : found.filter((path) => foldName(basename(path)).includes(needle));
		return {
			status: "ok",
			paths: matches.slice(0, maxResults),
			truncated: matches.length > maxResults,
		};
	}

	async assignTags(request: FinderTagsAssignRequest): Promise<FinderTagsAssignResult> {
		const unavailable = this.unavailable();
		if (unavailable) return unavailable;
		const { paths, tags, color } = request;
		validateFinderTagColor(color);
		if (!Array.isArray(paths) || paths.length === 0) throw new TypeError("Expected at least one path");
		if (paths.length > MAX_PATHS_PER_CALL) {
			throw new TypeError(`At most ${MAX_PATHS_PER_CALL} paths are allowed per call`);
		}
		if (!Array.isArray(tags) || tags.length === 0) throw new TypeError("Expected at least one tag");
		for (const tag of tags) {
			if (!isValidTagName(tag)) throw new TypeError("Invalid Finder tag name");
		}
		const ok: string[] = [];
		const unchanged: string[] = [];
		const failed: { path: string; reason: string }[] = [];
		const targets: string[] = [];
		const seen = new Set<string>();
		const rejected = new Set<string>();
		for (const raw of paths) {
			if (typeof raw === "string" && raw.split("/").includes("..")) {
				if (!rejected.has(raw)) {
					rejected.add(raw);
					failed.push({ path: raw, reason: `Refusing path with parent traversal (..): ${raw}` });
				}
				continue;
			}
			if (typeof raw !== "string" || raw.length === 0 || raw.includes("\0") || !isAbsolute(raw)) {
				const label = String(raw);
				if (!rejected.has(label)) {
					rejected.add(label);
					failed.push({ path: label, reason: `Expected an absolute path: ${label}` });
				}
				continue;
			}
			const path = resolve(raw);
			if (seen.has(path)) continue;
			seen.add(path);
			targets.push(path);
		}
		const outcomes = await mapWithConcurrency(targets, FINDER_TAGS_CONCURRENCY, (path) =>
			this.assignOne(path, tags, color),
		);
		targets.forEach((path, index) => {
			const outcome = outcomes[index];
			if (outcome === undefined) return;
			if (outcome.status === "ok") ok.push(path);
			else if (outcome.status === "unchanged") unchanged.push(path);
			else failed.push({ path, reason: outcome.reason });
		});
		return { status: "ok", ok, unchanged, failed };
	}

	private unavailable(): FinderTagsUnavailable | undefined {
		return this.platform === "darwin" ? undefined : { status: "unavailable", platform: this.platform };
	}

	private async assignOne(
		path: string,
		tags: readonly string[],
		color?: FinderTagColor,
	): Promise<{ status: "ok" } | { status: "unchanged" } | { status: "failed"; reason: string }> {
		try {
			const stats = await this.lstat(path);
			if (stats.isSymbolicLink()) return { status: "failed", reason: `Refusing to tag symbolic link: ${path}` };
			const read = await this.readStoredTags(path);
			if (!read.ok) return { status: "failed", reason: read.reason };
			let merged: { tags: string[]; changed: boolean };
			try {
				merged = mergeFinderTags(read.tags, tags, color);
			} catch (error) {
				return { status: "failed", reason: `${path}: unreadable ${FINDER_TAGS_XATTR}: ${errorMessage(error)}` };
			}
			if (!merged.changed) return { status: "unchanged" };
			const reason = await this.writeStoredTags(path, merged.tags);
			return reason === undefined ? { status: "ok" } : { status: "failed", reason };
		} catch (error) {
			return { status: "failed", reason: errorMessage(error) };
		}
	}

	private async readStoredTags(path: string): Promise<StoredTagsRead> {
		const read = await this.runner(XATTR_EXECUTABLE, ["-p", "-x", FINDER_TAGS_XATTR, path]);
		if (read.exitCode !== 0) {
			const names = await this.runner(XATTR_EXECUTABLE, [path]);
			if (names.exitCode === 0 && !decodeText(names.stdout).split("\n").includes(FINDER_TAGS_XATTR)) {
				return { ok: true, tags: [] };
			}
			return { ok: false, reason: commandFailure(XATTR_EXECUTABLE, read) };
		}
		const bytes = hexToBytes(decodeText(read.stdout));
		if (bytes === undefined) return { ok: false, reason: `${path}: ${FINDER_TAGS_XATTR} is not valid hex output` };
		const json = await this.runner(PLUTIL_EXECUTABLE, ["-convert", "json", "-o", "-", "-"], bytes);
		if (json.exitCode !== 0) return { ok: false, reason: commandFailure(PLUTIL_EXECUTABLE, json) };
		try {
			return { ok: true, tags: JSON.parse(decodeText(json.stdout)) };
		} catch (error) {
			return { ok: false, reason: `${path}: ${FINDER_TAGS_XATTR} is not valid JSON: ${errorMessage(error)}` };
		}
	}

	private async writeStoredTags(path: string, tags: readonly string[]): Promise<string | undefined> {
		const encoded = await this.runner(
			PLUTIL_EXECUTABLE,
			["-convert", "binary1", "-o", "-", "-"],
			new TextEncoder().encode(JSON.stringify(tags)),
		);
		if (encoded.exitCode !== 0) return commandFailure(PLUTIL_EXECUTABLE, encoded);
		const written = await this.runner(XATTR_EXECUTABLE, [
			"-w",
			"-x",
			FINDER_TAGS_XATTR,
			bytesToHex(encoded.stdout),
			path,
		]);
		if (written.exitCode !== 0) return commandFailure(XATTR_EXECUTABLE, written);
		return undefined;
	}

	private async mdfind(query: string, scope: string | undefined): Promise<string[]> {
		const args = scope === undefined ? ["-0", query] : ["-0", "-onlyin", scope, query];
		const result = await this.runner(MDFIND_EXECUTABLE, args);
		if (result.exitCode !== 0) throw new Error(commandFailure(MDFIND_EXECUTABLE, result));
		return Array.from(
			new Set(
				decodeText(result.stdout)
					.split("\0")
					.filter((path) => path.length > 0),
			),
		);
	}
}

export function createFinderTagsClient(options: FinderTagsClientRuntimeOptions = {}): FinderTagsClient {
	return new FinderTagsClient(options);
}

export const spawnFinderTagRunner: FinderTagRunner = (executable, args, stdin) =>
	new Promise((resolvePromise) => {
		let child: ReturnType<typeof spawn>;
		try {
			child = spawn(executable, args, { stdio: ["pipe", "pipe", "pipe"], windowsHide: true });
		} catch (error) {
			resolvePromise({ stdout: new Uint8Array(), stderr: `${executable}: ${errorMessage(error)}`, exitCode: -1 });
			return;
		}
		const stdout: Buffer[] = [];
		const stderr: Buffer[] = [];
		child.stdout?.on("data", (chunk: Buffer) => stdout.push(chunk));
		child.stderr?.on("data", (chunk: Buffer) => stderr.push(chunk));
		child.stdin?.on("error", () => undefined);
		child.on("error", (error) => {
			resolvePromise({ stdout: new Uint8Array(), stderr: `${executable}: ${error.message}`, exitCode: -1 });
		});
		child.on("close", (code, signal) => {
			const err = Buffer.concat(stderr).toString("utf8");
			resolvePromise({
				stdout: new Uint8Array(Buffer.concat(stdout)),
				stderr: signal === null ? err : `${err}\nkilled by ${signal}`,
				exitCode: code ?? -1,
			});
		});
		child.stdin?.end(stdin === undefined ? undefined : Buffer.from(stdin));
	});

async function normalizeScope(scope: string | undefined, lstat: FinderTagLstat): Promise<string | undefined> {
	if (scope === undefined) return undefined;
	if (typeof scope !== "string" || scope.length === 0 || scope.includes("\0") || !isAbsolute(scope)) {
		throw new TypeError("scope must be an absolute directory path");
	}
	if (scope.split("/").includes("..")) throw new TypeError("Invalid parent traversal in scope");
	const path = resolve(scope);
	const stats = await lstat(path);
	if (typeof stats.isDirectory === "function" && !stats.isDirectory())
		throw new Error(`Expected a directory: ${path}`);
	return path;
}

function kindClause(kind: "files" | "folders"): string {
	return kind === "folders" ? 'kMDItemContentType == "public.folder"' : 'kMDItemContentType != "public.folder"';
}

function foldName(value: string): string {
	return value.normalize("NFC").toLowerCase();
}

function decodeText(bytes: Uint8Array): string {
	return new TextDecoder().decode(bytes);
}

function hexToBytes(text: string): Uint8Array | undefined {
	const hex = text.replace(/\s+/g, "");
	if (hex.length === 0 || hex.length % 2 !== 0 || !/^[0-9a-fA-F]+$/.test(hex)) return undefined;
	const bytes = new Uint8Array(hex.length / 2);
	for (let index = 0; index < bytes.length; index += 1) {
		bytes[index] = Number.parseInt(hex.slice(index * 2, index * 2 + 2), 16);
	}
	return bytes;
}

function bytesToHex(bytes: Uint8Array): string {
	return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function commandFailure(executable: string, result: { stderr: string; exitCode: number }): string {
	const stderr = result.stderr.trim();
	return `${executable} exited with code ${result.exitCode}${stderr.length > 0 ? `: ${stderr}` : ""}`;
}

function errorMessage(error: unknown): string {
	return error instanceof Error ? error.message : String(error);
}

async function mapWithConcurrency<T, R>(
	items: readonly T[],
	limit: number,
	task: (item: T) => Promise<R>,
): Promise<R[]> {
	const results = new Array<R>(items.length);
	let next = 0;
	const worker = async () => {
		while (next < items.length) {
			const index = next;
			next += 1;
			results[index] = await task(items[index] as T);
		}
	};
	await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
	return results;
}
