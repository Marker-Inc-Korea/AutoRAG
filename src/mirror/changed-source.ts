import { statSync } from "node:fs";
import { readFile, stat } from "node:fs/promises";
import { type CloudRoot, canonicalPath, isPathInside } from "../filesystem/cloud-placeholder.ts";
import { createDefaultParserRegistry, type DefaultParserRegistryOptions } from "../parser/defaults.ts";
import { ISOLATED_PARSER_NAMES, IsolatedParseRunner, workerParserOptions } from "../parser/isolated.ts";
import type { ParsedPages } from "../parser/pages.ts";
import type { ParserRegistry } from "../parser/registry.ts";
import { normalizeMarkdown } from "../parser/text.ts";
import type { ParseInput, ParseOutput, Parser } from "../parser/types.ts";
import { redactSecrets, secretRedactionEnabled } from "../privacy/index.ts";
import type { ParsedMirrorEntry } from "./index-store.ts";
import { DEFAULT_MAX_SOURCE_BYTES, effectiveParserOptions, parserOptionsFingerprint } from "./sync.ts";

/** Why a changed source was served from its mirror instead of the current file. */
export type ChangedSourceKeptReason =
	| "not-rereadable"
	| "parser-changed"
	| "visual-mirror"
	| "cloud-source"
	| "source-too-large"
	| "source-unreadable"
	| "parser-failed"
	| "source-changed";

export interface CurrentSourceText {
	readonly state: "current";
	readonly sourceVersion: string;
	readonly mtimeMs: number;
	readonly markdown: string;
	readonly lines: readonly string[];
	readonly pages?: ParsedPages;
}

export type CurrentSource =
	| { readonly state: "unchanged" }
	| { readonly state: "missing" }
	| CurrentSourceText
	| { readonly state: "kept"; readonly reason: ChangedSourceKeptReason; readonly error?: string };

export interface IndexedPassage {
	/** The passage as the index holds it. */
	readonly content: string;
	/** The mirror text the passage was cut from, when the caller has it. */
	readonly indexedText?: string;
}

export type RereadPassage =
	| {
			readonly outcome: "reread" | "unchanged";
			readonly content: string;
			/** 1-based parsed-markdown lines of `source`. */
			readonly startLine: number;
			readonly endLine: number;
			readonly source: CurrentSourceText;
	  }
	| { readonly outcome: "removed" }
	| {
			readonly outcome: "kept";
			readonly reason: ChangedSourceKeptReason | "unlocated";
			readonly error?: string;
	  };

export type IndexedSource = Pick<
	ParsedMirrorEntry,
	| "virtualPath"
	| "sourcePath"
	| "parserName"
	| "sourceMtimeNs"
	| "sourceSizeBytes"
	| "parserVersion"
	| "parserFingerprint"
>;

export interface ChangedSourceReader {
	/** Stat only: true when size or mtime differ from what the last refresh recorded. */
	changed(entry: IndexedSource): boolean;
	/** The text `refresh` would write for this source right now. Parses in memory; writes nothing. */
	current(entry: IndexedSource, signal?: AbortSignal): Promise<CurrentSource>;
	/** One indexed passage, relocated in the current text (content and parsed line range). */
	passage(entry: IndexedSource, passage: IndexedPassage, signal?: AbortSignal): Promise<RereadPassage>;
	/** Drops cached parses. */
	release(): void;
	/** Drops cached parses and stops the parse worker now. The worker also stops by itself once it is idle. */
	close(): Promise<void>;
}

export interface ChangedSourceReaderOptions {
	readonly parserOptions?: DefaultParserRegistryOptions;
	/** True when `visualParse` is configured, so the parse runs with the options refresh used. */
	readonly visualParseConfigured?: boolean;
	readonly registry?: ParserRegistry;
	readonly maxSourceBytes?: number;
	readonly cloudRoots?: () => Promise<readonly CloudRoot[]>;
}

const NS_PER_MS = 1_000_000;
const MAX_ALIGNMENT_CELLS = 4_000_000;

interface LineRange {
	readonly start: number;
	readonly end: number;
}

interface LineAnchor {
	readonly index: number;
	/** Offset and length of the passage line inside the (trimmed) indexed line, when it is only part of it. */
	readonly offset: number;
	readonly length: number;
	readonly partial: boolean;
}

function describeError(error: unknown): string {
	const message = error instanceof Error ? error.message : String(error);
	const cause = error instanceof Error && error.cause instanceof Error ? `: ${error.cause.message}` : "";
	return `${message}${cause}`;
}

function errorCode(error: unknown): string | undefined {
	return typeof error === "object" && error !== null && "code" in error && typeof error.code === "string"
		? error.code
		: undefined;
}

function alignMiddle(
	before: readonly string[],
	after: readonly string[],
	from: number,
	beforeTo: number,
	afterTo: number,
	aligned: Int32Array,
): void {
	const rows = beforeTo - from;
	const columns = afterTo - from;
	if (rows <= 0 || columns <= 0 || rows * columns > MAX_ALIGNMENT_CELLS) return;
	const width = columns + 1;
	const lengths = new Uint32Array((rows + 1) * width);
	for (let row = rows - 1; row >= 0; row--) {
		for (let column = columns - 1; column >= 0; column--) {
			lengths[row * width + column] =
				before[from + row] === after[from + column]
					? (lengths[(row + 1) * width + column + 1] ?? 0) + 1
					: Math.max(lengths[(row + 1) * width + column] ?? 0, lengths[row * width + column + 1] ?? 0);
		}
	}
	let row = 0;
	let column = 0;
	while (row < rows && column < columns) {
		if (before[from + row] === after[from + column]) {
			aligned[from + row] = from + column;
			row++;
			column++;
		} else if ((lengths[(row + 1) * width + column] ?? 0) >= (lengths[row * width + column + 1] ?? 0)) {
			row++;
		} else {
			column++;
		}
	}
}

/** For each line of `before`, the index of the same line in `after`, or -1. */
function alignLines(before: readonly string[], after: readonly string[]): Int32Array {
	const aligned = new Int32Array(before.length).fill(-1);
	const shorter = Math.min(before.length, after.length);
	let prefix = 0;
	while (prefix < shorter && before[prefix] === after[prefix]) {
		aligned[prefix] = prefix;
		prefix++;
	}
	let suffix = 0;
	while (suffix < shorter - prefix && before[before.length - 1 - suffix] === after[after.length - 1 - suffix]) {
		aligned[before.length - 1 - suffix] = after.length - 1 - suffix;
		suffix++;
	}
	alignMiddle(before, after, prefix, before.length - suffix, after.length - suffix, aligned);
	return aligned;
}

function remapRange(aligned: Int32Array, afterLength: number, range: LineRange): LineRange | undefined {
	if (range.start < 0 || range.end < range.start || range.end >= aligned.length) return undefined;
	let start = aligned[range.start] ?? -1;
	if (start < 0) {
		let previous = range.start - 1;
		while (previous >= 0 && (aligned[previous] ?? -1) < 0) previous--;
		start = previous < 0 ? 0 : (aligned[previous] ?? -1) + 1;
	}
	let end = aligned[range.end] ?? -1;
	if (end < 0) {
		let next = range.end + 1;
		while (next < aligned.length && (aligned[next] ?? -1) < 0) next++;
		end = next >= aligned.length ? afterLength - 1 : (aligned[next] ?? afterLength) - 1;
	}
	return end < start ? undefined : { start, end };
}

function anchorPassageLines(indexedKeys: readonly string[], passageKeys: readonly string[]): LineAnchor[] | undefined {
	const anchors: LineAnchor[] = [];
	let from = 0;
	for (const wanted of passageKeys) {
		let found: LineAnchor | undefined;
		for (let index = from; index < indexedKeys.length && found === undefined; index++) {
			if (indexedKeys[index] === wanted) found = { index, offset: 0, length: wanted.length, partial: false };
		}
		for (let index = from; index < indexedKeys.length && found === undefined; index++) {
			const offset = (indexedKeys[index] ?? "").indexOf(wanted);
			if (offset >= 0) found = { index, offset, length: wanted.length, partial: true };
		}
		if (found === undefined) return undefined;
		anchors.push(found);
		from = found.index + 1;
	}
	return anchors;
}

function anchoredRuns(indexedKeys: readonly string[], anchors: readonly LineAnchor[]): LineRange[] {
	const runs: LineRange[] = [];
	for (const { index } of anchors) {
		const last = runs[runs.length - 1];
		let contiguous = last !== undefined;
		for (let between = (last?.end ?? index) + 1; contiguous && between < index; between++) {
			if (indexedKeys[between] !== "") contiguous = false;
		}
		if (last !== undefined && contiguous)
			runs[runs.length - 1] = { start: last.start, end: Math.max(last.end, index) };
		else runs.push({ start: index, end: index });
	}
	return runs;
}

function withoutBlankEdges(lines: readonly string[], range: LineRange): LineRange | undefined {
	let start = range.start;
	let end = range.end;
	while (start <= end && lines[start] === "") start++;
	while (end >= start && lines[end] === "") end--;
	return end < start ? undefined : { start, end };
}

/** Where `offset` of `before` lands in `after`, keeping everything outside the edited middle fixed. */
function mapOffset(before: string, after: string, offset: number, edge: "start" | "end"): number {
	if (before === after) return offset;
	const shorter = Math.min(before.length, after.length);
	let prefix = 0;
	while (prefix < shorter && before[prefix] === after[prefix]) prefix++;
	let suffix = 0;
	while (suffix < shorter - prefix && before[before.length - 1 - suffix] === after[after.length - 1 - suffix])
		suffix++;
	if (offset <= prefix) return offset;
	if (offset >= before.length - suffix) return offset + (after.length - before.length);
	return edge === "start" ? prefix : after.length - suffix;
}

function findWholeLines(lines: readonly string[], wanted: readonly string[]): LineRange | undefined {
	let found: LineRange | undefined;
	for (let start = 0; start < lines.length; start++) {
		if (lines[start] !== wanted[0]) continue;
		let end = start;
		let matched = 1;
		for (let next = start + 1; matched < wanted.length && next < lines.length; next++) {
			if (lines[next] === "") continue;
			if (lines[next] !== wanted[matched]) break;
			matched++;
			end = next;
		}
		if (matched !== wanted.length) continue;
		if (found !== undefined) return undefined;
		found = { start, end };
	}
	return found;
}

type Relocated =
	| { readonly outcome: "reread" | "unchanged"; readonly content: string; readonly range: LineRange }
	| { readonly outcome: "removed" }
	| { readonly outcome: "unlocated" };

/**
 * Finds an indexed passage in the current text. Lines are aligned by `lineKey`, so a prefix that
 * only encodes position (a spreadsheet cell address) does not make every following line differ.
 */
function relocatePassage(
	passage: IndexedPassage,
	currentRaw: readonly string[],
	lineKey: (line: string) => string,
): Relocated {
	const passageLines = passage.content
		.split("\n")
		.map((line) => line.trim())
		.filter((line) => line.length > 0);
	if (passageLines.length === 0) return { outcome: "unlocated" };
	const current = currentRaw.map((line) => line.trim());
	const unmoved = findWholeLines(current, passageLines);
	if (unmoved !== undefined) return { outcome: "unchanged", content: passage.content, range: unmoved };

	const currentKeys = current.map(lineKey);
	const passageKeys = passageLines.map(lineKey);
	const indexedTrimmed = passage.indexedText?.split("\n").map((line) => line.trim());
	const indexedKeys = indexedTrimmed?.map(lineKey);
	const anchors = indexedKeys === undefined ? undefined : anchorPassageLines(indexedKeys, passageKeys);
	let ranges: LineRange[];
	let first: { readonly anchor: LineAnchor; readonly before: string } | undefined;
	let last: { readonly anchor: LineAnchor; readonly before: string } | undefined;
	if (indexedKeys !== undefined && anchors !== undefined) {
		const aligned = alignLines(indexedKeys, currentKeys);
		ranges = anchoredRuns(indexedKeys, anchors)
			.map((run) => remapRange(aligned, currentKeys.length, run))
			.filter((range): range is LineRange => range !== undefined);
		const firstAnchor = anchors[0];
		const lastAnchor = anchors[anchors.length - 1];
		if (firstAnchor?.partial) first = { anchor: firstAnchor, before: indexedKeys[firstAnchor.index] ?? "" };
		if (lastAnchor?.partial) last = { anchor: lastAnchor, before: indexedKeys[lastAnchor.index] ?? "" };
	} else {
		const aligned = alignLines(passageKeys, currentKeys);
		const start = aligned[0] ?? -1;
		const end = aligned[passageKeys.length - 1] ?? -1;
		if (start < 0 || end < start) return { outcome: "unlocated" };
		ranges = [{ start, end }];
	}
	const kept = ranges
		.map((range) => withoutBlankEdges(current, range))
		.filter((range): range is LineRange => range !== undefined);
	const firstRange = kept[0];
	const lastRange = kept[kept.length - 1];
	if (firstRange === undefined || lastRange === undefined) return { outcome: "removed" };

	const pieces = kept.map((range) => currentRaw.slice(range.start, range.end + 1));
	// A passage that is only part of a long line (a table row rendered as one line) keeps to that part.
	const singleLine = kept.length === 1 && firstRange.start === firstRange.end;
	if (singleLine && (first !== undefined || last !== undefined)) {
		const after = currentKeys[firstRange.start] ?? "";
		const from = first === undefined ? 0 : mapOffset(first.before, after, first.anchor.offset, "start");
		const to =
			last === undefined
				? after.length
				: mapOffset(last.before, after, last.anchor.offset + last.anchor.length, "end");
		if (to > from) pieces[0] = [after.slice(from, to)];
	}
	const content = pieces.map((lines) => lines.join("\n")).join("\n");
	const range = { start: firstRange.start, end: lastRange.end };
	const sameText =
		content
			.split("\n")
			.map((line) => line.trim())
			.filter((line) => line.length > 0)
			.join("\n") === passageLines.join("\n");
	return { outcome: sameText ? "unchanged" : "reread", content: sameText ? passage.content : content, range };
}

interface CachedSource {
	readonly version: string;
	readonly pending: Promise<CurrentSource>;
}

class ParsingChangedSourceReader implements ChangedSourceReader {
	readonly #options: ChangedSourceReaderOptions;
	readonly #parserOptions: DefaultParserRegistryOptions;
	readonly #maxSourceBytes: number;
	readonly #cache = new Map<string, CachedSource>();
	#registry: ParserRegistry | undefined;
	#fingerprint: string | undefined;
	#isolated: IsolatedParseRunner | undefined;
	#isolatedParses = 0;
	#cloudRootPaths: Promise<readonly string[]> | undefined;

	constructor(options: ChangedSourceReaderOptions) {
		this.#options = options;
		this.#parserOptions = effectiveParserOptions({
			parserOptions: options.parserOptions,
			registry: options.registry,
			visualParse: options.visualParseConfigured === true ? {} : undefined,
		});
		this.#maxSourceBytes = options.maxSourceBytes ?? DEFAULT_MAX_SOURCE_BYTES;
	}

	changed(entry: IndexedSource): boolean {
		try {
			const info = statSync(entry.sourcePath, { bigint: true });
			return Number(info.mtimeNs) !== entry.sourceMtimeNs || Number(info.size) !== entry.sourceSizeBytes;
		} catch {
			return true;
		}
	}

	async current(entry: IndexedSource, signal?: AbortSignal): Promise<CurrentSource> {
		const parser = this.#parserFor(entry);
		if (parser === undefined) return { state: "kept", reason: "parser-changed" };
		if (!parser.rereadable) return { state: "kept", reason: "not-rereadable" };
		if (await this.#isUnderCloudRoot(entry.sourcePath)) return { state: "kept", reason: "cloud-source" };
		let version: string;
		try {
			const info = await stat(entry.sourcePath, { bigint: true });
			if (Number(info.mtimeNs) === entry.sourceMtimeNs && Number(info.size) === entry.sourceSizeBytes) {
				return { state: "unchanged" };
			}
			if (info.size > BigInt(this.#maxSourceBytes)) return { state: "kept", reason: "source-too-large" };
			version = `${info.size}:${info.mtimeNs}`;
		} catch (error) {
			const code = errorCode(error);
			if (code === "ENOENT" || code === "ENOTDIR") return { state: "missing" };
			return { state: "kept", reason: "source-unreadable", error: describeError(error) };
		}
		const cached = this.#cache.get(entry.sourcePath);
		if (cached?.version === version) return cached.pending;
		const pending = this.#parse(entry, parser, version, signal);
		this.#cache.set(entry.sourcePath, { version, pending });
		const settled = await pending;
		// Only a finished parse of this exact file version is worth keeping.
		if (settled.state !== "current" && this.#cache.get(entry.sourcePath)?.pending === pending) {
			this.#cache.delete(entry.sourcePath);
		}
		return settled;
	}

	async passage(entry: IndexedSource, passage: IndexedPassage, signal?: AbortSignal): Promise<RereadPassage> {
		const source = await this.current(entry, signal);
		if (source.state === "kept") {
			return {
				outcome: "kept",
				reason: source.reason,
				...(source.error === undefined ? {} : { error: source.error }),
			};
		}
		if (source.state === "missing") return { outcome: "kept", reason: "source-unreadable" };
		if (source.state === "unchanged") return { outcome: "kept", reason: "source-changed" };
		const parser = this.#parserFor(entry);
		const lineKey = parser === undefined ? (line: string) => line.trim() : (line: string) => parser.lineKey(line);
		const relocated = relocatePassage(passage, source.lines, lineKey);
		if (relocated.outcome === "removed") return { outcome: "removed" };
		if (relocated.outcome === "unlocated") return { outcome: "kept", reason: "unlocated" };
		return {
			outcome: relocated.outcome,
			content: relocated.content,
			startLine: relocated.range.start + 1,
			endLine: relocated.range.end + 1,
			source,
		};
	}

	release(): void {
		this.#cache.clear();
	}

	async close(): Promise<void> {
		this.#cache.clear();
		const isolated = this.#isolated;
		this.#isolated = undefined;
		await isolated?.close();
	}

	#parserFor(entry: IndexedSource): Parser | undefined {
		this.#registry ??= this.#options.registry ?? createDefaultParserRegistry(this.#parserOptions);
		const parser = this.#registry.getForVirtualPath(entry.virtualPath);
		if (parser === undefined || parser.name !== entry.parserName) return undefined;
		if (entry.parserVersion !== undefined && parser.version !== entry.parserVersion) return undefined;
		if (entry.parserFingerprint !== undefined) {
			this.#fingerprint ??= parserOptionsFingerprint(this.#parserOptions);
			if (entry.parserFingerprint !== this.#fingerprint) return undefined;
		}
		return parser;
	}

	#runner(parser: Parser): IsolatedParseRunner | undefined {
		if (this.#options.registry !== undefined || !ISOLATED_PARSER_NAMES.has(parser.name)) return undefined;
		if (this.#isolated !== undefined) return this.#isolated;
		const workerOptions = workerParserOptions(this.#parserOptions);
		if (workerOptions === undefined) return undefined;
		this.#isolated = new IsolatedParseRunner({
			parserOptions: workerOptions,
			fileTimeoutMs: this.#parserOptions.fileTimeoutMs,
			maxHeapMb: this.#parserOptions.maxHeapMb,
		});
		return this.#isolated;
	}

	/** Parses in the isolated worker refresh uses, and stops that worker once no parse is waiting for it. */
	async #run(parser: Parser, input: ParseInput, signal: AbortSignal | undefined): Promise<ParseOutput> {
		const isolated = this.#runner(parser);
		if (isolated === undefined) return parser.parse(input);
		this.#isolatedParses += 1;
		try {
			return await isolated.parse(parser.name, input, signal);
		} finally {
			this.#isolatedParses -= 1;
			if (this.#isolatedParses === 0 && this.#isolated === isolated) {
				this.#isolated = undefined;
				await isolated.close();
			}
		}
	}

	async #parse(
		entry: IndexedSource,
		parser: Parser,
		version: string,
		signal: AbortSignal | undefined,
	): Promise<CurrentSource> {
		let bytes: Buffer;
		try {
			bytes = await readFile(entry.sourcePath);
		} catch (error) {
			return { state: "kept", reason: "source-unreadable", error: describeError(error) };
		}
		let parsed: ParseOutput;
		try {
			const input: ParseInput = { virtualPath: entry.virtualPath, sourcePath: entry.sourcePath, bytes };
			parsed = await this.#run(parser, input, signal);
		} catch (error) {
			if (signal?.aborted) throw error;
			return { state: "kept", reason: "parser-failed", error: describeError(error) };
		}
		let mtimeNs: bigint;
		try {
			const after = await stat(entry.sourcePath, { bigint: true });
			if (`${after.size}:${after.mtimeNs}` !== version) return { state: "kept", reason: "source-changed" };
			mtimeNs = after.mtimeNs;
		} catch (error) {
			return { state: "kept", reason: "source-unreadable", error: describeError(error) };
		}
		const normalized = normalizeMarkdown(parsed.markdown);
		const markdown = secretRedactionEnabled() ? redactSecrets(normalized) : normalized;
		return {
			state: "current",
			sourceVersion: version,
			mtimeMs: Math.floor(Number(mtimeNs) / NS_PER_MS),
			markdown,
			lines: markdown.split("\n"),
			...(parsed.pages === undefined ? {} : { pages: parsed.pages }),
		};
	}

	async #isUnderCloudRoot(sourcePath: string): Promise<boolean> {
		if (this.#options.cloudRoots === undefined) return false;
		this.#cloudRootPaths ??= this.#options
			.cloudRoots()
			.then((roots) => roots.map((root) => canonicalPath(root.path)));
		const roots = await this.#cloudRootPaths;
		if (roots.length === 0) return false;
		const canonical = canonicalPath(sourcePath);
		return roots.some((root) => isPathInside(canonical, root));
	}
}

/**
 * Reads sources that changed since the last refresh the way `refresh` would mirror them: same
 * parser, options, normalization and secret redaction, in the isolated parse worker. Everything
 * stays in memory; the mirror, page sidecars and index are never written.
 */
export function createChangedSourceReader(options: ChangedSourceReaderOptions = {}): ChangedSourceReader {
	return new ParsingChangedSourceReader(options);
}
