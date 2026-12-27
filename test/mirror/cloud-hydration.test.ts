import { execFile } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, unlinkSync, utimesSync, writeFileSync } from "node:fs";
import type * as FsPromises from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { promisify } from "node:util";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DarwinCloudProbe } from "../../src/filesystem/cloud-placeholder.ts";
import {
	type CloudEvictResult,
	type CloudFileProbe,
	type CloudProvider,
	type CloudRoot,
	type CloudRootKind,
	loadCloudFingerprints,
	loadMirrorIndex,
	type ParsedMirrorSyncOptions,
	type ParsedMirrorSyncResult,
	syncParsedMirrors,
} from "../../src/mirror/index.ts";
import {
	createDefaultParserRegistry,
	type ParseInput,
	type ParseOutput,
	Parser,
	ParserRegistry,
	PlainTextParser,
} from "../../src/parser/index.ts";

/**
 * A OneDrive placeholder can fail to download (`Operation timed out`) and stay a placeholder. The read hook
 * reproduces that per-file failure without a real mount, so the test proves the refresh treats it as a skip.
 */
const fsMock = vi.hoisted(() => ({ readFileHook: undefined as ((path: unknown) => void) | undefined }));
vi.mock("node:fs/promises", async () => {
	const actual = await vi.importActual<typeof FsPromises>("node:fs/promises");
	return {
		...actual,
		readFile: ((...args: Parameters<typeof actual.readFile>) => {
			fsMock.readFileHook?.(args[0]);
			return actual.readFile(...args);
		}) as typeof actual.readFile,
	};
});

function errno(code: string): NodeJS.ErrnoException {
	const error: NodeJS.ErrnoException = new Error(`${code}: injected failure`);
	error.code = code;
	return error;
}

let root: string;
let source: string;

beforeEach(() => {
	waits = [];
	fsMock.readFileHook = undefined;
	root = mkdtempSync(join(tmpdir(), "autorag-cloud-hydration-"));
	source = join(root, "docs");
	mkdirSync(source, { recursive: true });
});

afterEach(() => {
	fsMock.readFileHook = undefined;
	rmSync(root, { recursive: true, force: true });
});

/** A probe over ordinary temp files: the test decides which ones count as data-less placeholders. */
class FakeCloud implements CloudFileProbe {
	readonly dataless = new Set<string>();
	readonly providers = new Map<string, CloudProvider>();
	/** Cloud sync roots this probe reports; files under them are the ones a refresh fingerprints. */
	readonly roots: string[] = [];
	/** Kind reported for a root; a root without an entry is a `file-provider`. */
	readonly rootKinds = new Map<string, CloudRootKind>();
	async cloudRoots(): Promise<readonly CloudRoot[]> {
		return this.roots.map((path) => ({ path, kind: this.rootKinds.get(path) ?? "file-provider" }));
	}
	/** Providers this probe claims it can release; the gate must not download any other provider's placeholder. */
	readonly releasable = new Set<CloudProvider>(["icloud"]);
	readonly evicted: string[] = [];
	/** Called with each path just before the fake records a release; lets a test watch the fingerprint/release order. */
	onEvict: ((path: string) => void) | undefined;
	evictResult: CloudEvictResult = { ok: true };
	/** Results handed out one per evict call before falling back to `evictResult`. */
	evictScript: CloudEvictResult[] = [];

	markDataless(path: string, provider: CloudProvider): void {
		this.dataless.add(path);
		this.providers.set(path, provider);
	}
	async datalessAmong(paths: readonly string[]): Promise<ReadonlySet<string>> {
		return new Set(paths.filter((path) => this.dataless.has(path)));
	}
	async providerOf(path: string): Promise<CloudProvider | undefined> {
		return this.providers.get(path);
	}
	canRelease(provider: CloudProvider | undefined): boolean {
		return provider !== undefined && this.releasable.has(provider);
	}
	async evict(path: string): Promise<CloudEvictResult> {
		this.onEvict?.(path);
		this.evicted.push(path);
		return this.evictScript.shift() ?? this.evictResult;
	}
}

/**
 * Reading a placeholder makes the provider hydrate it. Measured on macOS 26 with iCloud Drive: the first
 * hydrate of a file written on this Mac moves ctime and shifts mtime by tens of nanoseconds (size and inode
 * stay put), because the provider rounds the timestamp to the precision the cloud stores. The fake applies a
 * larger shift (1 microsecond) so it survives double-precision `utimes`.
 */
class HydratingParser extends PlainTextParser {
	readonly parsed: string[] = [];
	readonly placeholders: ReadonlySet<string>;

	constructor(placeholders: ReadonlySet<string>) {
		super();
		this.placeholders = placeholders;
	}
	async parse(input: ParseInput): Promise<ParseOutput> {
		this.parsed.push(input.virtualPath);
		const path = input.sourcePath;
		if (path !== undefined && this.placeholders.has(path)) {
			const mtime = statSync(path).mtimeMs / 1000 + 0.000001;
			utimesSync(path, mtime, mtime);
		}
		return super.parse(input);
	}
}

/** Rewrites the file mid-parse, the way a user editing a document would. */
class EditingParser extends PlainTextParser {
	async parse(input: ParseInput): Promise<ParseOutput> {
		const parsed = await super.parse(input);
		if (input.sourcePath !== undefined)
			writeFileSync(input.sourcePath, "edited while parsing, and longer than before\n");
		return parsed;
	}
}

class NeedsOcrPdfParser extends Parser {
	readonly name = "needs-ocr-pdf";
	readonly extensions = [".pdf"];

	async parse(): Promise<ParseOutput> {
		return {
			markdown: "",
			diagnostics: [
				{ code: "parser-warning", severity: "warning", reason: "NEEDS_OCR", message: "NEEDS_OCR fixture" },
			],
		};
	}
}

function write(name: string, text = `${name}\n`): string {
	const path = join(source, name);
	writeFileSync(path, text);
	return path;
}

/** Backoff waits the refresh asked for, in order. The tests never really sleep. */
let waits: number[];

function sync(cloud: FakeCloud, extra: Partial<ParsedMirrorSyncOptions> = {}): Promise<ParsedMirrorSyncResult> {
	return syncParsedMirrors({
		root,
		searchPaths: [source],
		registry: createDefaultParserRegistry(),
		transientRetryBackoffMs: 0,
		cloudProbe: cloud,
		cloudSleep: async (ms) => {
			waits.push(ms);
		},
		...extra,
	});
}

function codes(result: ParsedMirrorSyncResult): string[] {
	return result.diagnostics.map((diagnostic) => diagnostic.code);
}

describe("iCloud placeholders are indexed, then released", () => {
	it("parses a placeholder, keeps it indexed, and evicts exactly that file afterwards", async () => {
		const cloud = new FakeCloud();
		const placeholder = write("remote.txt", "remote only\n");
		write("local.txt");
		cloud.markDataless(placeholder, "icloud");
		const parser = new HydratingParser(cloud.dataless);

		const result = await sync(cloud, { registry: new ParserRegistry([parser]) });

		expect(result.written).toBe(2);
		expect(codes(result)).not.toContain("source-changed");
		expect(Object.keys(loadMirrorIndex(root).entries).sort()).toEqual(["/docs/local.txt", "/docs/remote.txt"]);
		expect(cloud.evicted).toEqual([placeholder]);
	});

	it("never evicts a file that was already on disk", async () => {
		const cloud = new FakeCloud();
		write("local.txt");

		await sync(cloud, { registry: new ParserRegistry([new HydratingParser(cloud.dataless)]) });

		expect(cloud.evicted).toEqual([]);
	});

	it("leaves the file materialized when eviction is switched off", async () => {
		const cloud = new FakeCloud();
		cloud.markDataless(write("remote.txt"), "icloud");

		const result = await sync(cloud, { cloudEvictAfterParse: false });

		expect(result.written).toBe(1);
		expect(cloud.evicted).toEqual([]);
	});

	it("gives up after the retries, keeps the document indexed, and reports the last error once", async () => {
		const cloud = new FakeCloud();
		cloud.markDataless(write("remote.txt"), "icloud");
		cloud.evictScript = [
			{ ok: false, message: "release refused 1" },
			{ ok: false, message: "release refused 2" },
			{ ok: false, message: "release refused 3" },
			{ ok: false, message: "release refused 4" },
		];

		const result = await sync(cloud, { cloudEvictRetries: 3 });

		expect(result.written).toBe(1);
		expect(cloud.evicted).toHaveLength(4); // first attempt + 3 retries
		const failures = result.diagnostics.filter((diagnostic) => diagnostic.code === "cloud-evict-failed");
		expect(failures).toHaveLength(1);
		expect(failures[0]?.source).toBe("/docs/remote.txt");
		expect(failures[0]?.message).toContain("release refused 4");
		expect(failures[0]?.message).toContain("4 attempts");
		expect(loadMirrorIndex(root).entries["/docs/remote.txt"]).toBeDefined();
	});

	it("succeeds on a later attempt without a diagnostic", async () => {
		const cloud = new FakeCloud();
		cloud.markDataless(write("remote.txt"), "icloud");
		cloud.evictScript = [{ ok: false, message: "busy" }, { ok: false, message: "busy" }, { ok: true }];

		const result = await sync(cloud);

		expect(cloud.evicted).toHaveLength(3);
		expect(codes(result)).not.toContain("cloud-evict-failed");
	});

	it("doubles the wait between attempts", async () => {
		const cloud = new FakeCloud();
		cloud.markDataless(write("remote.txt"), "icloud");
		cloud.evictResult = { ok: false, message: "busy" };

		await sync(cloud, { cloudEvictRetries: 4, cloudEvictBackoffMs: 100 });

		expect(waits).toEqual([100, 200, 400, 800]);
	});

	it("does not wait or retry when the first attempt works", async () => {
		const cloud = new FakeCloud();
		cloud.markDataless(write("remote.txt"), "icloud");

		await sync(cloud);

		expect(cloud.evicted).toHaveLength(1);
		expect(waits).toEqual([]);
	});

	it("tries once and reports when retries are set to 0", async () => {
		const cloud = new FakeCloud();
		cloud.markDataless(write("remote.txt"), "icloud");
		cloud.evictResult = { ok: false, message: "busy" };

		const result = await sync(cloud, { cloudEvictRetries: 0 });

		expect(cloud.evicted).toHaveLength(1);
		expect(waits).toEqual([]);
		expect(codes(result)).toContain("cloud-evict-failed");
	});

	it("gives each file its own retries and keeps releasing the rest after one gives up", async () => {
		const cloud = new FakeCloud();
		for (const name of ["a.txt", "b.txt", "c.txt"]) cloud.markDataless(write(name), "icloud");
		// a.txt exhausts its 2 retries (3 calls); b.txt and c.txt then succeed first time.
		cloud.evictScript = [
			{ ok: false, message: "busy" },
			{ ok: false, message: "busy" },
			{ ok: false, message: "busy" },
		];

		const result = await sync(cloud, { cloudEvictRetries: 2 });

		expect(cloud.evicted.map((path) => basename(path))).toEqual(["a.txt", "a.txt", "a.txt", "b.txt", "c.txt"]);
		expect(result.diagnostics.filter((diagnostic) => diagnostic.code === "cloud-evict-failed")).toHaveLength(1);
		expect(result.written).toBe(3);
	});

	it("does not evict a file the user changed while it was being parsed", async () => {
		const cloud = new FakeCloud();
		cloud.markDataless(write("remote.txt", "short\n"), "icloud");

		const result = await sync(cloud, { registry: new ParserRegistry([new EditingParser()]) });

		expect(codes(result)).toContain("source-changed");
		expect(cloud.evicted).toEqual([]);
	});

	it("still catches an edit that lands in the same second when the size changes", async () => {
		const cloud = new FakeCloud();
		const path = write("remote.txt", "short\n");
		cloud.markDataless(path, "icloud");
		const second = Math.floor(statSync(path).mtimeMs / 1000);
		class SameSecondEdit extends PlainTextParser {
			async parse(input: ParseInput): Promise<ParseOutput> {
				const parsed = await super.parse(input);
				if (input.sourcePath === undefined) return parsed;
				writeFileSync(input.sourcePath, "edited in the very same second, so mtime seconds match\n");
				utimesSync(input.sourcePath, second, second);
				return parsed;
			}
		}
		utimesSync(path, second, second);

		const result = await sync(cloud, { registry: new ParserRegistry([new SameSecondEdit()]) });

		expect(codes(result)).toContain("source-changed");
		expect(cloud.evicted).toEqual([]);
	});

	it("does not touch an unchanged placeholder on the next refresh", async () => {
		const cloud = new FakeCloud();
		cloud.markDataless(write("remote.txt"), "icloud");
		await sync(cloud);
		cloud.evicted.length = 0;
		const parser = new HydratingParser(cloud.dataless);

		const result = await sync(cloud, { registry: new ParserRegistry([parser]) });

		expect(parser.parsed).toEqual([]);
		expect(result.written).toBe(0);
		expect(cloud.evicted).toEqual([]);
	});
});

describe("a downloaded file that skips as needs-ocr", () => {
	it("records the needs-ocr skip and still releases the local copy", async () => {
		const cloud = new FakeCloud();
		const scan = write("scan.pdf", "scanned bytes\n");
		cloud.markDataless(scan, "icloud");

		const result = await sync(cloud, { registry: new ParserRegistry([new NeedsOcrPdfParser()]) });

		expect(result).toMatchObject({ written: 0, skipped: 1 });
		expect(loadMirrorIndex(root).skipped?.["/docs/scan.pdf"]).toMatchObject({ reason: "needs-ocr" });
		expect(cloud.evicted).toEqual([scan]);
	});
});

describe("download budget", () => {
	/** Runs a batched refresh and records each batch's paths and how many files were released before it ran. */
	async function batchedSync(cloud: FakeCloud, extra: Partial<ParsedMirrorSyncOptions> = {}) {
		const batches: { paths: readonly string[]; evictedBefore: number }[] = [];
		const result = await sync(cloud, {
			...extra,
			onBatch: async (batch) => {
				batches.push({ paths: batch.virtualPaths, evictedBefore: cloud.evicted.length });
				return undefined;
			},
		});
		return { result, batches };
	}

	it("ends a batch at cloudMaxFiles and reads the rest in the next batch of the same refresh", async () => {
		const cloud = new FakeCloud();
		for (const name of ["a.txt", "b.txt", "c.txt"]) cloud.markDataless(write(name), "icloud");

		const { result, batches } = await batchedSync(cloud, { cloudMaxFiles: 2 });

		expect(result.written).toBe(3);
		expect(Object.keys(loadMirrorIndex(root).entries).sort()).toEqual(["/docs/a.txt", "/docs/b.txt", "/docs/c.txt"]);
		expect(batches.map((batch) => batch.paths)).toEqual([["/docs/a.txt", "/docs/b.txt"], ["/docs/c.txt"]]);
		// Every file a batch downloaded is released before that batch is handed on.
		expect(batches.map((batch) => batch.evictedBefore)).toEqual([2, 3]);
	});

	it("ends a batch before the placeholder that would exceed cloudMaxBytes", async () => {
		const cloud = new FakeCloud();
		cloud.markDataless(write("a.txt", "x".repeat(600)), "icloud");
		cloud.markDataless(write("b.txt", "y".repeat(600)), "icloud");

		const { result, batches } = await batchedSync(cloud, { cloudMaxBytes: 1000 });

		expect(result.written).toBe(2);
		expect(batches.map((batch) => batch.paths)).toEqual([["/docs/a.txt"], ["/docs/b.txt"]]);
	});

	it("always downloads a batch's first placeholder even when it alone exceeds cloudMaxBytes", async () => {
		const cloud = new FakeCloud();
		cloud.markDataless(write("big.txt", "z".repeat(600)), "icloud");
		cloud.markDataless(write("huge.txt", "z".repeat(900)), "icloud");

		const { result, batches } = await batchedSync(cloud, { cloudMaxBytes: 100 });

		expect(result.written).toBe(2);
		expect(batches.map((batch) => batch.paths)).toEqual([["/docs/big.txt"], ["/docs/huge.txt"]]);
	});

	it("does not spend the budget on files that are already local", async () => {
		const cloud = new FakeCloud();
		for (const name of ["l1.txt", "l2.txt", "l3.txt"]) write(name);
		cloud.markDataless(write("remote.txt"), "icloud");

		const { result, batches } = await batchedSync(cloud, { cloudMaxFiles: 1 });

		expect(result.written).toBe(4);
		expect(batches).toHaveLength(1);
	});

	it("bounds each batch without onBatch too, and still reads every placeholder", async () => {
		const cloud = new FakeCloud();
		for (const name of ["a.txt", "b.txt", "c.txt"]) cloud.markDataless(write(name), "icloud");

		const result = await sync(cloud, { cloudMaxFiles: 1 });

		expect(result.written).toBe(3);
		expect(cloud.evicted).toHaveLength(3);
	});
});

describe("placeholders the probe cannot release", () => {
	it("skips an unverified provider's placeholder without reading it and keeps its previous mirror", async () => {
		const cloud = new FakeCloud();
		const path = write("unknown.txt", "indexed while it was local\n");
		await sync(cloud);
		write("unknown.txt", "changed upstream and now a placeholder\n");
		cloud.markDataless(path, "file-provider");
		const parser = new HydratingParser(cloud.dataless);

		const result = await sync(cloud, { registry: new ParserRegistry([parser]) });

		expect(parser.parsed).toEqual([]);
		expect(result.written).toBe(0);
		const skipped = result.diagnostics.find((diagnostic) => diagnostic.code === "cloud-placeholder-skipped");
		expect(skipped?.source).toBe("/docs/unknown.txt");
		expect(skipped?.reason).toBe("file-provider");
		expect(loadMirrorIndex(root).entries["/docs/unknown.txt"]).toBeDefined();
		expect(cloud.evicted).toEqual([]);
	});

	it("downloads, indexes and releases a placeholder of any provider the probe can release", async () => {
		const cloud = new FakeCloud();
		cloud.releasable.add("onedrive");
		const path = write("onedrive.txt", "only in the cloud\n");
		cloud.markDataless(path, "onedrive");

		const result = await sync(cloud);

		expect(result.written).toBe(1);
		expect(codes(result)).not.toContain("cloud-placeholder-skipped");
		expect(cloud.evicted).toEqual([path]);
	});
});

describe("a placeholder whose download times out", () => {
	it("is a per-file skip with a diagnostic; the refresh continues and never releases it", async () => {
		const cloud = new FakeCloud();
		cloud.releasable.add("onedrive");
		const stuck = write("stuck.txt", "never arrives\n");
		write("healthy.txt", "local\n");
		cloud.markDataless(stuck, "onedrive");
		fsMock.readFileHook = (path) => {
			if (path === stuck) throw errno("ETIMEDOUT");
		};

		const result = await sync(cloud);

		// The timeout is the file's problem, not the refresh's: the healthy file is still indexed and nothing throws.
		expect(result.written).toBe(1);
		expect(loadMirrorIndex(root).entries["/docs/healthy.txt"]).toBeDefined();
		const failed = result.diagnostics.filter((diagnostic) => diagnostic.code === "source-read-failed");
		expect(failed).toHaveLength(1);
		expect(failed[0]?.source).toBe("/docs/stuck.txt");
		expect(failed[0]?.reason).toBe("ETIMEDOUT");
		// The stuck file stayed a placeholder, so there is nothing to release.
		expect(cloud.evicted).toEqual([]);
	});

	it("keeps the previously parsed markdown mirror searchable when an iCloud dataless file later hits EDEADLK", async () => {
		const cloud = new FakeCloud();
		const icloudDoc = write("icloud-note.txt", "quarterly cloud memo\n");
		cloud.markDataless(icloudDoc, "icloud");

		const initial = await sync(cloud);
		expect(initial.written).toBe(1);
		const priorEntry = loadMirrorIndex(root).entries["/docs/icloud-note.txt"];
		expect(priorEntry).toBeDefined();
		expect(readFileSync(priorEntry!.outputPath, "utf8")).toContain("quarterly cloud memo");

		cloud.markDataless(icloudDoc, "icloud");
		fsMock.readFileHook = (path) => {
			if (path === icloudDoc) throw errno("EDEADLK");
		};

		const failed = await sync(cloud, { force: true });
		expect(failed.deleted).toBe(0);
		expect(failed.diagnostics.filter((diagnostic) => diagnostic.code === "source-read-failed")).toHaveLength(1);
		const preserved = loadMirrorIndex(root).entries["/docs/icloud-note.txt"];
		expect(preserved).toBeDefined();
		expect(readFileSync(preserved!.outputPath, "utf8")).toContain("quarterly cloud memo");
	});
});

describe("cloud fingerprints", () => {
	/** A dupey double: `fingerprint <path>` echoes the file's text as its exact hash and records the call order. */
	function fakeDupey(order: string[]): {
		readonly calls: string[][];
		readonly run: (args: readonly string[]) => Promise<string>;
	} {
		const calls: string[][] = [];
		return {
			calls,
			run: async (args) => {
				calls.push([...args]);
				if (args[0] !== "fingerprint") throw new Error(`unexpected dupey command: ${args[0]}`);
				order.push("fingerprint");
				const path = args[1] ?? "";
				const text = readFileSync(path, "utf8");
				return [
					`path\t${path}`,
					"format\tTxt",
					`chars\t${text.length}`,
					`exact\t${text.trim()}`,
					"minhash_width\t128",
					"modified\t-",
					"revision\t-",
					"",
				].join("\n");
			},
		};
	}

	it("fingerprints a downloaded cloud file while it is on disk, before releasing it", async () => {
		const cloud = new FakeCloud();
		cloud.roots.push(source);
		const placeholder = write("remote.txt", "alpha\n");
		cloud.markDataless(placeholder, "icloud");
		const order: string[] = [];
		const dupey = fakeDupey(order);
		cloud.onEvict = () => order.push("evict");

		const result = await sync(cloud, { cloudFingerprints: { dupey: { run: dupey.run } } });

		expect(dupey.calls).toEqual([["fingerprint", placeholder]]);
		expect(order).toEqual(["fingerprint", "evict"]);
		expect(loadCloudFingerprints(root).entries[placeholder]?.exact).toBe("alpha");
		expect(codes(result)).not.toContain("cloud-fingerprint-failed");
	});

	it("fingerprints a cloud file that was already on disk", async () => {
		const cloud = new FakeCloud();
		cloud.roots.push(source);
		const local = write("local.txt", "beta\n");

		await sync(cloud, { cloudFingerprints: { dupey: { run: fakeDupey([]).run } } });

		expect(loadCloudFingerprints(root).entries[local]?.exact).toBe("beta");
	});

	it("reuses a stored fingerprint without reading the file again when it is unchanged", async () => {
		const cloud = new FakeCloud();
		cloud.roots.push(source);
		cloud.markDataless(write("remote.txt", "alpha\n"), "icloud");
		const dupey = fakeDupey([]);

		await sync(cloud, { cloudFingerprints: { dupey: { run: dupey.run } } });
		await sync(cloud, { cloudFingerprints: { dupey: { run: dupey.run } }, force: true });

		expect(dupey.calls).toHaveLength(1);
	});

	it("records a new fingerprint when the file changes", async () => {
		const cloud = new FakeCloud();
		cloud.roots.push(source);
		const file = write("remote.txt", "alpha\n");
		const dupey = fakeDupey([]);

		await sync(cloud, { cloudFingerprints: { dupey: { run: dupey.run } } });
		write("remote.txt", "changed and longer\n");
		await sync(cloud, { cloudFingerprints: { dupey: { run: dupey.run } } });

		expect(dupey.calls).toHaveLength(2);
		expect(loadCloudFingerprints(root).entries[file]?.exact).toBe("changed and longer");
	});

	it("drops the fingerprint of a removed cloud file", async () => {
		const cloud = new FakeCloud();
		cloud.roots.push(source);
		const file = write("remote.txt", "alpha\n");
		await sync(cloud, { cloudFingerprints: { dupey: { run: fakeDupey([]).run } } });
		unlinkSync(file);

		await sync(cloud, { cloudFingerprints: { dupey: { run: fakeDupey([]).run } } });

		expect(loadCloudFingerprints(root).entries[file]).toBeUndefined();
	});

	it("keeps the document indexed and reports one diagnostic when fingerprinting fails", async () => {
		const cloud = new FakeCloud();
		cloud.roots.push(source);
		cloud.markDataless(write("remote.txt", "alpha\n"), "icloud");
		const run = async (): Promise<string> => {
			throw new Error("dupey fingerprint unsupported format");
		};

		const result = await sync(cloud, { cloudFingerprints: { dupey: { run } } });

		expect(result.written).toBe(1);
		expect(loadMirrorIndex(root).entries["/docs/remote.txt"]).toBeDefined();
		expect(result.diagnostics.filter((diagnostic) => diagnostic.code === "cloud-fingerprint-failed")).toHaveLength(1);
	});

	it("records nothing when the caller asks for no fingerprints", async () => {
		const cloud = new FakeCloud();
		cloud.roots.push(source);
		write("remote.txt", "alpha\n");

		await sync(cloud);

		expect(loadCloudFingerprints(root).entries).toEqual({});
	});

	it("ignores files outside every cloud root", async () => {
		const cloud = new FakeCloud();
		cloud.roots.push(join(root, "other-cloud"));
		write("plain.txt", "not cloud\n");

		await sync(cloud, { cloudFingerprints: { dupey: { run: fakeDupey([]).run } } });

		expect(loadCloudFingerprints(root).entries).toEqual({});
	});

	it("drops dupey 0.1.2 fingerprints whose hash 0.2.0 computes differently and keeps the rest", () => {
		const entry = (exact: string, chars: number) => ({
			sourceVersion: "1:1",
			exact,
			chars,
			modified: null,
			revision: null,
		});
		mkdirSync(join(root, ".autorag"), { recursive: true });
		writeFileSync(
			join(root, ".autorag", "cloud-fingerprints.json"),
			JSON.stringify({
				version: 1,
				entries: {
					"/cloud/plan.HWP": entry("truncated-hwp-text", 45),
					"/cloud/scan.pdf": entry("empty-text-hash", 0),
					"/cloud/report.docx": entry("docx-hash", 120),
				},
			}),
		);

		expect(loadCloudFingerprints(root).entries).toEqual({
			"/cloud/report.docx": { sourceVersion: "1:1", exact: "docx-hash", modified: null, revision: null },
		});
	});
});

describe.skipIf(process.platform !== "darwin")("a document that vanishes before the placeholder probe", () => {
	it("does not fail the refresh, and the rest still indexes", async () => {
		const run = promisify(execFile);
		write("kept.txt");
		const vanishing = write("vanishing.txt");
		write("also-kept.txt");
		// The real /usr/bin/stat answers the probe; the file is removed just before it runs, the way a document in a
		// folder that is being synchronised disappears between the listing and the probe.
		const probe = new DarwinCloudProbe({
			exec: async (file, args) => {
				if (file === "/usr/bin/stat") rmSync(vanishing, { force: true });
				return run(file, [...args]);
			},
		});

		const result = await sync(new FakeCloud(), { cloudProbe: probe });

		expect(Object.keys(loadMirrorIndex(root).entries)).toContain("/docs/kept.txt");
		expect(Object.keys(loadMirrorIndex(root).entries)).toContain("/docs/also-kept.txt");
		expect(Object.keys(loadMirrorIndex(root).entries)).not.toContain("/docs/vanishing.txt");
		expect(result.written).toBe(2);
	});
});
