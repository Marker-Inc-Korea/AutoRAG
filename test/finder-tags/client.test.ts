import { describe, expect, it } from "vitest";
import {
	FINDER_TAGS_CONCURRENCY,
	FINDER_TAGS_XATTR,
	type FinderTagRunner,
	FinderTagsClient,
	MAX_PATHS_PER_CALL,
	MAX_SEARCH_RESULTS,
	MDFIND_EXECUTABLE,
	PLUTIL_EXECUTABLE,
	XATTR_EXECUTABLE,
} from "../../src/finder-tags/index.ts";

const PLIST_PREFIX = "FAKEPLIST:";
const QUARANTINE = "com.apple.quarantine";

interface FakeFile {
	xattrs: Map<string, Uint8Array>;
	writeError?: string;
	listError?: string;
	readError?: string;
	symlink?: boolean;
	directory?: boolean;
}

interface Call {
	executable: string;
	args: readonly string[];
	stdin?: Uint8Array;
}

const encoder = new TextEncoder();
const decoder = new TextDecoder();

function plist(value: unknown): Uint8Array {
	return encoder.encode(`${PLIST_PREFIX}${JSON.stringify(value)}`);
}

function readPlist(bytes: Uint8Array | undefined): unknown {
	const text = decoder.decode(bytes);
	if (!text.startsWith(PLIST_PREFIX)) throw new Error("not a fake plist");
	return JSON.parse(text.slice(PLIST_PREFIX.length));
}

function toXattrHex(bytes: Uint8Array): string {
	const pairs = Array.from(bytes, (byte) => byte.toString(16).toUpperCase().padStart(2, "0"));
	const lines: string[] = [];
	for (let index = 0; index < pairs.length; index += 16) lines.push(pairs.slice(index, index + 16).join(" "));
	return `${lines.join("\n")}\n`;
}

function fromHex(hex: string): Uint8Array {
	const clean = hex.replace(/\s+/g, "");
	return Uint8Array.from({ length: clean.length / 2 }, (_, index) =>
		Number.parseInt(clean.slice(index * 2, index * 2 + 2), 16),
	);
}

function result(stdout: Uint8Array | string = "", stderr = "", exitCode = 0) {
	return { stdout: typeof stdout === "string" ? encoder.encode(stdout) : stdout, stderr, exitCode };
}

const nul = (paths: string[]) => result(paths.map((path) => `${path}\0`).join(""));

function fileWithTags(tags: unknown, extra: Partial<FakeFile> = {}): FakeFile {
	return {
		xattrs: new Map([
			[QUARANTINE, encoder.encode("0081;quarantine")],
			[FINDER_TAGS_XATTR, plist(tags)],
		]),
		...extra,
	};
}

function fileWithoutTags(extra: Partial<FakeFile> = {}): FakeFile {
	return { xattrs: new Map([[QUARANTINE, encoder.encode("0081;quarantine")]]), ...extra };
}

function createHarness(
	files: Record<string, FakeFile>,
	mdfind: (args: readonly string[]) => ReturnType<typeof result> = () => result(),
) {
	const calls: Call[] = [];
	const lstatCalls: string[] = [];
	let active = 0;
	let maxActive = 0;
	const runner: FinderTagRunner = async (executable, args, stdin) => {
		calls.push({ executable, args, stdin });
		active += 1;
		maxActive = Math.max(maxActive, active);
		await new Promise((resolve) => setImmediate(resolve));
		active -= 1;
		if (executable === MDFIND_EXECUTABLE) return mdfind(args);
		if (executable === PLUTIL_EXECUTABLE) {
			if (args[1] === "json") {
				try {
					return result(JSON.stringify(readPlist(stdin)));
				} catch {
					return result("", "<stdin>: Property List error: Unexpected character", 1);
				}
			}
			return result(plist(JSON.parse(decoder.decode(stdin))));
		}
		if (executable === XATTR_EXECUTABLE) {
			const path = args[args.length - 1] as string;
			const file = files[path];
			if (!file) return result("", `xattr: No such file: ${path}`, 1);
			if (args.length === 1) {
				if (file.listError) return result("", file.listError, 1);
				return result(Array.from(file.xattrs.keys(), (name) => `${name}\n`).join(""));
			}
			if (args[0] === "-p") {
				if (file.readError) return result("", file.readError, 1);
				const value = file.xattrs.get(args[2] as string);
				if (!value) return result("", `xattr: ${path}: No such xattr: ${args[2]}`, 1);
				return result(toXattrHex(value));
			}
			if (args[0] === "-w") {
				if (file.writeError) return result("", file.writeError, 1);
				file.xattrs.set(args[2] as string, fromHex(args[3] as string));
				return result();
			}
		}
		return result("", `unexpected command ${executable}`, 127);
	};
	const lstat = async (path: string) => {
		lstatCalls.push(path);
		const file = files[path];
		if (!file) throw new Error(`ENOENT: no such file or directory, lstat '${path}'`);
		return { isSymbolicLink: () => file.symlink === true, isDirectory: () => file.directory === true };
	};
	const client = new FinderTagsClient({ platform: "darwin", runner, lstat });
	const writes = () => calls.filter((call) => call.executable === XATTR_EXECUTABLE && call.args[0] === "-w");
	const touched = (path: string) => calls.filter((call) => call.args.includes(path));
	return { client, calls, lstatCalls, writes, touched, maxActive: () => maxActive };
}

function storedTags(file: FakeFile | undefined): unknown {
	return readPlist(file?.xattrs.get(FINDER_TAGS_XATTR));
}

function expectNoPermissionCommands(calls: readonly Call[]) {
	for (const call of calls) {
		expect([XATTR_EXECUTABLE, PLUTIL_EXECUTABLE, MDFIND_EXECUTABLE]).toContain(call.executable);
		for (const arg of [call.executable, ...call.args]) {
			expect(arg).not.toMatch(/chmod|chflags/);
		}
	}
}

describe.skipIf(process.platform === "win32")("FinderTagsClient off darwin", () => {
	it.each(["linux", "win32"] as const)("returns unavailable on %s without running commands", async (platform) => {
		const calls: Call[] = [];
		const lstatCalls: string[] = [];
		const client = new FinderTagsClient({
			platform,
			runner: async (executable, args) => {
				calls.push({ executable, args });
				return result();
			},
			lstat: async (path) => {
				lstatCalls.push(path);
				return { isSymbolicLink: () => false };
			},
		});
		await expect(client.listTags({})).resolves.toEqual({ status: "unavailable", platform });
		await expect(client.searchTags({ tags: ["A"] })).resolves.toEqual({ status: "unavailable", platform });
		await expect(client.assignTags({ paths: ["/a"], tags: ["A"] })).resolves.toEqual({
			status: "unavailable",
			platform,
		});
		expect(calls).toEqual([]);
		expect(lstatCalls).toEqual([]);
	});
});

describe.skipIf(process.platform === "win32")("FinderTagsClient.assignTags", () => {
	it("reports EACCES and EPERM per path while tagging writable files, without chmod or chflags", async () => {
		const readonlyError = "[Errno 13] Permission denied: '/qa/readonly.txt'";
		const lockedError = "[Errno 1] Operation not permitted: '/qa/locked.txt'";
		const files = {
			"/qa/readonly.txt": fileWithTags(["Old"], { writeError: readonlyError }),
			"/qa/locked.txt": fileWithTags(["Old"], { writeError: lockedError }),
			"/qa/open.txt": fileWithTags(["Old"]),
		};
		const harness = createHarness(files);
		const outcome = await harness.client.assignTags({
			paths: ["/qa/readonly.txt", "/qa/locked.txt", "/qa/open.txt"],
			tags: ["Review"],
		});
		expect(outcome.status).toBe("ok");
		if (outcome.status !== "ok") return;
		expect(outcome.ok).toEqual(["/qa/open.txt"]);
		expect(outcome.unchanged).toEqual([]);
		expect(outcome.failed.map((entry) => entry.path)).toEqual(["/qa/readonly.txt", "/qa/locked.txt"]);
		expect(outcome.failed[0]?.reason).toContain(readonlyError);
		expect(outcome.failed[1]?.reason).toContain(lockedError);
		expect(storedTags(files["/qa/readonly.txt"])).toEqual(["Old"]);
		expect(storedTags(files["/qa/locked.txt"])).toEqual(["Old"]);
		expect(storedTags(files["/qa/open.txt"])).toEqual(["Old", "Review"]);
		expectNoPermissionCommands(harness.calls);
	});

	it("returns unchanged without writing when 0444 or uchg files already carry the tag", async () => {
		const files = {
			"/qa/readonly.txt": fileWithTags(["review\n4"], { writeError: "[Errno 13] Permission denied" }),
			"/qa/locked.txt": fileWithTags(["Review"], { writeError: "[Errno 1] Operation not permitted" }),
		};
		const harness = createHarness(files);
		const outcome = await harness.client.assignTags({
			paths: ["/qa/readonly.txt", "/qa/locked.txt"],
			tags: ["Review"],
		});
		expect(outcome).toEqual({
			status: "ok",
			ok: [],
			unchanged: ["/qa/readonly.txt", "/qa/locked.txt"],
			failed: [],
		});
		expect(harness.writes()).toEqual([]);
		expect(harness.calls.filter((call) => call.args[1] === "binary1")).toEqual([]);
		expectNoPermissionCommands(harness.calls);
	});

	it("treats a confirmed missing tag attribute as an empty list and attaches the new tag", async () => {
		const files = { "/qa/plain.txt": fileWithoutTags() };
		const harness = createHarness(files);
		const outcome = await harness.client.assignTags({ paths: ["/qa/plain.txt"], tags: ["New"] });
		expect(outcome).toEqual({ status: "ok", ok: ["/qa/plain.txt"], unchanged: [], failed: [] });
		expect(storedTags(files["/qa/plain.txt"])).toEqual(["New"]);
		expect(files["/qa/plain.txt"].xattrs.get(QUARANTINE)).toEqual(encoder.encode("0081;quarantine"));
		expect(harness.calls.map((call) => [call.executable, ...call.args.slice(0, 3)])).toEqual([
			[XATTR_EXECUTABLE, "-p", "-x", FINDER_TAGS_XATTR],
			[XATTR_EXECUTABLE, "/qa/plain.txt"],
			[PLUTIL_EXECUTABLE, "-convert", "binary1", "-o"],
			[XATTR_EXECUTABLE, "-w", "-x", FINDER_TAGS_XATTR],
		]);
	});

	it("fails without writing when a read error cannot be confirmed as a missing attribute", async () => {
		const readError = "xattr: [Errno 13] Permission denied: '/qa/secret.txt'";
		const files = {
			"/qa/secret.txt": fileWithTags(["Old"], { readError, listError: "xattr: [Errno 13] Permission denied" }),
		};
		const harness = createHarness(files);
		const outcome = await harness.client.assignTags({ paths: ["/qa/secret.txt"], tags: ["New"] });
		expect(outcome.status === "ok" && outcome.failed.map((entry) => entry.path)).toEqual(["/qa/secret.txt"]);
		expect(outcome.status === "ok" && outcome.failed[0]?.reason).toContain(readError);
		expect(harness.writes()).toEqual([]);
	});

	it("fails without writing when the read fails even though the attribute is listed", async () => {
		const files = { "/qa/racy.txt": fileWithTags(["Old"], { readError: "xattr: [Errno 5] Input/output error" }) };
		const harness = createHarness(files);
		const outcome = await harness.client.assignTags({ paths: ["/qa/racy.txt"], tags: ["New"] });
		expect(outcome.status === "ok" && outcome.failed.map((entry) => entry.path)).toEqual(["/qa/racy.txt"]);
		expect(harness.writes()).toEqual([]);
		expect(storedTags(files["/qa/racy.txt"])).toEqual(["Old"]);
	});

	it("rejects symbolic links before reading or writing and leaves the target untouched", async () => {
		const files = {
			"/qa/link.txt": fileWithTags(["Old"], { symlink: true }),
			"/qa/target.txt": fileWithTags(["Old"]),
		};
		const harness = createHarness(files);
		const outcome = await harness.client.assignTags({ paths: ["/qa/link.txt"], tags: ["New"] });
		expect(outcome.status === "ok" && outcome.failed.map((entry) => entry.path)).toEqual(["/qa/link.txt"]);
		expect(outcome.status === "ok" && outcome.ok).toEqual([]);
		expect(harness.lstatCalls).toEqual(["/qa/link.txt"]);
		expect(harness.calls).toEqual([]);
		expect(storedTags(files["/qa/target.txt"])).toEqual(["Old"]);
	});

	it("preserves existing tags, color suffixes and other extended attributes", async () => {
		const files = { "/qa/doc.txt": fileWithTags(["이사\n6", "Move", "Plain\n0"]) };
		const harness = createHarness(files);
		const outcome = await harness.client.assignTags({ paths: ["/qa/doc.txt"], tags: ["move", "이사", "Archive"] });
		expect(outcome).toEqual({ status: "ok", ok: ["/qa/doc.txt"], unchanged: [], failed: [] });
		expect(storedTags(files["/qa/doc.txt"])).toEqual(["이사\n6", "Move", "Plain\n0", "Archive"]);
		expect(files["/qa/doc.txt"].xattrs.get(QUARANTINE)).toEqual(encoder.encode("0081;quarantine"));
		expect(harness.writes().map((call) => call.args.slice(0, 3))).toEqual([["-w", "-x", FINDER_TAGS_XATTR]]);
	});

	it.each([
		["non-string array", [1, "A"]],
		["non-array value", { name: "A" }],
		["malformed stored tag", ["A\n8"]],
	])("refuses to overwrite a %s", async (_label, stored) => {
		const files = { "/qa/bad.txt": fileWithTags(stored) };
		const harness = createHarness(files);
		const outcome = await harness.client.assignTags({ paths: ["/qa/bad.txt"], tags: ["New"] });
		expect(outcome.status === "ok" && outcome.failed.map((entry) => entry.path)).toEqual(["/qa/bad.txt"]);
		expect(harness.writes()).toEqual([]);
		expect(storedTags(files["/qa/bad.txt"])).toEqual(stored);
	});

	it("refuses to overwrite an attribute that plutil cannot decode", async () => {
		const corrupt = encoder.encode("garbage");
		const files = { "/qa/corrupt.txt": fileWithoutTags() };
		files["/qa/corrupt.txt"].xattrs.set(FINDER_TAGS_XATTR, corrupt);
		const harness = createHarness(files);
		const outcome = await harness.client.assignTags({ paths: ["/qa/corrupt.txt"], tags: ["New"] });
		expect(outcome.status === "ok" && outcome.failed.map((entry) => entry.path)).toEqual(["/qa/corrupt.txt"]);
		expect(outcome.status === "ok" && outcome.failed[0]?.reason).toContain("Property List error");
		expect(harness.writes()).toEqual([]);
		expect(files["/qa/corrupt.txt"].xattrs.get(FINDER_TAGS_XATTR)).toEqual(corrupt);
	});

	it("rejects more than MAX_PATHS_PER_CALL paths counted before de-duplication", async () => {
		const harness = createHarness({ "/qa/a.txt": fileWithoutTags() });
		const paths = Array.from({ length: MAX_PATHS_PER_CALL + 1 }, () => "/qa/a.txt");
		await expect(harness.client.assignTags({ paths, tags: ["New"] })).rejects.toThrow(TypeError);
		expect(harness.calls).toEqual([]);
		expect(harness.lstatCalls).toEqual([]);
	});

	it.each([
		["empty paths", { paths: [], tags: ["A"] }],
		["empty tags", { paths: ["/qa/a.txt"], tags: [] }],
		["invalid tag", { paths: ["/qa/a.txt"], tags: ["A", "B\nC"] }],
	])("rejects the whole request for %s", async (_label, request) => {
		const harness = createHarness({ "/qa/a.txt": fileWithoutTags() });
		await expect(harness.client.assignTags(request)).rejects.toThrow(TypeError);
		expect(harness.calls).toEqual([]);
		expect(harness.lstatCalls).toEqual([]);
	});

	it("de-duplicates normalized paths and runs one read-modify-write per path", async () => {
		const files = { "/qa/a.txt": fileWithoutTags() };
		const harness = createHarness(files);
		const outcome = await harness.client.assignTags({
			paths: Array.from({ length: MAX_PATHS_PER_CALL }, (_, index) =>
				index % 2 === 0 ? "/qa/a.txt" : "/qa//./a.txt",
			),
			tags: ["New"],
		});
		expect(outcome).toEqual({ status: "ok", ok: ["/qa/a.txt"], unchanged: [], failed: [] });
		expect(harness.lstatCalls).toEqual(["/qa/a.txt"]);
		expect(harness.writes()).toHaveLength(1);
	});

	it("rejects traversal before inspecting the path while handling other targets", async () => {
		const invalid = "/Users/me/missing/../a.txt";
		const harness = createHarness({ "/valid": fileWithoutTags() });
		const failure = { path: invalid, reason: `Refusing path with parent traversal (..): ${invalid}` };
		expect(await harness.client.assignTags({ paths: [invalid], tags: ["A"] })).toMatchObject({ failed: [failure] });
		expect(harness.calls).toHaveLength(0);
		expect(harness.lstatCalls).toHaveLength(0);
		expect(await harness.client.assignTags({ paths: [invalid, "/valid"], tags: ["A"] })).toEqual({
			status: "ok",
			ok: ["/valid"],
			unchanged: [],
			failed: [failure],
		});
	});

	it("preserves existing suffixes and applies color only to additions", async () => {
		const original = [`${"이사".normalize("NFD")}\n3`, "Plain"];
		const file = fileWithTags(original);
		const harness = createHarness({ "/a": file });
		const request = { paths: ["/a"], tags: ["이사", "plain"], color: 0 } as const;
		for (const color of [-1, 0.5, 8]) {
			await expect(harness.client.assignTags({ ...request, color: color as 0 })).rejects.toThrow(TypeError);
		}
		expect(harness.calls).toHaveLength(0);
		expect(harness.lstatCalls).toHaveLength(0);
		expect(await harness.client.assignTags(request)).toMatchObject({ unchanged: ["/a"] });
		expect(harness.writes()).toHaveLength(0);
		await harness.client.assignTags({ ...request, tags: ["New"] });
		expect(storedTags(file)).toEqual([...original, "New\n0"]);
		expect(harness.writes()).toHaveLength(1);
	});

	it("fails relative paths individually while processing absolute ones", async () => {
		const files = { "/qa/a.txt": fileWithoutTags() };
		const harness = createHarness(files);
		const outcome = await harness.client.assignTags({ paths: ["relative.txt", "/qa/a.txt"], tags: ["New"] });
		expect(outcome.status === "ok" && outcome.ok).toEqual(["/qa/a.txt"]);
		expect(outcome.status === "ok" && outcome.failed.map((entry) => entry.path)).toEqual(["relative.txt"]);
		expect(harness.touched("relative.txt")).toEqual([]);
	});

	it("reports missing files with the OS error and keeps every path in exactly one bucket", async () => {
		const files = { "/qa/a.txt": fileWithoutTags(), "/qa/b.txt": fileWithTags(["New"]) };
		const harness = createHarness(files);
		const outcome = await harness.client.assignTags({
			paths: ["/qa/a.txt", "/qa/missing.txt", "/qa/b.txt"],
			tags: ["New"],
		});
		expect(outcome.status).toBe("ok");
		if (outcome.status !== "ok") return;
		expect(outcome.ok).toEqual(["/qa/a.txt"]);
		expect(outcome.unchanged).toEqual(["/qa/b.txt"]);
		expect(outcome.failed.map((entry) => entry.path)).toEqual(["/qa/missing.txt"]);
		expect(outcome.failed[0]?.reason).toContain("ENOENT");
		expect(outcome.failed[0]?.reason).toContain("/qa/missing.txt");
	});

	it("limits concurrent read-modify-write work to four paths", async () => {
		const files: Record<string, FakeFile> = {};
		for (let index = 0; index < 12; index += 1) files[`/qa/${index}.txt`] = fileWithoutTags();
		const harness = createHarness(files);
		const outcome = await harness.client.assignTags({ paths: Object.keys(files), tags: ["New"] });
		expect(outcome.status === "ok" && outcome.ok).toHaveLength(12);
		expect(FINDER_TAGS_CONCURRENCY).toBe(4);
		expect(harness.maxActive()).toBeLessThanOrEqual(4);
		expect(harness.maxActive()).toBeGreaterThan(1);
	});
});

describe.skipIf(process.platform === "win32")("FinderTagsClient.searchTags", () => {
	it("searches the default Spotlight scope with an any-match predicate", async () => {
		const harness = createHarness({}, () => nul(["/Users/me/a.txt", "/Users/me/b"]));
		const outcome = await harness.client.searchTags({ tags: ["Move", 'x"*'] });
		expect(outcome).toEqual({ status: "ok", paths: ["/Users/me/a.txt", "/Users/me/b"], truncated: false });
		expect(harness.calls).toEqual([
			{
				executable: MDFIND_EXECUTABLE,
				args: ["-0", '(kMDItemUserTags == "Move"c || kMDItemUserTags == "x\\"\\*"c)'],
				stdin: undefined,
			},
		]);
	});

	it("narrows with -onlyin as a separate argument and applies kind and match", async () => {
		const harness = createHarness({ "/Users/me/Docs": fileWithoutTags({ directory: true }) }, () => nul([]));
		await harness.client.searchTags({ tags: ["A", "B"], match: "all", kind: "folders", scope: "/Users/me/Docs/" });
		await harness.client.searchTags({ tags: ["A"], kind: "files", scope: "/Users/me/Docs" });
		expect(harness.calls.map((call) => call.args)).toEqual([
			[
				"-0",
				"-onlyin",
				"/Users/me/Docs",
				'(kMDItemUserTags == "A"c && kMDItemUserTags == "B"c) && kMDItemContentType == "public.folder"',
			],
			["-0", "-onlyin", "/Users/me/Docs", '(kMDItemUserTags == "A"c) && kMDItemContentType != "public.folder"'],
		]);
	});

	it("does not retry globally when a scoped search fails", async () => {
		const harness = createHarness({ "/Volumes/Gone": fileWithoutTags({ directory: true }) }, () =>
			result("", "mdfind: scope unavailable", 1),
		);
		await expect(harness.client.searchTags({ tags: ["A"], scope: "/Volumes/Gone" })).rejects.toThrow(
			"mdfind: scope unavailable",
		);
		expect(harness.calls).toHaveLength(1);
		expect(harness.calls[0]?.args).toContain("-onlyin");
	});

	it("filters by literal case-insensitive file name before applying maxResults", async () => {
		const harness = createHarness({}, () =>
			nul(["/d/Report-1.pdf", "/d/notes.txt", "/d/report*2.pdf", "/d/REPORT-3.pdf", "/d/report-1.pdf"]),
		);
		const outcome = await harness.client.searchTags({ tags: ["A"], filename: "report-", maxResults: 2 });
		expect(outcome).toEqual({ status: "ok", paths: ["/d/Report-1.pdf", "/d/REPORT-3.pdf"], truncated: true });
		const literal = await harness.client.searchTags({ tags: ["A"], filename: "T*2" });
		expect(literal).toEqual({ status: "ok", paths: ["/d/report*2.pdf"], truncated: false });
		const exact = await harness.client.searchTags({ tags: ["A"], filename: "report-", maxResults: 3 });
		expect(exact).toEqual({
			status: "ok",
			paths: ["/d/Report-1.pdf", "/d/REPORT-3.pdf", "/d/report-1.pdf"],
			truncated: false,
		});
	});

	it("caps results at MAX_SEARCH_RESULTS by default", async () => {
		const many = Array.from({ length: MAX_SEARCH_RESULTS + 1 }, (_, index) => `/d/${index}`);
		const harness = createHarness({}, () => nul(many));
		const outcome = await harness.client.searchTags({ tags: ["A"] });
		expect(outcome.status === "ok" && outcome.paths).toHaveLength(MAX_SEARCH_RESULTS);
		expect(outcome.status === "ok" && outcome.truncated).toBe(true);
	});

	it.each([
		["empty tags", { tags: [] }],
		["invalid tag", { tags: ["A\0"] }],
		["zero maxResults", { tags: ["A"], maxResults: 0 }],
		["too many maxResults", { tags: ["A"], maxResults: MAX_SEARCH_RESULTS + 1 }],
		["fractional maxResults", { tags: ["A"], maxResults: 1.5 }],
		["relative scope", { tags: ["A"], scope: "Docs" }],
	])("rejects %s without running mdfind", async (_label, request) => {
		const harness = createHarness({});
		await expect(harness.client.searchTags(request)).rejects.toThrow(TypeError);
		expect(harness.calls).toEqual([]);
	});
});

describe.skipIf(process.platform === "win32")("FinderTagsClient.listTags", () => {
	it("aggregates tag names, unique path counts and suffix colors within a scope", async () => {
		const files = {
			"/s": fileWithoutTags({ directory: true }),
			"/s/a.txt": fileWithTags(["Move\n4", "이사\n6", "Plain"]),
			"/s/b.txt": fileWithTags(["move\n2", "MOVE\n4", "Zero\n0"]),
			"/s/c.txt": fileWithTags(["이사".normalize("NFD")]),
			"/s/bad.txt": fileWithTags([1]),
		};
		const harness = createHarness(files, () => result("/s/a.txt\0/s/b.txt\0/s/c.txt\0/s/a.txt\0/s/bad.txt\0"));
		const outcome = await harness.client.listTags({ scope: "/s" });
		expect(outcome).toEqual({
			status: "ok",
			colorSource: "file-suffix",
			failed: [],
			tags: [
				{ name: "Move", count: 2, colors: [2, 4] },
				{ name: "이사", count: 2, colors: [6] },
				{ name: "Plain", count: 1, colors: [] },
				{ name: "Zero", count: 1, colors: [0] },
			],
		});
		expect(harness.calls[0]).toEqual({
			executable: MDFIND_EXECUTABLE,
			args: ["-0", "-onlyin", "/s", 'kMDItemUserTags == "*"'],
			stdin: undefined,
		});
		expect(harness.writes()).toEqual([]);
	});

	it.each(["/d/missing/../a", "/missing", "/file"])("rejects invalid scope %s before mdfind", async (scope) => {
		const harness = createHarness({ "/file": fileWithoutTags() });
		await expect(harness.client.listTags({ scope })).rejects.toThrow(scope.includes("..") ? TypeError : Error);
		await expect(harness.client.searchTags({ scope, tags: ["A"] })).rejects.toThrow(
			scope.includes("..") ? TypeError : Error,
		);
		expect(harness.calls).toHaveLength(0);
	});

	it("returns partial read failures and throws when every read fails", async () => {
		const files = {
			"/a": fileWithTags(["A"]),
			"/denied": fileWithTags([], { readError: "EACCES" }),
			"/bad": fileWithTags({}),
		};
		const paths = ["/a", "/denied", "/bad"];
		const harness = createHarness(files, () => nul(paths));
		expect(await harness.client.listTags()).toEqual({
			status: "ok",
			colorSource: "file-suffix",
			tags: [{ name: "A", count: 1, colors: [] }],
			failed: [
				{ path: "/denied", reason: "/usr/bin/xattr exited with code 1: EACCES" },
				{ path: "/bad", reason: "Expected a Finder tag array" },
			],
		});
		paths.shift();
		await expect(harness.client.listTags()).rejects.toThrow(/\/denied.*EACCES/);
	});

	it("uses the default Spotlight scope when scope is omitted", async () => {
		const harness = createHarness({}, () => result());
		await expect(harness.client.listTags({})).resolves.toEqual({
			status: "ok",
			colorSource: "file-suffix",
			failed: [],
			tags: [],
		});
		expect(harness.calls.map((call) => call.args)).toEqual([["-0", 'kMDItemUserTags == "*"']]);
	});
});
