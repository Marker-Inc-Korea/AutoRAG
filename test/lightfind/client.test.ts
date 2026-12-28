import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { resolveConfig } from "../../src/cli/config.ts";
import {
	adaptiveLightFindConcurrency,
	adaptiveLightFindPriority,
	buildLightFindIndexArgs,
	buildLightFindRefreshArgs,
	buildLightFindSearchArgs,
	buildLightFindWatchArgs,
	DEFAULT_LIGHTFIND_EXCLUDE_NAMES,
	defaultLightFindExcludes,
	LightFindClient,
	type LightFindRunner,
	lightfindBinaryCandidates,
	lightfindSocketPath,
	parseLightFindJsonLines,
	parseLightFindStats,
	walkFileSearch,
} from "../../src/lightfind/index.ts";

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
	const dir = mkdtempSync(join(tmpdir(), prefix));
	tempDirs.push(dir);
	return dir;
}

afterEach(() => {
	while (tempDirs.length > 0) {
		const dir = tempDirs.pop()!;
		rmSync(dir, { recursive: true, force: true });
	}
});

describe("lightfind helpers", () => {
	it("computes short unix socket path and workspace-local windows socket path", () => {
		const unixSock = lightfindSocketPath("/tmp/ws/.autorag/lightfind/lightfind.lfdb", "darwin");
		expect(unixSock.startsWith("/tmp/autorag-lightfind-")).toBe(true);
		expect(unixSock.endsWith(".sock")).toBe(true);

		const winSock = lightfindSocketPath("/tmp/ws/.autorag/lightfind/lightfind.lfdb", "win32");
		expect(winSock).toBe(join("/tmp/ws/.autorag/lightfind", "lightfind.sock"));
	});

	it("orders binary lookup candidates as specified", () => {
		expect(lightfindBinaryCandidates("/custom/lightfind", "darwin", "/env/lightfind", "/Users/alice")).toEqual([
			"/custom/lightfind",
		]);
		expect(lightfindBinaryCandidates(undefined, "darwin", "/env/lightfind", "/Users/alice")).toEqual([
			"/env/lightfind",
			"lightfind",
			"/opt/homebrew/bin/lightfind",
			"/usr/local/bin/lightfind",
			"/usr/bin/lightfind",
			join("/Users/alice", ".cargo", "bin", "lightfind"),
		]);
		expect(lightfindBinaryCandidates(undefined, "win32", undefined, "C:\\Users\\alice").at(-1)).toBe(
			join("C:\\Users\\alice", ".cargo", "bin", "lightfind.exe"),
		);
	});

	it("builds search, index, and refresh CLI arguments", () => {
		const searchArgs = buildLightFindSearchArgs("/db.lfdb", "/tmp/a.sock", {
			query: "report",
			regex: true,
			matchCase: true,
			matchPath: true,
			kind: "files",
			path: "/docs/q4",
			sort: "date-modified-descending",
			maxResults: 25,
		});
		expect(searchArgs).toEqual([
			"search",
			"--db",
			"/db.lfdb",
			"--socket",
			"/tmp/a.sock",
			"--json",
			"-r",
			"-c",
			"-p",
			"-f",
			"--sort",
			"mtime",
			"--desc",
			"--scope",
			"/docs/q4",
			"--limit",
			"1000",
			"--",
			"report",
		]);

		const expectedConcurrency = String(adaptiveLightFindConcurrency());
		expect(buildLightFindIndexArgs("/db.lfdb", ["/a", "/b"], ["/a/secret"])).toEqual([
			"index",
			"--db",
			"/db.lfdb",
			"--concurrency",
			expectedConcurrency,
			"--include",
			"/a",
			"--include",
			"/b",
			"--exclude-path",
			"/a/secret",
		]);

		expect(buildLightFindRefreshArgs("/db.lfdb", ["/a/secret"])).toEqual([
			"refresh",
			"--db",
			"/db.lfdb",
			"--concurrency",
			expectedConcurrency,
			"--exclude-path",
			"/a/secret",
			"--json",
		]);

		expect(buildLightFindRefreshArgs("/db.lfdb", ["/a/secret"], { includeFolders: ["/a", "/b"] })).toEqual([
			"refresh",
			"--db",
			"/db.lfdb",
			"--concurrency",
			expectedConcurrency,
			"--include",
			"/a",
			"--include",
			"/b",
			"--exclude-path",
			"/a/secret",
			"--json",
		]);

		expect(buildLightFindWatchArgs("/db.lfdb", "/tmp/a.sock")).toEqual([
			"watch",
			"--db",
			"/db.lfdb",
			"--socket",
			"/tmp/a.sock",
			"--quiet",
		]);
		expect(buildLightFindWatchArgs("/db.lfdb", "/tmp/a.sock", { excludeFromFile: "/ws/watch-excludes.txt" })).toEqual(
			[
				"watch",
				"--db",
				"/db.lfdb",
				"--socket",
				"/tmp/a.sock",
				"--exclude-from",
				"/ws/watch-excludes.txt",
				"--quiet",
			],
		);
	});

	it("parses JSON lines search output and stats JSON", () => {
		const parsed = parseLightFindJsonLines(
			[
				JSON.stringify({ path: "/docs/a.pdf", name: "a.pdf", type: "file", size: 42, mtime: 1_700_000_000 }),
				JSON.stringify({ path: "/docs/sub", name: "sub", type: "folder", size: 0, mtime: 1_700_000_010 }),
				JSON.stringify({ done: true, total: 2 }),
			].join("\n"),
		);
		expect(parsed.total).toBe(2);
		expect(parsed.entries).toHaveLength(2);
		expect(parsed.entries[0]).toMatchObject({ path: "/docs/a.pdf", name: "a.pdf", type: "file", size: 42 });
		expect(parsed.entries[1]).toMatchObject({ path: "/docs/sub", name: "sub", type: "folder" });

		const stats = parseLightFindStats(
			JSON.stringify({ db: "/db.lfdb", live: true, files: 10, folders: 3, delta: 1, includes: ["/docs"] }),
		);
		expect(stats).toEqual({ files: 10, folders: 3, live: true, delta: 1, includes: ["/docs"] });
	});

	it("scales lightfind concurrency and process priority across hardware tiers", () => {
		const GiB = 1024 ** 3;
		expect(adaptiveLightFindConcurrency(4, 8 * GiB)).toBe(2);
		expect(adaptiveLightFindConcurrency(8, 16 * GiB)).toBe(4);
		expect(adaptiveLightFindConcurrency(12, 32 * GiB)).toBe(6);
		expect(adaptiveLightFindConcurrency(16, 64 * GiB)).toBe(8);
		expect(adaptiveLightFindConcurrency(32, 128 * GiB)).toBe(12);
		expect(adaptiveLightFindPriority(4, 8 * GiB)).toBeGreaterThan(adaptiveLightFindPriority(16, 64 * GiB));
	});
});

describe("LightFindClient", () => {
	it("supports darwin, linux, and win32 when enabled", () => {
		const root = makeTempDir("autorag-lf-plat-");
		expect(new LightFindClient({ root, folders: [root], platform: "darwin" }).isSupported()).toBe(true);
		expect(new LightFindClient({ root, folders: [root], platform: "linux" }).isSupported()).toBe(true);
		expect(new LightFindClient({ root, folders: [root], platform: "win32" }).isSupported()).toBe(true);
		expect(new LightFindClient({ root, folders: [root], platform: "darwin", enabled: false }).isSupported()).toBe(
			false,
		);
		expect(new LightFindClient({ root, folders: [root], platform: "freebsd" }).isSupported()).toBe(false);
	});

	it("indexes on first run, uses incremental refresh when db and roots match, and falls back to index if refresh is unsupported", async () => {
		const root = makeTempDir("autorag-lf-idx-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const calls: string[][] = [];
		let refreshUnsupported = false;
		const run: LightFindRunner = async (_cmd, args) => {
			calls.push([...args]);
			if (args[0] === "--version") return { code: 0, stdout: "lightfind 0.1.1\n", stderr: "" };
			if (args[0] === "index") {
				const db = args[args.indexOf("--db") + 1]!;
				mkdirSync(join(root, ".autorag", "lightfind"), { recursive: true });
				writeFileSync(db, "lfdb");
				return { code: 0, stdout: JSON.stringify({ indexed: true }), stderr: "" };
			}
			if (args[0] === "refresh") {
				if (refreshUnsupported) {
					return { code: 2, stdout: "", stderr: "error: unrecognized subcommand 'refresh'" };
				}
				return { code: 0, stdout: JSON.stringify({ refreshed: true }), stderr: "" };
			}
			if (args[0] === "stats") {
				return {
					code: 0,
					stdout: JSON.stringify({ live: false, files: 5, folders: 2, delta: 0, includes: [docs] }),
					stderr: "",
				};
			}
			return { code: 1, stdout: "", stderr: "unexpected" };
		};

		const client = new LightFindClient({
			root,
			folders: [docs],
			binaryPath: "/fake/lightfind",
			watch: false,
			run,
		});

		const first = await client.index();
		expect(first).toEqual({ ok: true, indexedFolders: [docs], indexedItems: 7, watchLive: undefined });
		expect(calls.some((c) => c[0] === "index")).toBe(true);
		expect(existsSync(join(root, ".autorag", "lightfind", "lightfind.lfdb"))).toBe(true);

		calls.length = 0;
		const second = await client.index();
		expect(second).toEqual({ ok: true, indexedFolders: [docs], indexedItems: 7, watchLive: undefined });
		expect(calls.some((c) => c[0] === "refresh")).toBe(true);
		expect(calls.some((c) => c[0] === "index")).toBe(false);

		calls.length = 0;
		refreshUnsupported = true;
		const third = await client.index();
		expect(third).toEqual({ ok: true, indexedFolders: [docs], indexedItems: 7, watchLive: undefined });
		expect(calls.some((c) => c[0] === "refresh")).toBe(true);
		expect(calls.some((c) => c[0] === "index")).toBe(true);
	});

	it("falls back to walkFileSearch when binary is missing", async () => {
		const root = makeTempDir("autorag-lf-walk-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const target = join(docs, "quarterly-budget.txt");
		writeFileSync(target, "hello");

		const client = new LightFindClient({
			root,
			folders: [docs],
			binaryPath: "/missing/lightfind",
			run: async () => ({ code: null, stdout: "", stderr: "ENOENT" }),
		});

		const result = await client.search({ query: "budget" });
		expect(result.ok).toBe(true);
		if (result.ok) {
			expect(result.backend).toBe("walk");
			expect(result.results.map((r) => r.path)).toEqual([target]);
		}
	});

	it.runIf(process.platform === "darwin")(
		"finds files under a folder scope typed in NFC when the folder is stored in NFD",
		async () => {
			const root = realpathSync(makeTempDir("autorag-lf-nfc-"));
			const docs = join(root, "docs");
			const folder = join(docs, "보고서".normalize("NFD"));
			mkdirSync(folder, { recursive: true });
			const target = join(folder, "결산.md".normalize("NFD"));
			const outside = join(docs, "other.md");
			writeFileSync(target, "x");
			writeFileSync(outside, "x");
			mkdirSync(join(root, ".autorag", "lightfind"), { recursive: true });
			writeFileSync(join(root, ".autorag", "lightfind", "lightfind.lfdb"), "lfdb");
			const run: LightFindRunner = async (_cmd, args) => {
				if (args[0] === "--version") return { code: 0, stdout: "lightfind 0.2.0\n", stderr: "" };
				if (args[0] !== "search") return { code: 1, stdout: "", stderr: "unexpected" };
				const scope = args[args.indexOf("--scope") + 1]!;
				const hits = [target, outside].filter((path) => path.startsWith(scope));
				const lines = hits.map((path) => JSON.stringify({ path, name: path, type: "file", size: 1, mtime: 0 }));
				return {
					code: 0,
					stdout: [...lines, JSON.stringify({ done: true, total: hits.length })].join("\n"),
					stderr: "",
				};
			};
			const client = new LightFindClient({
				root,
				folders: [docs],
				binaryPath: "/fake/lightfind",
				watch: false,
				run,
			});

			const result = await client.search({ query: "md", path: join(docs, "보고서".normalize("NFC")) });

			expect(result.ok).toBe(true);
			if (result.ok) {
				expect(result.backend).toBe("lightfind");
				expect(result.results.map((r) => r.path)).toEqual([target]);
			}
		},
	);

	it("walk matches NFC queries and folder scopes against NFD names", async () => {
		const root = makeTempDir("autorag-lf-walk-nfc-");
		const folder = join(root, "보고서".normalize("NFD"));
		mkdirSync(folder, { recursive: true });
		const target = join(folder, "결산.md".normalize("NFD"));
		writeFileSync(target, "x");
		writeFileSync(join(root, "결산-other.md".normalize("NFD")), "x");

		const walked = await walkFileSearch([root], {
			query: "결산".normalize("NFC"),
			path: join(root, "보고서".normalize("NFC")),
		});

		expect(walked.entries.map((entry) => entry.path)).toEqual([target]);
	});

	it("maps legacy fsearch and everything config fields to lightfind without throwing", () => {
		const root = makeTempDir("autorag-lf-cfg-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const cfgFsearch = join(root, "cfg-fsearch.json");
		writeFileSync(
			cfgFsearch,
			JSON.stringify({ searchPaths: [docs], workspacePath: root, fsearch: { watch: false, timeoutMs: 5000 } }),
		);
		const resolvedFsearch = resolveConfig({ flags: { config: cfgFsearch }, cwd: root });
		expect(resolvedFsearch.lightfind).toEqual({ watch: false, timeoutMs: 5000 });

		const cfgEverything = join(root, "cfg-everything.json");
		writeFileSync(cfgEverything, JSON.stringify({ searchPaths: [docs], workspacePath: root, everything: false }));
		const resolvedEverything = resolveConfig({ flags: { config: cfgEverything }, cwd: root });
		expect(resolvedEverything.lightfind).toBe(false);
	});

	it("persists watch-excludes.txt and passes --exclude-from when launching watch", async () => {
		const root = makeTempDir("autorag-lf-watch-ex-");
		const docs = join(root, "docs");
		const secret = join(docs, "secret");
		mkdirSync(secret, { recursive: true });
		let live = false;
		const launched: string[][] = [];

		const client = new LightFindClient({
			root,
			folders: [docs],
			excludeFolders: [secret],
			binaryPath: "/fake/lightfind",
			watch: true,
			run: async (_cmd, args) => {
				if (args[0] === "--version") return { code: 0, stdout: "lightfind 0.2.0\n", stderr: "" };
				if (args[0] === "index") {
					const db = args[args.indexOf("--db") + 1]!;
					mkdirSync(join(root, ".autorag", "lightfind"), { recursive: true });
					writeFileSync(db, "lfdb");
					return { code: 0, stdout: "indexed\n", stderr: "" };
				}
				if (args[0] === "stats") {
					return {
						code: 0,
						stdout: JSON.stringify({ live, files: 1, folders: 1, delta: 0, includes: [docs] }),
						stderr: "",
					};
				}
				return { code: 0, stdout: "", stderr: "" };
			},
			launch: (_cmd, args) => {
				launched.push([...args]);
				live = true;
				return 99999;
			},
			isProcessAlive: () => false,
		});

		const indexed = await client.index();
		expect(indexed.ok).toBe(true);
		expect(launched).toHaveLength(1);
		const watchArgs = launched[0]!;
		const exIdx = watchArgs.indexOf("--exclude-from");
		expect(exIdx).toBeGreaterThan(0);
		const exFile = watchArgs[exIdx + 1]!;
		expect(existsSync(exFile)).toBe(true);
		const content = readFileSync(exFile, "utf8");
		expect(content).toContain(join(root, ".autorag"));
		expect(content).toContain(secret);
		expect(content).toContain("node_modules");
		expect(content).toContain(".git");
		expect(content).toContain(".Spotlight-V100");
		expect(content).toContain("$RECYCLE.BIN");
	});

	it("builds default platform and external-drive excludes while preserving cloud storage and explicit roots", async () => {
		const mac = defaultLightFindExcludes("darwin", "/Users/alice");
		expect(mac.names).toContain("node_modules");
		expect(mac.names).toContain(".git");
		expect(mac.names).toContain(".Spotlight-V100");
		expect(mac.names).toContain("$RECYCLE.BIN");
		expect(mac.paths).toContain("/Users/alice/Library/Caches");
		expect(mac.paths).not.toContain("/Users/alice/Library/CloudStorage");
		expect(mac.paths).not.toContain("/Users/alice/Library/Mobile Documents");

		const win = defaultLightFindExcludes("win32", "C:\\Users\\alice", { SystemDrive: "C:" });
		expect(win.paths).toContain("C:\\Windows");
		expect(win.paths).toContain("C:\\Program Files");
		expect(win.paths).toContain("C:\\Users\\alice\\AppData");

		const root = makeTempDir("autorag-lf-explicit-root-");
		const explicitExcluded = "/opt/team-docs";
		const calls: string[][] = [];
		const client = new LightFindClient({
			root,
			folders: [explicitExcluded],
			platform: "darwin",
			binaryPath: "/fake/lightfind",
			watch: false,
			run: async (_cmd, args) => {
				calls.push([...args]);
				if (args[0] === "--version") return { code: 0, stdout: "lightfind 0.2.3\n", stderr: "" };
				if (args[0] === "index") {
					const db = args[args.indexOf("--db") + 1]!;
					mkdirSync(join(root, ".autorag", "lightfind"), { recursive: true });
					writeFileSync(db, "lfdb");
					return { code: 0, stdout: "indexed", stderr: "" };
				}
				if (args[0] === "stats") {
					return {
						code: 0,
						stdout: JSON.stringify({ live: false, files: 1, folders: 1, delta: 0, includes: [explicitExcluded] }),
						stderr: "",
					};
				}
				return { code: 1, stdout: "", stderr: "unexpected" };
			},
		});

		expect((await client.index()).ok).toBe(true);
		const indexCall = calls.find((c) => c[0] === "index")!;
		if (process.platform !== "win32") expect(indexCall).not.toContain("/opt");
		expect(indexCall).toContain("--exclude-name");
		expect(indexCall).toContain("node_modules");
		expect(DEFAULT_LIGHTFIND_EXCLUDE_NAMES).toContain(".git");
	});

	it("preserves a superset root index via incremental refresh instead of downgrading to full index", async () => {
		const root = makeTempDir("autorag-lf-superset-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		mkdirSync(join(root, ".autorag", "lightfind"), { recursive: true });
		writeFileSync(join(root, ".autorag", "lightfind", "lightfind.lfdb"), "lfdb");

		const calls: string[][] = [];
		const client = new LightFindClient({
			root,
			folders: [docs],
			binaryPath: "/fake/lightfind",
			watch: false,
			run: async (_cmd, args) => {
				calls.push([...args]);
				if (args[0] === "--version") return { code: 0, stdout: "lightfind 0.2.2\n", stderr: "" };
				if (args[0] === "stats") {
					return {
						code: 0,
						stdout: JSON.stringify({ live: false, files: 100, folders: 10, delta: 0, includes: [root] }),
						stderr: "",
					};
				}
				if (args[0] === "refresh") {
					return { code: 0, stdout: JSON.stringify({ rewritten: false }), stderr: "" };
				}
				return { code: 1, stdout: "", stderr: "unexpected" };
			},
		});

		const res = await client.index();
		expect(res.ok).toBe(true);
		const refreshCall = calls.find((c) => c[0] === "refresh");
		expect(refreshCall).toBeDefined();
		expect(refreshCall).not.toContain("--include");
		expect(refreshCall).toContain("--concurrency");
		expect(calls.some((c) => c[0] === "index")).toBe(false);
	});

	it("uses refresh --include when roots expand and falls back to index on older binaries", async () => {
		const root = makeTempDir("autorag-lf-expand-");
		const docsA = join(root, "a");
		const docsB = join(root, "b");
		mkdirSync(docsA, { recursive: true });
		mkdirSync(docsB, { recursive: true });
		mkdirSync(join(root, ".autorag", "lightfind"), { recursive: true });
		writeFileSync(join(root, ".autorag", "lightfind", "lightfind.lfdb"), "lfdb");

		let rejectIncludeOnRefresh = false;
		const calls: string[][] = [];
		const client = new LightFindClient({
			root,
			folders: [docsA, docsB],
			binaryPath: "/fake/lightfind",
			watch: false,
			run: async (_cmd, args) => {
				calls.push([...args]);
				if (args[0] === "--version") return { code: 0, stdout: "lightfind 0.2.2\n", stderr: "" };
				if (args[0] === "stats") {
					return {
						code: 0,
						stdout: JSON.stringify({ live: false, files: 10, folders: 2, delta: 0, includes: [docsA] }),
						stderr: "",
					};
				}
				if (args[0] === "refresh") {
					if (rejectIncludeOnRefresh && args.includes("--include")) {
						return { code: 2, stdout: "", stderr: "error: unexpected argument '--include' found" };
					}
					return { code: 0, stdout: JSON.stringify({ rewritten: true }), stderr: "" };
				}
				if (args[0] === "index") {
					return { code: 0, stdout: "indexed", stderr: "" };
				}
				return { code: 1, stdout: "", stderr: "unexpected" };
			},
		});

		const first = await client.index();
		expect(first.ok).toBe(true);
		const refreshCall = calls.find((c) => c[0] === "refresh");
		expect(refreshCall).toContain("--include");
		expect(refreshCall).toContain(docsB);
		expect(calls.some((c) => c[0] === "index")).toBe(false);

		calls.length = 0;
		rejectIncludeOnRefresh = true;
		const second = await client.index();
		expect(second.ok).toBe(true);
		expect(calls.some((c) => c[0] === "refresh" && c.includes("--include"))).toBe(true);
		expect(calls.some((c) => c[0] === "index" && c.includes("--concurrency"))).toBe(true);
	});

	it("skips redundant refresh when watch daemon is already live with covering roots and unchanged excludes", async () => {
		const root = makeTempDir("autorag-lf-live-skip-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const stateDir = join(root, ".autorag", "lightfind");
		mkdirSync(stateDir, { recursive: true });
		writeFileSync(join(stateDir, "lightfind.lfdb"), "lfdb");
		const defaults = defaultLightFindExcludes(process.platform);
		const expectedWatchLines = [
			...new Set([join(root, ".autorag"), join(docs, ".autorag"), ...defaults.paths, ...defaults.names]),
		];
		writeFileSync(join(stateDir, "watch-excludes.txt"), `${expectedWatchLines.join("\n")}\n`);

		const calls: string[][] = [];
		const client = new LightFindClient({
			root,
			folders: [docs],
			binaryPath: "/fake/lightfind",
			watch: true,
			run: async (_cmd, args) => {
				calls.push([...args]);
				if (args[0] === "--version") return { code: 0, stdout: "lightfind 0.2.2\n", stderr: "" };
				if (args[0] === "stats") {
					return {
						code: 0,
						stdout: JSON.stringify({ live: true, files: 500, folders: 50, delta: 3, includes: [root] }),
						stderr: "",
					};
				}
				return { code: 1, stdout: "", stderr: "unexpected" };
			},
		});

		const res = await client.index();
		expect(res).toEqual({ ok: true, indexedFolders: [docs], indexedItems: 550, watchLive: true });
		expect(calls.some((c) => c[0] === "refresh" || c[0] === "index")).toBe(false);
	});

	it("updates watch-excludes without running refresh when an external watch daemon is already live on covering roots", async () => {
		const root = makeTempDir("autorag-lf-live-excludes-ext-");
		const docs = join(root, "docs");
		const secret = join(docs, "secret.pdf");
		mkdirSync(docs, { recursive: true });
		const stateDir = join(root, ".autorag", "lightfind");
		mkdirSync(stateDir, { recursive: true });
		writeFileSync(join(stateDir, "lightfind.lfdb"), "lfdb");
		writeFileSync(join(stateDir, "watch-excludes.txt"), `${stateDir}\n`);

		const calls: string[][] = [];
		const launched: string[][] = [];
		const killed: number[] = [];
		const client = new LightFindClient({
			root,
			folders: [docs],
			excludeFolders: [secret],
			binaryPath: "/fake/lightfind",
			watch: true,
			run: async (_cmd, args) => {
				calls.push([...args]);
				if (args[0] === "--version") return { code: 0, stdout: "lightfind 0.2.2\n", stderr: "" };
				if (args[0] === "stats") {
					return {
						code: 0,
						stdout: JSON.stringify({ live: true, files: 500, folders: 50, delta: 3, includes: [root] }),
						stderr: "",
					};
				}
				return { code: 1, stdout: "", stderr: "unexpected" };
			},
			launch: (_cmd, args) => {
				launched.push([...args]);
				return 42424;
			},
			killProcess: (pid) => {
				killed.push(pid);
			},
		});

		const res = await client.index();
		expect(res).toEqual({ ok: true, indexedFolders: [docs], indexedItems: 550, watchLive: true });
		expect(calls.some((c) => c[0] === "refresh" || c[0] === "index")).toBe(false);
		expect(launched).toHaveLength(0);
		expect(killed).toHaveLength(0);
		const updatedExcludes = readFileSync(join(stateDir, "watch-excludes.txt"), "utf8");
		expect(updatedExcludes).toContain(secret);
		expect(updatedExcludes).toContain(join(root, ".autorag"));
	});

	it("restarts its tracked watch daemon with updated watch-excludes instead of running refresh when excludes change", async () => {
		const root = makeTempDir("autorag-lf-live-excludes-owned-");
		const docs = join(root, "docs");
		const secret = join(docs, "secret.pdf");
		mkdirSync(docs, { recursive: true });
		const stateDir = join(root, ".autorag", "lightfind");
		mkdirSync(stateDir, { recursive: true });
		writeFileSync(join(stateDir, "lightfind.lfdb"), "lfdb");
		const defaults = defaultLightFindExcludes(process.platform);
		const expectedWatchLines = [
			...new Set([join(root, ".autorag"), join(docs, ".autorag"), ...defaults.paths, ...defaults.names]),
		];
		writeFileSync(join(stateDir, "watch-excludes.txt"), `${expectedWatchLines.join("\n")}\n`);
		writeFileSync(join(stateDir, "watch.pid"), "11111");

		let live = true;
		const calls: string[][] = [];
		const launched: string[][] = [];
		const killed: number[] = [];
		const client = new LightFindClient({
			root,
			folders: [docs],
			excludeFolders: [secret],
			binaryPath: "/fake/lightfind",
			watch: true,
			pollIntervalMs: 5,
			run: async (_cmd, args) => {
				calls.push([...args]);
				if (args[0] === "--version") return { code: 0, stdout: "lightfind 0.2.2\n", stderr: "" };
				if (args[0] === "stats") {
					return {
						code: 0,
						stdout: JSON.stringify({ live, files: 500, folders: 50, delta: 3, includes: [root] }),
						stderr: "",
					};
				}
				return { code: 1, stdout: "", stderr: "unexpected" };
			},
			isProcessAlive: (pid) => pid === 11111 && live,
			killProcess: (pid) => {
				killed.push(pid);
				live = false;
			},
			launch: (_cmd, args) => {
				launched.push([...args]);
				live = true;
				return 22222;
			},
		});

		const res = await client.index();
		expect(res).toEqual({ ok: true, indexedFolders: [docs], indexedItems: 550, watchLive: true });
		expect(calls.some((c) => c[0] === "refresh" || c[0] === "index")).toBe(false);
		expect(killed).toEqual([11111]);
		expect(launched).toHaveLength(1);
		expect(launched[0]).toContain("--exclude-from");
		expect(readFileSync(join(stateDir, "watch-excludes.txt"), "utf8")).toContain(secret);
		expect(readFileSync(join(stateDir, "watch.pid"), "utf8")).toBe("22222");
	});

	it("starts watch without running a blocking refresh when a populated superset db already covers all roots", async () => {
		const root = makeTempDir("autorag-lf-cold-superset-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const stateDir = join(root, ".autorag", "lightfind");
		mkdirSync(stateDir, { recursive: true });
		writeFileSync(join(stateDir, "lightfind.lfdb"), "lfdb");

		let live = false;
		const calls: string[][] = [];
		const launched: string[][] = [];
		const client = new LightFindClient({
			root,
			folders: [docs],
			binaryPath: "/fake/lightfind",
			watch: true,
			pollIntervalMs: 5,
			run: async (_cmd, args) => {
				calls.push([...args]);
				if (args[0] === "--version") return { code: 0, stdout: "lightfind 0.2.2\n", stderr: "" };
				if (args[0] === "stats") {
					return {
						code: 0,
						stdout: JSON.stringify({ live, files: 1000, folders: 100, delta: 0, includes: [root] }),
						stderr: "",
					};
				}
				return { code: 1, stdout: "", stderr: "unexpected" };
			},
			isProcessAlive: () => false,
			launch: (_cmd, args) => {
				launched.push([...args]);
				live = true;
				return 33333;
			},
		});

		const res = await client.index();
		expect(res).toEqual({ ok: true, indexedFolders: [docs], indexedItems: 1100, watchLive: true });
		expect(calls.some((c) => c[0] === "refresh" || c[0] === "index")).toBe(false);
		expect(launched).toHaveLength(1);
		expect(launched[0]).toContain("--exclude-from");
	});

	it("does not enforce a default global timeout on index or refresh unless indexTimeoutMs is explicitly set", async () => {
		const root = makeTempDir("autorag-lf-no-timeout-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const timeouts = new Map<string, number | undefined>();

		const run: LightFindRunner = async (_cmd, args, timeoutMs) => {
			timeouts.set(args[0] ?? "", timeoutMs);
			if (args[0] === "--version") return { code: 0, stdout: "lightfind 0.2.2\n", stderr: "" };
			if (args[0] === "index") {
				const db = args[args.indexOf("--db") + 1]!;
				mkdirSync(join(root, ".autorag", "lightfind"), { recursive: true });
				writeFileSync(db, "lfdb");
				return { code: 0, stdout: "indexed", stderr: "" };
			}
			if (args[0] === "refresh") {
				return { code: 0, stdout: JSON.stringify({ rewritten: true }), stderr: "" };
			}
			if (args[0] === "stats") {
				return {
					code: 0,
					stdout: JSON.stringify({ live: false, files: 10, folders: 2, delta: 0, includes: [docs] }),
					stderr: "",
				};
			}
			return { code: 1, stdout: "", stderr: "unexpected" };
		};

		const unbounded = new LightFindClient({
			root,
			folders: [docs],
			binaryPath: "/fake/lightfind",
			watch: false,
			run,
		});
		expect((await unbounded.index()).ok).toBe(true);
		expect(timeouts.get("index")).toBeUndefined();
		expect(timeouts.get("stats")).toBeTypeOf("number");

		timeouts.clear();
		expect((await unbounded.index()).ok).toBe(true);
		expect(timeouts.get("refresh")).toBeUndefined();

		timeouts.clear();
		const explicit = new LightFindClient({
			root,
			folders: [docs],
			binaryPath: "/fake/lightfind",
			watch: false,
			indexTimeoutMs: 45_000,
			run,
		});
		expect((await explicit.index()).ok).toBe(true);
		expect(timeouts.get("refresh")).toBe(45_000);
	});

	it("prefers macOS Spotlight over walk when lightfind db is missing and falls back to walk on empty Spotlight", async () => {
		const root = makeTempDir("autorag-lf-spotlight-fallback-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const pdf = join(docs, "q4-budget-report.pdf");
		const txt = join(docs, "q4-budget-notes.txt");
		writeFileSync(pdf, "pdf");
		writeFileSync(txt, "txt");

		const spotlightHitClient = new LightFindClient({
			root,
			folders: [docs],
			platform: "darwin",
			binaryPath: "/fake/lightfind",
			run: async (cmd, args) => {
				if (cmd === "/fake/lightfind" && args[0] === "--version") {
					return { code: 0, stdout: "lightfind 0.2.2\n", stderr: "" };
				}
				if (cmd === "mdfind") {
					return { code: 0, stdout: `${pdf}\n`, stderr: "" };
				}
				return { code: 1, stdout: "", stderr: "unexpected" };
			},
		});

		const spotlightRes = await spotlightHitClient.search({ query: "q4 report", extensions: ["pdf"] });
		expect(spotlightRes.ok).toBe(true);
		if (spotlightRes.ok) {
			expect(spotlightRes.backend).toBe("spotlight");
			expect(spotlightRes.results.map((entry) => entry.path)).toEqual([pdf]);
		}

		const emptySpotlightClient = new LightFindClient({
			root,
			folders: [docs],
			platform: "darwin",
			binaryPath: "/fake/lightfind",
			run: async (cmd, args) => {
				if (cmd === "/fake/lightfind" && args[0] === "--version") {
					return { code: 0, stdout: "lightfind 0.2.2\n", stderr: "" };
				}
				if (cmd === "mdfind") {
					return { code: 0, stdout: "", stderr: "" };
				}
				return { code: 1, stdout: "", stderr: "unexpected" };
			},
		});

		const walkRes = await emptySpotlightClient.search({ query: "q4 budget", extensions: ["pdf"] });
		expect(walkRes.ok).toBe(true);
		if (walkRes.ok) {
			expect(walkRes.backend).toBe("walk");
			expect(walkRes.results.map((entry) => entry.path)).toEqual([pdf]);
		}
	});

	it("translates structured extensions into lightfind ext: query syntax", () => {
		const args = buildLightFindSearchArgs("/db.lfdb", "/tmp/a.sock", {
			query: "budget",
			extensions: ["pdf", ".DOCX"],
		});
		expect(args.at(-1)).toBe("budget ext:pdf;docx");

		const extOnly = buildLightFindSearchArgs("/db.lfdb", "/tmp/a.sock", {
			query: "",
			extensions: ["hwp"],
		});
		expect(extOnly.at(-1)).toBe("ext:hwp");
	});
});

describe("walkFileSearch portable filtering", () => {
	it("matches multi-term AND queries and extensions filter consistently", async () => {
		const root = makeTempDir("autorag-walk-portable-");
		const pdf = join(root, "2026_refund_policy.pdf");
		const txt = join(root, "2026_refund_policy.txt");
		const other = join(root, "2026_budget.pdf");
		writeFileSync(pdf, "a");
		writeFileSync(txt, "b");
		writeFileSync(other, "c");

		const walked = await walkFileSearch([root], {
			query: "refund policy",
			extensions: ["pdf"],
			kind: "files",
		});
		expect(walked.entries.map((entry) => entry.path)).toEqual([pdf]);
	});
});
