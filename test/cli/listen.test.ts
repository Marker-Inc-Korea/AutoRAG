import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AutoRAGAgent, type AutoRAGRefreshResult, type AutoRAGRefreshStatus } from "../../src/agent/agent.ts";
import {
	assertOutUnderSearchPath,
	type ListenAgentFactory,
	runListen,
	runListenWithAgentFactory,
} from "../../src/cli/commands/listen.ts";
import type { CommandContext } from "../../src/cli/commands/types.ts";
import { ConfigError } from "../../src/cli/config.ts";
import { ffmpegAvailable, ffmpegBinaries } from "../../src/minsync/media-support.ts";

const tempDirs: string[] = [];
afterEach(() => {
	while (tempDirs.length > 0) {
		rmSync(tempDirs.pop()!, { recursive: true, force: true });
	}
});

function emptyConfigPath(): string {
	const dir = mkdtempSync(join(tmpdir(), "listen-cli-test-"));
	tempDirs.push(dir);
	const configPath = join(dir, "config.json");
	writeFileSync(configPath, "{}");
	return configPath;
}

const successRefreshStatus: AutoRAGRefreshStatus = {
	state: "success",
	inFlight: false,
	stale: false,
	diagnostics: [],
	components: {},
};

const noopAgentFactory: ListenAgentFactory = () => ({
	startWatchRefresh: () => ({ trigger: () => {}, stop: () => {} }),
	refresh: async () => ({}) as unknown as AutoRAGRefreshResult,
	getRefreshStatus: async () => successRefreshStatus,
});

function makeCtx(flags: CommandContext["flags"]): { ctx: CommandContext; stderr: string[] } {
	const stderr: string[] = [];
	const ctx: CommandContext = {
		positionals: [],
		flags,
		json: false,
		debug: false,
		cwd: process.cwd(),
		stdout: () => {},
		stderr: (line) => {
			stderr.push(line);
		},
	};
	return { ctx, stderr };
}

describe("listen flag validation (before any config resolution)", () => {
	it("exits 2 when --out is missing", async () => {
		const { ctx, stderr } = makeCtx({ file: "recording.m4a" });
		expect(await runListen(ctx)).toBe(2);
		expect(stderr.join("\n")).toContain("--out");
	});

	it("accepts microphone mode without --file and reaches config resolution", async () => {
		const { ctx, stderr } = makeCtx({ out: "transcript.md", config: emptyConfigPath() });
		expect(await runListen(ctx)).toBe(2);
		expect(stderr.join("\n")).toContain("audioParse");
	});

	it("exits 2 when --file and --mic-device are combined", async () => {
		const { ctx, stderr } = makeCtx({ out: "transcript.md", file: "recording.m4a", "mic-device": "default" });
		expect(await runListen(ctx)).toBe(2);
		expect(stderr.join("\n")).toContain("--mic-device");
	});

	it.each(["4", "61", "abc", "7.5", ""])("exits 2 for out-of-range --segment-sec %j", async (value) => {
		const { ctx, stderr } = makeCtx({ out: "transcript.md", file: "recording.m4a", "segment-sec": value });
		expect(await runListen(ctx)).toBe(2);
		expect(stderr.join("\n")).toContain("--segment-sec");
	});

	it("exits 2 when --segment-sec is a boolean flag", async () => {
		const { ctx } = makeCtx({ out: "transcript.md", file: "recording.m4a", "segment-sec": true });
		expect(await runListen(ctx)).toBe(2);
	});
});

describe("listen realtime flag validation (before any config resolution)", () => {
	it("exits 2 when --realtime is combined with --file", async () => {
		const { ctx, stderr } = makeCtx({ out: "transcript.md", realtime: true, file: "recording.m4a" });
		expect(await runListen(ctx)).toBe(2);
		expect(stderr.join("\n")).toContain("--realtime");
	});

	it("exits 2 when --realtime is combined with an explicit --segment-sec", async () => {
		const { ctx, stderr } = makeCtx({ out: "transcript.md", realtime: true, "segment-sec": "5" });
		expect(await runListen(ctx)).toBe(2);
		expect(stderr.join("\n")).toContain("--segment-sec");
	});
});

describe("listen realtime provider resolution", () => {
	function makeRealtimeSetup(audioParse: Record<string, unknown>): {
		dir: string;
		configPath: string;
		restore: () => void;
	} {
		const dir = mkdtempSync(join(tmpdir(), "listen-realtime-test-"));
		tempDirs.push(dir);
		const configPath = join(dir, "config.json");
		writeFileSync(configPath, JSON.stringify({ searchPaths: [dir], audioParse }));
		const envKeys = [
			"AUTORAG_HOME",
			"AUTORAG_CONFIG",
			"ALIBABA_API_KEY",
			"DASHSCOPE_API_KEY",
			"ALIBABA_BASE_URL",
		] as const;
		const saved = new Map(envKeys.map((key) => [key, process.env[key]]));
		process.env.AUTORAG_HOME = join(dir, "home");
		process.env.AUTORAG_CONFIG = configPath;
		delete process.env.ALIBABA_API_KEY;
		delete process.env.DASHSCOPE_API_KEY;
		delete process.env.ALIBABA_BASE_URL;
		const restore = (): void => {
			for (const [key, value] of saved) {
				if (value === undefined) delete process.env[key];
				else process.env[key] = value;
			}
		};
		return { dir, configPath, restore };
	}

	it("exits 2 when the provider is not alibaba", async () => {
		const { dir, configPath, restore } = makeRealtimeSetup({ provider: "inl", baseUrl: "http://127.0.0.1:9" });
		try {
			const { ctx, stderr } = makeCtx({ out: join(dir, "transcript.md"), realtime: true, config: configPath });
			expect(await runListenWithAgentFactory(ctx, noopAgentFactory)).toBe(2);
			expect(stderr.join("\n")).toContain("alibaba");
		} finally {
			restore();
		}
	});

	it("exits 2 when audioParse is disabled", async () => {
		const { dir, configPath, restore } = makeRealtimeSetup({ provider: "alibaba", enabled: false });
		try {
			const { ctx, stderr } = makeCtx({ out: join(dir, "transcript.md"), realtime: true, config: configPath });
			expect(await runListenWithAgentFactory(ctx, noopAgentFactory)).toBe(2);
			expect(stderr.join("\n")).toContain("audioParse");
		} finally {
			restore();
		}
	});

	it("exits 1 naming ALIBABA_API_KEY when no alibaba key is set", async () => {
		const { dir, configPath, restore } = makeRealtimeSetup({ provider: "alibaba" });
		try {
			const { ctx, stderr } = makeCtx({ out: join(dir, "transcript.md"), realtime: true, config: configPath });
			expect(await runListenWithAgentFactory(ctx, noopAgentFactory)).toBe(1);
			expect(stderr.join("\n")).toContain("ALIBABA_API_KEY");
		} finally {
			restore();
		}
	});
});

describe("assertOutUnderSearchPath", () => {
	function makeRoot(): string {
		const dir = mkdtempSync(join(tmpdir(), "listen-guard-test-"));
		tempDirs.push(dir);
		return dir;
	}

	it("accepts an out file under a search path, including not-yet-created subdirectories", () => {
		const root = makeRoot();
		const notes = join(root, "Notes");
		mkdirSync(notes);
		expect(() => assertOutUnderSearchPath(join(notes, "t.md"), [notes], root)).not.toThrow();
		expect(() => assertOutUnderSearchPath(join(notes, "sub", "t.md"), [notes], root)).not.toThrow();
	});

	it("rejects an out file outside every search path", () => {
		const root = makeRoot();
		const notes = join(root, "Notes");
		mkdirSync(notes);
		expect(() => assertOutUnderSearchPath(join(root, "elsewhere", "t.md"), [notes], root)).toThrow(ConfigError);
	});

	it("rejects a sibling directory that shares the search path prefix", () => {
		const root = makeRoot();
		const notes = join(root, "Notes");
		mkdirSync(notes);
		mkdirSync(join(root, "Notes-old"));
		expect(() => assertOutUnderSearchPath(join(root, "Notes-old", "t.md"), [notes], root)).toThrow(ConfigError);
	});

	it("rejects a dangling symlink whose target is outside every search path", () => {
		const root = makeRoot();
		const notes = join(root, "Notes");
		mkdirSync(notes);
		const outside = join(root, "outside");
		mkdirSync(outside);
		symlinkSync(join(outside, "target.md"), join(notes, "link.md"));
		expect(() => assertOutUnderSearchPath(join(notes, "link.md"), [notes], root)).toThrow(ConfigError);
	});

	it("accepts a dangling symlink whose target stays under a search path", () => {
		const root = makeRoot();
		const notes = join(root, "Notes");
		mkdirSync(notes);
		symlinkSync(join(notes, "target.md"), join(notes, "link.md"));
		expect(() => assertOutUnderSearchPath(join(notes, "link.md"), [notes], root)).not.toThrow();
	});

	it("accepts an out file under a symlinked search path in both spellings", () => {
		const root = makeRoot();
		const real = join(root, "real-notes");
		mkdirSync(real);
		const link = join(root, "link-notes");
		symlinkSync(real, link);
		expect(() => assertOutUnderSearchPath(join(link, "t.md"), [link], root)).not.toThrow();
		expect(() => assertOutUnderSearchPath(join(real, "t.md"), [link], root)).not.toThrow();
	});
});

describe("listen spawn failure", () => {
	it("surfaces the spawn ENOENT error verbatim and exits 1", async () => {
		const dir = mkdtempSync(join(tmpdir(), "listen-spawn-test-"));
		tempDirs.push(dir);
		const configPath = join(dir, "config.json");
		const missingFfmpeg = join(dir, "missing-ffmpeg");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [dir],
				audioParse: { provider: "inl", baseUrl: "http://127.0.0.1:9" },
			}),
		);
		const saved = {
			AUTORAG_HOME: process.env.AUTORAG_HOME,
			AUTORAG_CONFIG: process.env.AUTORAG_CONFIG,
			INL_FFMPEG: process.env.INL_FFMPEG,
		};
		process.env.AUTORAG_HOME = join(dir, "home");
		process.env.AUTORAG_CONFIG = configPath;
		process.env.INL_FFMPEG = missingFfmpeg;
		try {
			const { ctx, stderr } = makeCtx({
				out: join(dir, "transcript.md"),
				file: join(dir, "recording.m4a"),
				config: configPath,
			});
			expect(await runListenWithAgentFactory(ctx, noopAgentFactory)).toBe(1);
			expect(stderr.join("\n")).toContain("ENOENT");
			expect(stderr.join("\n")).toContain(missingFfmpeg);
		} finally {
			for (const [key, value] of Object.entries(saved)) {
				if (value === undefined) delete process.env[key];
				else process.env[key] = value;
			}
		}
	});
});

describe.skipIf(!ffmpegAvailable())("listen signal handling (real ffmpeg)", () => {
	it("exits 0 on SIGINT and removes the temp segment folder", async () => {
		const dir = mkdtempSync(join(tmpdir(), "listen-signal-test-"));
		tempDirs.push(dir);
		const docs = join(dir, "docs");
		mkdirSync(docs);
		const tmpRoot = join(dir, "tmp");
		mkdirSync(tmpRoot);
		const { ffmpeg } = ffmpegBinaries();
		const recording = join(dir, "recording.wav");
		execFileSync(ffmpeg, ["-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "1", recording], {
			stdio: "ignore",
		});

		let markRequest: () => void = () => {};
		const requestSeen = new Promise<void>((resolve) => {
			markRequest = resolve;
		});
		const server = createServer((req) => {
			req.resume();
			markRequest();
		});
		await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
		const address = server.address();
		if (address === null || typeof address === "string") throw new Error("expected a TCP address");
		const configPath = join(dir, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [docs],
				audioParse: { provider: "inl", baseUrl: `http://127.0.0.1:${address.port}` },
			}),
		);
		const envKeys = ["AUTORAG_HOME", "AUTORAG_CONFIG", "INL_FFMPEG", "TMPDIR", "TMP", "TEMP"] as const;
		const saved = new Map(envKeys.map((key) => [key, process.env[key]]));
		process.env.AUTORAG_HOME = join(dir, "home");
		process.env.AUTORAG_CONFIG = configPath;
		process.env.INL_FFMPEG = ffmpeg;
		process.env.TMPDIR = tmpRoot;
		process.env.TMP = tmpRoot;
		process.env.TEMP = tmpRoot;
		try {
			const stdout: string[] = [];
			const { ctx } = makeCtx({
				out: join(docs, "transcript.md"),
				file: recording,
				"segment-sec": "5",
				config: configPath,
			});
			ctx.json = true;
			ctx.stdout = (line) => stdout.push(line);
			const running = runListenWithAgentFactory(ctx, noopAgentFactory);
			await requestSeen;
			const segmentDirs = readdirSync(tmpRoot).filter((name) => name.startsWith("autorag-listen-"));
			expect(segmentDirs.length).toBe(1);

			process.emit("SIGINT");

			expect(await running).toBe(0);
			expect(existsSync(join(tmpRoot, segmentDirs[0]!))).toBe(false);
			expect(JSON.parse(stdout[stdout.length - 1]!).indexState).toBe("success");
		} finally {
			for (const [key, value] of saved) {
				if (value === undefined) delete process.env[key];
				else process.env[key] = value;
			}
			server.closeAllConnections();
			await new Promise((resolve) => server.close(resolve));
		}
	}, 60_000);
});

describe("listen built-in indexing", () => {
	function makeSpawnFailureSetup(): { dir: string; configPath: string; restore: () => void } {
		const dir = mkdtempSync(join(tmpdir(), "listen-index-test-"));
		tempDirs.push(dir);
		const configPath = join(dir, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [dir],
				audioParse: { provider: "inl", baseUrl: "http://127.0.0.1:9" },
			}),
		);
		const envKeys = ["AUTORAG_HOME", "AUTORAG_CONFIG", "INL_FFMPEG"] as const;
		const saved = new Map(envKeys.map((key) => [key, process.env[key]]));
		process.env.AUTORAG_HOME = join(dir, "home");
		process.env.AUTORAG_CONFIG = configPath;
		process.env.INL_FFMPEG = join(dir, "missing-ffmpeg");
		const restore = (): void => {
			for (const [key, value] of saved) {
				if (value === undefined) delete process.env[key];
				else process.env[key] = value;
			}
		};
		return { dir, configPath, restore };
	}

	it("starts the watch refresh by default and stops it on exit", async () => {
		const { dir, configPath, restore } = makeSpawnFailureSetup();
		try {
			const events: string[] = [];
			const debounceValues: Array<number | undefined> = [];
			const createAgent: ListenAgentFactory = () => ({
				startWatchRefresh: (options) => {
					events.push("start");
					debounceValues.push(options?.debounceMs);
					return { trigger: () => events.push("trigger"), stop: () => events.push("stop") };
				},
				refresh: async () => {
					events.push("refresh");
					return {} as unknown as AutoRAGRefreshResult;
				},
				getRefreshStatus: async () => successRefreshStatus,
			});
			const stdout: string[] = [];
			const { ctx } = makeCtx({
				out: join(dir, "transcript.md"),
				file: join(dir, "recording.m4a"),
				config: configPath,
			});
			ctx.json = true;
			ctx.stdout = (line) => stdout.push(line);
			expect(await runListenWithAgentFactory(ctx, createAgent)).toBe(1);
			expect(events).toEqual(["start", "trigger", "refresh", "stop"]);
			expect(debounceValues).toEqual([1500]);
			expect(JSON.parse(stdout[0]!).index).toBe(true);
		} finally {
			restore();
		}
	});

	it("surfaces a final refresh error verbatim without changing the exit code", async () => {
		const { dir, configPath, restore } = makeSpawnFailureSetup();
		try {
			const events: string[] = [];
			const createAgent: ListenAgentFactory = () => ({
				startWatchRefresh: () => ({ trigger: () => {}, stop: () => events.push("stop") }),
				refresh: async () => {
					events.push("refresh");
					throw new Error("minsync sync failed: disk full");
				},
				getRefreshStatus: async () => ({
					...successRefreshStatus,
					state: "failed",
					lastError: "minsync sync failed: disk full",
				}),
			});
			const { ctx, stderr } = makeCtx({
				out: join(dir, "transcript.md"),
				file: join(dir, "recording.m4a"),
				config: configPath,
			});
			expect(await runListenWithAgentFactory(ctx, createAgent)).toBe(1);
			expect(events).toEqual(["refresh", "stop"]);
			expect(stderr.filter((line) => line.includes("minsync sync failed: disk full"))).toHaveLength(1);
			expect(stderr.join("\n")).toContain("ENOENT");
		} finally {
			restore();
		}
	});

	it("--no-index skips the final refresh entirely", async () => {
		const { dir, configPath, restore } = makeSpawnFailureSetup();
		try {
			let refreshCalls = 0;
			const createAgent: ListenAgentFactory = () => ({
				startWatchRefresh: () => ({ trigger: () => {}, stop: () => {} }),
				refresh: async () => {
					refreshCalls += 1;
					return {} as unknown as AutoRAGRefreshResult;
				},
				getRefreshStatus: async () => successRefreshStatus,
			});
			const { ctx } = makeCtx({
				out: join(dir, "transcript.md"),
				file: join(dir, "recording.m4a"),
				config: configPath,
				"no-index": true,
			});
			expect(await runListenWithAgentFactory(ctx, createAgent)).toBe(1);
			expect(refreshCalls).toBe(0);
		} finally {
			restore();
		}
	});

	it("prints the recorded index failure verbatim when the final status is failed", async () => {
		const { dir, configPath, restore } = makeSpawnFailureSetup();
		try {
			const createAgent: ListenAgentFactory = () => ({
				startWatchRefresh: () => ({ trigger: () => {}, stop: () => {} }),
				refresh: async () => ({}) as unknown as AutoRAGRefreshResult,
				getRefreshStatus: async () => ({
					...successRefreshStatus,
					state: "failed",
					lastError: "minsync sync failed: binary not found",
				}),
			});
			const { ctx, stderr } = makeCtx({
				out: join(dir, "transcript.md"),
				file: join(dir, "recording.m4a"),
				config: configPath,
			});
			expect(await runListenWithAgentFactory(ctx, createAgent)).toBe(1);
			expect(stderr.filter((line) => line.includes("minsync sync failed: binary not found"))).toHaveLength(1);
		} finally {
			restore();
		}
	});

	it("wires the default agent factory with a 1500 ms debounce and stops the handle", async () => {
		const { dir, configPath, restore } = makeSpawnFailureSetup();
		const debounceValues: Array<number | undefined> = [];
		let stopCalls = 0;
		const startSpy = vi.spyOn(AutoRAGAgent.prototype, "startWatchRefresh").mockImplementation((options) => {
			debounceValues.push(options?.debounceMs);
			return {
				trigger: () => {},
				stop: () => {
					stopCalls += 1;
				},
			};
		});
		const refreshSpy = vi
			.spyOn(AutoRAGAgent.prototype, "refresh")
			.mockResolvedValue({} as unknown as AutoRAGRefreshResult);
		const statusSpy = vi.spyOn(AutoRAGAgent.prototype, "getRefreshStatus").mockResolvedValue(successRefreshStatus);
		try {
			const { ctx } = makeCtx({
				out: join(dir, "transcript.md"),
				file: join(dir, "recording.m4a"),
				config: configPath,
			});
			expect(await runListen(ctx)).toBe(1);
			expect(debounceValues).toEqual([1500]);
			expect(stopCalls).toBe(1);
			expect(refreshSpy).toHaveBeenCalledTimes(1);
		} finally {
			startSpy.mockRestore();
			refreshSpy.mockRestore();
			statusSpy.mockRestore();
			restore();
		}
	});

	it("--no-index skips agent creation and reports index=false", async () => {
		const { dir, configPath, restore } = makeSpawnFailureSetup();
		try {
			let factoryCalls = 0;
			const createAgent: ListenAgentFactory = (config) => {
				factoryCalls += 1;
				return noopAgentFactory(config);
			};
			const stdout: string[] = [];
			const { ctx } = makeCtx({
				out: join(dir, "transcript.md"),
				file: join(dir, "recording.m4a"),
				config: configPath,
				"no-index": true,
			});
			ctx.json = true;
			ctx.stdout = (line) => stdout.push(line);
			expect(await runListenWithAgentFactory(ctx, createAgent)).toBe(1);
			expect(factoryCalls).toBe(0);
			expect(JSON.parse(stdout[0]!).index).toBe(false);
		} finally {
			restore();
		}
	});
});
