import { execFileSync } from "node:child_process";
import {
	chmodSync,
	existsSync,
	linkSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	rmSync,
	symlinkSync,
	writeFileSync,
} from "node:fs";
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
	type TranscriptTranslatorFactory,
	translateTranscriptLine,
} from "../../src/cli/commands/listen.ts";
import type { CommandContext } from "../../src/cli/commands/types.ts";
import { ConfigError } from "../../src/cli/config.ts";
import { ffmpegAvailable, ffmpegBinaries } from "../../src/minsync/media-support.ts";
import type { WebSocketLike } from "../../src/relay/protocol.ts";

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

	it.each(["", "   "])("exits 2 for empty --translate %j", async (value) => {
		const { ctx, stderr } = makeCtx({ out: "transcript.md", file: "recording.m4a", translate: value });
		expect(await runListen(ctx)).toBe(2);
		expect(stderr.join("\n")).toContain("--translate");
	});

	it("exits 2 when --translate is a boolean flag", async () => {
		const { ctx, stderr } = makeCtx({ out: "transcript.md", file: "recording.m4a", translate: true });
		expect(await runListen(ctx)).toBe(2);
		expect(stderr.join("\n")).toContain("--translate");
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

	it("exits 2 when --translate is used with a non-alibaba provider in segment mode", async () => {
		const { dir, configPath, restore } = makeRealtimeSetup({ provider: "inl", baseUrl: "http://127.0.0.1:9" });
		try {
			const { ctx, stderr } = makeCtx({
				out: join(dir, "transcript.md"),
				file: join(dir, "recording.m4a"),
				translate: "English",
				config: configPath,
			});
			expect(await runListenWithAgentFactory(ctx, noopAgentFactory)).toBe(2);
			expect(stderr.join("\n")).toContain("alibaba");
		} finally {
			restore();
		}
	});

	it("exits 1 naming ALIBABA_API_KEY when --translate has no alibaba key in segment mode", async () => {
		const { dir, configPath, restore } = makeRealtimeSetup({ provider: "alibaba" });
		try {
			const { ctx, stderr } = makeCtx({
				out: join(dir, "transcript.md"),
				file: join(dir, "recording.m4a"),
				translate: "English",
				config: configPath,
			});
			expect(await runListenWithAgentFactory(ctx, noopAgentFactory)).toBe(1);
			expect(stderr.join("\n")).toContain("ALIBABA_API_KEY");
		} finally {
			restore();
		}
	});
});

describe("translateTranscriptLine", () => {
	it("builds one chunk with the indented language-tagged translation", async () => {
		const calls: Array<{ text: string; signal: AbortSignal | undefined }> = [];
		const controller = new AbortController();
		const result = await translateTranscriptLine({
			line: "[00:00] hello world",
			text: "hello world",
			translator: async (text, signal) => {
				calls.push({ text, signal });
				return "안녕하세요";
			},
			targetLang: "Korean",
			signal: controller.signal,
		});
		expect(result).toEqual({ chunk: "[00:00] hello world\n  [Korean] 안녕하세요\n", translated: true });
		expect(calls).toHaveLength(1);
		expect(calls[0]!.text).toBe("hello world");
		expect(calls[0]!.signal).toBe(controller.signal);
	});

	it("keeps the original line alone and reports the error when translation fails", async () => {
		const failure = new Error("translation backend down");
		const result = await translateTranscriptLine({
			line: "[00:00] hello world",
			text: "hello world",
			translator: async () => {
				throw failure;
			},
			targetLang: "Korean",
		});
		expect(result).toEqual({ chunk: "[00:00] hello world\n", translated: false, error: failure });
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

describe("listen input/output collision", () => {
	function makeCollisionSetup(): { dir: string; configPath: string; restore: () => void } {
		const dir = mkdtempSync(join(tmpdir(), "listen-collision-test-"));
		tempDirs.push(dir);
		const configPath = join(dir, "config.json");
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
		process.env.INL_FFMPEG = join(dir, "missing-ffmpeg");
		const restore = (): void => {
			for (const [key, value] of Object.entries(saved)) {
				if (value === undefined) delete process.env[key];
				else process.env[key] = value;
			}
		};
		return { dir, configPath, restore };
	}

	it("exits 2 without touching the recording when --file and --out are the same path", async () => {
		const { dir, configPath, restore } = makeCollisionSetup();
		try {
			const recording = join(dir, "recording.wav");
			const original = Buffer.from([1, 2, 3, 4]);
			writeFileSync(recording, original);
			const { ctx, stderr } = makeCtx({ out: recording, file: recording, config: configPath });
			expect(await runListenWithAgentFactory(ctx, noopAgentFactory)).toBe(2);
			expect(stderr.join("\n")).toContain("--file and --out");
			expect(readFileSync(recording)).toEqual(original);
		} finally {
			restore();
		}
	});

	it("exits 2 when --out is a hardlink alias of --file", async () => {
		const { dir, configPath, restore } = makeCollisionSetup();
		try {
			const recording = join(dir, "recording.wav");
			const alias = join(dir, "alias.wav");
			const original = Buffer.from([1, 2, 3, 4]);
			writeFileSync(recording, original);
			linkSync(recording, alias);
			const { ctx, stderr } = makeCtx({ out: alias, file: recording, config: configPath });
			expect(await runListenWithAgentFactory(ctx, noopAgentFactory)).toBe(2);
			expect(stderr.join("\n")).toContain("--file and --out");
			expect(readFileSync(recording)).toEqual(original);
		} finally {
			restore();
		}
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
			expect(JSON.parse(stdout[0]!).translate).toBeNull();
		} finally {
			restore();
		}
	});
});

class RealtimeStubSocket implements WebSocketLike {
	onmessage: ((event: { data: unknown }) => void) | null = null;
	onerror: ((event: unknown) => void) | null = null;
	onclose: ((event: unknown) => void) | null = null;
	private sentenceSent = false;

	send(data: string): void {
		const message = JSON.parse(data) as { type?: string };
		if (message.type === "session.update") {
			queueMicrotask(() => this.emit({ type: "session.updated" }));
		}
		if (message.type === "input_audio_buffer.append" && !this.sentenceSent) {
			this.sentenceSent = true;
			queueMicrotask(() => {
				this.emit({ type: "input_audio_buffer.speech_started", item_id: "item_1" });
				this.emit({
					type: "conversation.item.input_audio_transcription.completed",
					item_id: "item_1",
					transcript: "hello world",
				});
			});
		}
	}

	close(): void {}

	emit(payload: Record<string, unknown>): void {
		this.onmessage?.({ data: JSON.stringify(payload) });
	}
}

describe.skipIf(!ffmpegAvailable() || process.platform === "win32")(
	"listen realtime wiring (fake socket, real ffmpeg)",
	() => {
		function makeRealtimeWiringSetup(scriptBody: string): {
			dir: string;
			docs: string;
			configPath: string;
			restore: () => void;
		} {
			const dir = mkdtempSync(join(tmpdir(), "listen-realtime-wiring-"));
			tempDirs.push(dir);
			const docs = join(dir, "docs");
			mkdirSync(docs);
			const configPath = join(dir, "config.json");
			writeFileSync(configPath, JSON.stringify({ searchPaths: [docs], audioParse: { provider: "alibaba" } }));
			const stubPath = join(dir, "ffmpeg-stub");
			writeFileSync(stubPath, scriptBody);
			chmodSync(stubPath, 0o755);
			const envKeys = [
				"AUTORAG_HOME",
				"AUTORAG_CONFIG",
				"INL_FFMPEG",
				"ALIBABA_API_KEY",
				"DASHSCOPE_API_KEY",
				"ALIBABA_BASE_URL",
			] as const;
			const saved = new Map(envKeys.map((key) => [key, process.env[key]]));
			process.env.AUTORAG_HOME = join(dir, "home");
			process.env.AUTORAG_CONFIG = configPath;
			process.env.INL_FFMPEG = stubPath;
			process.env.ALIBABA_API_KEY = "test-key";
			delete process.env.DASHSCOPE_API_KEY;
			delete process.env.ALIBABA_BASE_URL;
			const restore = (): void => {
				for (const [key, value] of saved) {
					if (value === undefined) delete process.env[key];
					else process.env[key] = value;
				}
			};
			return { dir, docs, configPath, restore };
		}

		it("streams ffmpeg PCM into the session, appends [mm:ss] lines, and exits 0", async () => {
			const { ffmpeg } = ffmpegBinaries();
			const wavDir = mkdtempSync(join(tmpdir(), "listen-realtime-wav-"));
			tempDirs.push(wavDir);
			const recording = join(wavDir, "recording.wav");
			execFileSync(ffmpeg, ["-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "1", recording], {
				stdio: "ignore",
			});
			const setup = makeRealtimeWiringSetup(
				`#!/bin/sh\nexec "${ffmpeg}" -nostdin -i "${recording}" -f s16le -ar 16000 -ac 1 pipe:1\n`,
			);
			try {
				const socket = new RealtimeStubSocket();
				const headers: Array<Record<string, string>> = [];
				const stdout: string[] = [];
				const outPath = join(setup.docs, "transcript.md");
				const { ctx } = makeCtx({ out: outPath, realtime: true, config: setup.configPath });
				ctx.json = true;
				ctx.stdout = (line) => stdout.push(line);
				const wsFactory = (_url: string, hdrs: Record<string, string>): WebSocketLike => {
					headers.push(hdrs);
					queueMicrotask(() => socket.emit({ type: "session.created" }));
					return socket;
				};
				expect(await runListenWithAgentFactory(ctx, noopAgentFactory, undefined, { wsFactory })).toBe(0);
				expect(headers).toEqual([{ Authorization: "Bearer test-key" }]);
				expect(readFileSync(outPath, "utf8")).toBe(
					"# microphone\n\nLive transcript (Model: qwen3-asr-flash-realtime).\n\n[00:00] hello world\n",
				);
				expect(JSON.parse(stdout[0]!)).toEqual({
					ok: true,
					mode: "listen",
					realtime: true,
					out: outPath,
					model: "qwen3-asr-flash-realtime",
					input: "microphone",
					index: true,
					translate: null,
				});
				expect(JSON.parse(stdout[stdout.length - 1]!)).toEqual({
					ok: true,
					mode: "listen",
					stopped: true,
					transcribed: 1,
					skipped: 0,
					translated: 0,
					indexState: "success",
				});
			} finally {
				setup.restore();
			}
		}, 60_000);

		it("appends the [Korean] translation line and counts translated in realtime mode", async () => {
			const { ffmpeg } = ffmpegBinaries();
			const wavDir = mkdtempSync(join(tmpdir(), "listen-realtime-wav-"));
			tempDirs.push(wavDir);
			const recording = join(wavDir, "recording.wav");
			execFileSync(ffmpeg, ["-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "1", recording], {
				stdio: "ignore",
			});
			const setup = makeRealtimeWiringSetup(
				`#!/bin/sh\nexec "${ffmpeg}" -nostdin -i "${recording}" -f s16le -ar 16000 -ac 1 pipe:1\n`,
			);
			try {
				const socket = new RealtimeStubSocket();
				const translatorCalls: string[] = [];
				const createTranslator: TranscriptTranslatorFactory = () => async (text) => {
					translatorCalls.push(text);
					return "안녕하세요";
				};
				const stdout: string[] = [];
				const outPath = join(setup.docs, "transcript.md");
				const { ctx } = makeCtx({
					out: outPath,
					realtime: true,
					translate: "Korean",
					config: setup.configPath,
				});
				ctx.json = true;
				ctx.stdout = (line) => stdout.push(line);
				const wsFactory = (): WebSocketLike => {
					queueMicrotask(() => socket.emit({ type: "session.created" }));
					return socket;
				};
				expect(await runListenWithAgentFactory(ctx, noopAgentFactory, createTranslator, { wsFactory })).toBe(0);
				expect(translatorCalls).toEqual(["hello world"]);
				expect(readFileSync(outPath, "utf8")).toBe(
					"# microphone\n\nLive transcript (Model: qwen3-asr-flash-realtime).\n\n[00:00] hello world\n  [Korean] 안녕하세요\n",
				);
				expect(JSON.parse(stdout[0]!).translate).toBe("Korean");
				expect(JSON.parse(stdout[stdout.length - 1]!)).toEqual({
					ok: true,
					mode: "listen",
					stopped: true,
					transcribed: 1,
					skipped: 0,
					translated: 1,
					indexState: "success",
				});
			} finally {
				setup.restore();
			}
		}, 60_000);

		it("surfaces the ffmpeg stderr verbatim and exits 1 when the producer fails", async () => {
			const setup = makeRealtimeWiringSetup("#!/bin/sh\necho 'ffmpeg stub: capture device busy' >&2\nexit 1\n");
			try {
				const socket = new RealtimeStubSocket();
				const stdout: string[] = [];
				const outPath = join(setup.docs, "transcript.md");
				const { ctx, stderr } = makeCtx({ out: outPath, realtime: true, config: setup.configPath });
				ctx.json = true;
				ctx.stdout = (line) => stdout.push(line);
				const wsFactory = (): WebSocketLike => {
					queueMicrotask(() => socket.emit({ type: "session.created" }));
					return socket;
				};
				expect(await runListenWithAgentFactory(ctx, noopAgentFactory, undefined, { wsFactory })).toBe(1);
				expect(stderr.join("\n")).toContain("ffmpeg exited with code 1");
				expect(stderr.join("\n")).toContain("ffmpeg stub: capture device busy");
				expect(readFileSync(outPath, "utf8")).toBe(
					"# microphone\n\nLive transcript (Model: qwen3-asr-flash-realtime).\n\n",
				);
			} finally {
				setup.restore();
			}
		}, 60_000);
	},
);

describe.skipIf(!ffmpegAvailable())("listen translation wiring (real ffmpeg)", () => {
	async function makeTranslationSetup(): Promise<{
		dir: string;
		docs: string;
		configPath: string;
		recording: string;
		baseUrl: string;
		restore: () => void;
		close: () => Promise<void>;
	}> {
		const dir = mkdtempSync(join(tmpdir(), "listen-translate-test-"));
		tempDirs.push(dir);
		const docs = join(dir, "docs");
		mkdirSync(docs);
		const { ffmpeg } = ffmpegBinaries();
		const recording = join(dir, "recording.wav");
		execFileSync(ffmpeg, ["-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "1", recording], {
			stdio: "ignore",
		});
		const server = createServer((req, res) => {
			req.resume();
			res.setHeader("Content-Type", "application/json");
			res.end(JSON.stringify({ choices: [{ message: { content: "hello world" } }] }));
		});
		await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
		const address = server.address();
		if (address === null || typeof address === "string") throw new Error("expected a TCP address");
		const baseUrl = `http://127.0.0.1:${address.port}`;
		const configPath = join(dir, "config.json");
		writeFileSync(configPath, JSON.stringify({ searchPaths: [docs], audioParse: { provider: "alibaba", baseUrl } }));
		const envKeys = [
			"AUTORAG_HOME",
			"AUTORAG_CONFIG",
			"INL_FFMPEG",
			"ALIBABA_API_KEY",
			"DASHSCOPE_API_KEY",
			"ALIBABA_BASE_URL",
		] as const;
		const saved = new Map(envKeys.map((key) => [key, process.env[key]]));
		process.env.AUTORAG_HOME = join(dir, "home");
		process.env.AUTORAG_CONFIG = configPath;
		process.env.INL_FFMPEG = ffmpeg;
		process.env.ALIBABA_API_KEY = "test-key";
		delete process.env.DASHSCOPE_API_KEY;
		delete process.env.ALIBABA_BASE_URL;
		const restore = (): void => {
			for (const [key, value] of saved) {
				if (value === undefined) delete process.env[key];
				else process.env[key] = value;
			}
		};
		const close = async (): Promise<void> => {
			server.closeAllConnections();
			await new Promise((resolve) => server.close(resolve));
		};
		return { dir, docs, configPath, recording, baseUrl, restore, close };
	}

	it("appends the original line and translation together and counts translated", async () => {
		const setup = await makeTranslationSetup();
		try {
			const factoryOpts: Array<{ baseUrl: string; apiKey: string; targetLang: string }> = [];
			const translatorCalls: Array<{ text: string; signal: AbortSignal | undefined }> = [];
			const createTranslator: TranscriptTranslatorFactory = (opts) => {
				factoryOpts.push(opts);
				return async (text, signal) => {
					translatorCalls.push({ text, signal });
					return "안녕하세요";
				};
			};
			const stdout: string[] = [];
			const outPath = join(setup.docs, "transcript.md");
			const { ctx } = makeCtx({
				out: outPath,
				file: setup.recording,
				"segment-sec": "5",
				translate: "Korean",
				config: setup.configPath,
			});
			ctx.json = true;
			ctx.stdout = (line) => stdout.push(line);
			expect(await runListenWithAgentFactory(ctx, noopAgentFactory, createTranslator)).toBe(0);
			expect(factoryOpts).toEqual([{ baseUrl: setup.baseUrl, apiKey: "test-key", targetLang: "Korean" }]);
			expect(translatorCalls).toHaveLength(1);
			expect(translatorCalls[0]!.text).toBe("hello world");
			expect(translatorCalls[0]!.signal).toBeInstanceOf(AbortSignal);
			expect(readFileSync(outPath, "utf8")).toBe(
				"# transcript.md\n\nLive transcript (Model: qwen3.8-omni-flash).\n\n[00:00] hello world\n  [Korean] 안녕하세요\n",
			);
			expect(JSON.parse(stdout[0]!).translate).toBe("Korean");
			const stop = JSON.parse(stdout[stdout.length - 1]!);
			expect(stop.transcribed).toBe(1);
			expect(stop.translated).toBe(1);
		} finally {
			setup.restore();
			await setup.close();
		}
	}, 60_000);

	it("keeps the original line, reports the error verbatim, and continues when translation fails", async () => {
		const setup = await makeTranslationSetup();
		try {
			const createTranslator: TranscriptTranslatorFactory = () => async () => {
				throw new Error("translation backend down (HTTP 503)");
			};
			const stdout: string[] = [];
			const outPath = join(setup.docs, "transcript.md");
			const { ctx, stderr } = makeCtx({
				out: outPath,
				file: setup.recording,
				"segment-sec": "5",
				translate: "Korean",
				config: setup.configPath,
			});
			ctx.json = true;
			ctx.stdout = (line) => stdout.push(line);
			expect(await runListenWithAgentFactory(ctx, noopAgentFactory, createTranslator)).toBe(0);
			expect(stderr.filter((line) => line.includes("translation backend down (HTTP 503)"))).toHaveLength(1);
			expect(readFileSync(outPath, "utf8")).toBe(
				"# transcript.md\n\nLive transcript (Model: qwen3.8-omni-flash).\n\n[00:00] hello world\n",
			);
			const stop = JSON.parse(stdout[stdout.length - 1]!);
			expect(stop.transcribed).toBe(1);
			expect(stop.translated).toBe(0);
		} finally {
			setup.restore();
			await setup.close();
		}
	}, 60_000);
});
