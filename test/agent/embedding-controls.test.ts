import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
	createEmbeddingControls,
	EMBEDDING_STATUS_KEY,
	EMBEDDING_TOGGLE_KEY,
	type EmbeddingControlsOptions,
	embeddingStatusText,
} from "../../src/agent/embedding-controls.ts";
import { probeInlDaemon, stopInlDaemon } from "../../src/embedding/daemon.ts";
import type { EmbedderHealth, ManagedEmbedder } from "../../src/embedding/embedder.ts";
import { createManagedEmbedder } from "../../src/embedding/managed.ts";
import { writeFakeInlExecutable } from "../helpers/fake-inl-serve.ts";

describe("embeddingStatusText", () => {
	it("names the backend and whether it answers, and tells the user the key when nothing runs", () => {
		const text = (health: EmbedderHealth) => embeddingStatusText(health);
		expect(text({ backend: "daemon", alive: true })).toBe("embedding: daemon ● up");
		expect(text({ backend: "in-process", alive: true })).toBe("embedding: in-process ●");
		expect(text({ backend: "remote", alive: true })).toBe("embedding: remote ● up");
		expect(text({ backend: "remote", alive: false, detail: "HTTP 503" })).toBe("embedding: remote ○ down (HTTP 503)");
		expect(text({ backend: "none", alive: false })).toBe(
			`embedding: off ○ (/embedding on, or ${EMBEDDING_TOGGLE_KEY}, starts inl serve)`,
		);
	});
});

/** The part of pi's registered command the tests drive. */
interface RegisteredCommandShape {
	readonly handler: (args: string, ctx: ExtensionContext) => Promise<void>;
	readonly getArgumentCompletions?: (
		prefix: string,
	) => { value: string }[] | null | Promise<{ value: string }[] | null>;
}

interface Harness {
	readonly statuses: (string | undefined)[];
	readonly notes: { readonly message: string; readonly type: string | undefined }[];
	readonly fire: (event: "session_start" | "session_shutdown") => void;
	readonly press: () => Promise<void>;
	readonly run: (args: string) => Promise<void>;
	readonly complete: (prefix: string) => Promise<{ value: string }[] | null>;
	readonly shortcuts: string[];
}

/** A pi that records what the extension registers and lets the test drive its events and its key. */
function install(embedder: ManagedEmbedder, options: Omit<EmbeddingControlsOptions, "embedder">): Harness {
	const handlers = new Map<string, (event: unknown, ctx: ExtensionContext) => void>();
	let shortcut: ((ctx: ExtensionContext) => Promise<void>) | undefined;
	let command: RegisteredCommandShape | undefined;
	const shortcuts: string[] = [];
	const statuses: (string | undefined)[] = [];
	const notes: { message: string; type: string | undefined }[] = [];
	const ctx = {
		hasUI: true,
		ui: {
			setStatus: (_key: string, text: string | undefined) => statuses.push(text),
			notify: (message: string, type?: string) => notes.push({ message, type }),
		},
	} as unknown as ExtensionContext;
	const pi = {
		on: (event: string, handler: (event: unknown, ctx: ExtensionContext) => void) => handlers.set(event, handler),
		registerShortcut: (key: string, registration: { handler: (ctx: ExtensionContext) => Promise<void> }) => {
			shortcuts.push(key);
			shortcut = registration.handler;
		},
		registerCommand: (name: string, registration: RegisteredCommandShape) => {
			if (name === "embedding") command = registration;
		},
	} as unknown as ExtensionAPI;
	createEmbeddingControls({ embedder, ...options })(pi);
	return {
		statuses,
		notes,
		shortcuts,
		fire: (event) => handlers.get(event)?.({}, ctx),
		press: async () => shortcut?.(ctx),
		run: async (args) => command?.handler(args, ctx),
		complete: async (prefix) => (await command?.getArgumentCompletions?.(prefix)) ?? null,
	};
}

describe("createEmbeddingControls", () => {
	let home: string;
	let bin: string;
	let previousCwd: string;
	beforeEach(() => {
		home = mkdtempSync(join(tmpdir(), "autorag-controls-home-"));
		bin = mkdtempSync(join(tmpdir(), "autorag-controls-bin-"));
		vi.stubEnv("HOME", home);
		// Only the fake may launch: an `inl` installed on the developer's PATH would otherwise win over it.
		vi.stubEnv("PATH", bin);
		if (process.platform === "win32") {
			vi.stubEnv("LOCALAPPDATA", join(home, ".cache"));
			previousCwd = process.cwd();
			process.chdir(home);
		}
	});
	afterEach(async () => {
		try {
			await stopInlDaemon({ home });
		} finally {
			if (process.platform === "win32") process.chdir(previousCwd);
			vi.unstubAllEnvs();
			rmSync(home, { recursive: true, force: true, maxRetries: 10 });
			rmSync(bin, { recursive: true, force: true, maxRetries: 10 });
		}
	});

	it("registers the toggle key and shows the probed state as soon as the session starts", async () => {
		const embedder = createManagedEmbedder({
			home,
			inProcess: async () => {
				throw new Error("no addon");
			},
		});
		const harness = install(embedder, { remote: false, resolveMinSyncBinary: async () => join(bin, "minsync") });
		expect(harness.shortcuts).toEqual([EMBEDDING_TOGGLE_KEY]);
		harness.fire("session_start");
		await vi.waitFor(() =>
			expect(harness.statuses).toEqual([embeddingStatusText({ backend: "none", alive: false })]),
		);
		harness.fire("session_shutdown");
	});

	it("does nothing to a remote endpoint's key press except explain, and shows the remote's /health", async () => {
		const embedder = createManagedEmbedder({
			remote: { baseUrl: "https://emb.example.com", model: "m", dimension: 2, protocol: "openai" },
			fetchImpl: (async () => new Response("{}", { status: 200 })) as unknown as typeof fetch,
		});
		let resolved = false;
		const harness = install(embedder, {
			remote: true,
			resolveMinSyncBinary: async () => {
				resolved = true;
				return "unused";
			},
		});
		harness.fire("session_start");
		await vi.waitFor(() => expect(harness.statuses).toEqual(["embedding: remote ● up"]));
		await harness.press();
		expect(harness.notes).toEqual([{ message: expect.stringContaining("remote endpoint"), type: "info" }]);
		expect(resolved).toBe(false);
		harness.fire("session_shutdown");
	});

	it("starts the daemon on the first press and stops it on the second, refreshing the footer each time", async () => {
		const embedder = createManagedEmbedder({
			home,
			inProcess: async () => {
				throw new Error("no addon");
			},
		});
		const binaryPath = writeFakeInlExecutable(bin, home, { dimension: 4 });
		const harness = install(embedder, { remote: false, resolveMinSyncBinary: async () => binaryPath });

		await harness.press();
		expect(await probeInlDaemon({ home })).toBeDefined();
		expect(harness.notes[0]).toMatchObject({
			message: expect.stringContaining("Started inl serve"),
			type: "info",
		});
		expect(harness.statuses.at(-1)).toBe("embedding: daemon ● up");

		await harness.press();
		expect(await probeInlDaemon({ home })).toBeUndefined();
		expect(harness.notes[1]).toMatchObject({
			message: expect.stringContaining("Stopped the embedding daemon"),
			type: "info",
		});
		expect(harness.statuses.at(-1)).toBe(embeddingStatusText({ backend: "none", alive: false }));
	}, 60_000);

	it("shows the real reason as an error when the daemon cannot be started, and leaves the footer truthful", async () => {
		const embedder = createManagedEmbedder({
			home,
			inProcess: async () => {
				throw new Error("no addon");
			},
		});
		const harness = install(embedder, {
			remote: false,
			resolveMinSyncBinary: async () =>
				writeFakeInlExecutable(bin, home, { failWith: "cannot load model: no cached weights" }),
		});
		await harness.press();
		expect(harness.notes).toEqual([{ message: expect.stringContaining("no cached weights"), type: "error" }]);
		expect(harness.statuses.at(-1)).toBe(embeddingStatusText({ backend: "none", alive: false }));
	}, 60_000);

	it("never touches pi's ctx after its session ended: an in-flight probe is dropped and the poll stops", async () => {
		vi.useFakeTimers();
		try {
			// tsconfig lib is ES2022, which predates Promise.withResolvers.
			let release: () => void = () => undefined;
			const released = new Promise<void>((resolve) => {
				release = resolve;
			});
			let healthCalls = 0;
			const embedder: ManagedEmbedder = {
				identity: async () => ({ provider: "minsync", model: "m", dimension: 1 }),
				embed: async () => [],
				health: async () => {
					healthCalls += 1;
					await released;
					return { backend: "daemon", alive: true };
				},
				describeEndpoint: async () => undefined,
				close: async () => undefined,
			};
			let ended = false;
			const usesAfterEnd: string[] = [];
			const ctx = {
				hasUI: true,
				ui: {
					// pi throws on any use of a ctx whose session was replaced; record the attempt first.
					setStatus: (_key: string, text: string | undefined) => {
						if (ended) {
							usesAfterEnd.push(String(text));
							throw new Error("This extension ctx is stale after session replacement or reload.");
						}
					},
					notify: () => undefined,
				},
			} as unknown as ExtensionContext;
			const handlers = new Map<string, (event: unknown, ctx: ExtensionContext) => void>();
			const pi = {
				on: (event: string, handler: (event: unknown, ctx: ExtensionContext) => void) =>
					handlers.set(event, handler),
				registerShortcut: () => undefined,
				registerCommand: () => undefined,
			} as unknown as ExtensionAPI;
			createEmbeddingControls({ embedder, remote: false, resolveMinSyncBinary: async () => "unused" })(pi);

			handlers.get("session_start")?.({}, ctx);
			expect(healthCalls).toBe(1);
			handlers.get("session_shutdown")?.({}, ctx);
			ended = true;
			release();
			await vi.advanceTimersByTimeAsync(0);
			expect(usesAfterEnd).toEqual([]);

			// The poll belongs to the ended session: a minute later it has not probed again.
			await vi.advanceTimersByTimeAsync(60_000);
			expect(healthCalls).toBe(1);
		} finally {
			vi.useRealTimers();
		}
	});

	describe("/embedding", () => {
		function localEmbedder(): ManagedEmbedder {
			return createManagedEmbedder({
				home,
				inProcess: async () => {
					throw new Error("no addon");
				},
			});
		}

		it("starts with `on`, is idempotent, stops with `off`, and says so when there is nothing to do", async () => {
			const harness = install(localEmbedder(), {
				remote: false,
				resolveMinSyncBinary: async () => writeFakeInlExecutable(bin, home, { dimension: 4 }),
			});
			await harness.run("off");
			expect(harness.notes.at(-1)?.message).toBe("No embedding daemon is running.");

			await harness.run("on");
			expect(harness.notes.at(-1)?.message).toContain("Started inl serve");
			expect(await probeInlDaemon({ home })).toBeDefined();

			await harness.run("on");
			expect(harness.notes.at(-1)?.message).toContain("already running");

			await harness.run("off");
			expect(harness.notes.at(-1)?.message).toContain("Stopped the embedding daemon");
			expect(await probeInlDaemon({ home })).toBeUndefined();
		}, 60_000);

		it("toggles with no argument and with `toggle`, exactly like the key", async () => {
			const harness = install(localEmbedder(), {
				remote: false,
				resolveMinSyncBinary: async () => writeFakeInlExecutable(bin, home, { dimension: 4 }),
			});
			await harness.run("");
			expect(await probeInlDaemon({ home })).toBeDefined();
			await harness.run("toggle");
			expect(await probeInlDaemon({ home })).toBeUndefined();
		}, 60_000);

		it("reports the backend with `status` without starting or stopping anything", async () => {
			const harness = install(localEmbedder(), { remote: false, resolveMinSyncBinary: async () => "unused" });
			await harness.run("status");
			expect(harness.notes.at(-1)).toMatchObject({
				type: "warning",
				message: expect.stringContaining("/embedding on"),
			});
			expect(await probeInlDaemon({ home })).toBeUndefined();
		});

		it("rejects an unknown argument instead of toggling", async () => {
			const harness = install(localEmbedder(), { remote: false, resolveMinSyncBinary: async () => "unused" });
			await harness.run("restart");
			expect(harness.notes).toEqual([
				{ message: 'Unknown argument "restart". Use /embedding [on|off|toggle|status].', type: "warning" },
			]);
			expect(await probeInlDaemon({ home })).toBeUndefined();
		});

		it("only explains with a remote endpoint, but `status` still reports its /health", async () => {
			const embedder = createManagedEmbedder({
				remote: { baseUrl: "https://emb.example.com", model: "m", dimension: 2, protocol: "openai" },
				fetchImpl: (async () => new Response("{}", { status: 200 })) as unknown as typeof fetch,
			});
			const harness = install(embedder, { remote: true, resolveMinSyncBinary: async () => "unused" });
			await harness.run("on");
			expect(harness.notes.at(-1)?.message).toContain("remote endpoint");
			await harness.run("status");
			expect(harness.notes.at(-1)).toMatchObject({ type: "info", message: expect.stringContaining("remote") });
		});

		it("completes its arguments", async () => {
			const harness = install(localEmbedder(), { remote: false, resolveMinSyncBinary: async () => "unused" });
			expect((await harness.complete(""))?.map((item) => item.value)).toEqual(["on", "off", "toggle", "status"]);
			expect((await harness.complete("o"))?.map((item) => item.value)).toEqual(["on", "off"]);
			expect(await harness.complete("zzz")).toBeNull();
		});
	});

	describe("terminal mode", () => {
		const localEmbedder = () =>
			createManagedEmbedder({
				home,
				inProcess: async () => {
					throw new Error("no addon");
				},
			});

		it("shows the state and a picker for a bare command and never toggles by itself", async () => {
			const select = vi.fn(async (): Promise<string | undefined> => undefined);
			const resolveMinSyncBinary = vi.fn(async () => "unused");
			const harness = install(localEmbedder(), {
				remote: false,
				resolveMinSyncBinary,
				terminal: true,
				selectWith: () => select,
			});
			harness.fire("session_start");
			await harness.run("");
			expect(select).toHaveBeenCalledTimes(1);
			expect(resolveMinSyncBinary).not.toHaveBeenCalled();
			expect(await probeInlDaemon({ home })).toBeUndefined();
			expect(harness.statuses).toEqual([]);
			harness.fire("session_shutdown");
		});

		it("starts from the picker and stops only after a confirmation", async () => {
			const asked: (readonly string[])[] = [];
			const picks = [0, 0, 0, 0, 1];
			const harness = install(localEmbedder(), {
				remote: false,
				resolveMinSyncBinary: async () => writeFakeInlExecutable(bin, home, { dimension: 4 }),
				terminal: true,
				selectWith: () => async (_title, options) => {
					asked.push(options);
					const pick = picks.shift();
					return pick === undefined ? undefined : options[pick];
				},
			});
			await harness.run("");
			await vi.waitFor(() => expect(harness.notes.at(-1)?.message).toContain("Started"), { timeout: 30_000 });
			expect(await probeInlDaemon({ home })).toBeDefined();
			await harness.run("");
			expect(asked).toHaveLength(3);
			expect(await probeInlDaemon({ home })).toBeDefined();
			await harness.run("");
			expect(asked).toHaveLength(5);
			expect(await probeInlDaemon({ home })).toBeUndefined();
			expect(harness.statuses).toEqual([]);
		}, 60_000);

		it("confirms before the key or a typed command stops the daemon", async () => {
			let confirm = false;
			const harness = install(localEmbedder(), {
				remote: false,
				resolveMinSyncBinary: async () => writeFakeInlExecutable(bin, home, { dimension: 4 }),
				terminal: true,
				selectWith: () => async (_title, options) => options[confirm ? 1 : 0],
			});
			await harness.run("on");
			await vi.waitFor(() => expect(harness.notes.at(-1)?.message).toContain("Started"), { timeout: 30_000 });
			await harness.press();
			await harness.run("off");
			expect(await probeInlDaemon({ home })).toBeDefined();
			confirm = true;
			await harness.run("off");
			expect(await probeInlDaemon({ home })).toBeUndefined();
		}, 60_000);

		it("does not hold up the next question while the daemon starts", async () => {
			let ready: (path: string) => void = () => undefined;
			const harness = install(localEmbedder(), {
				remote: false,
				resolveMinSyncBinary: () =>
					new Promise<string>((resolve) => {
						ready = resolve;
					}),
				terminal: true,
				selectWith: () => async (_title, options) => options[0],
			});
			await harness.run("");
			expect(harness.notes.at(-1)?.message).toContain("keep asking");
			await harness.run("on");
			expect(harness.notes.at(-1)?.message).toContain("already being started");
			ready(writeFakeInlExecutable(bin, home, { dimension: 4 }));
			await vi.waitFor(() => expect(harness.notes.at(-1)?.message).toContain("Started"), { timeout: 30_000 });
			expect(await probeInlDaemon({ home })).toBeDefined();
		}, 60_000);

		it("ignores the key while keys are inactive", async () => {
			const resolveMinSyncBinary = vi.fn(async () => "unused");
			const harness = install(localEmbedder(), {
				remote: false,
				resolveMinSyncBinary,
				keysActive: () => false,
			});
			await harness.press();
			expect(resolveMinSyncBinary).not.toHaveBeenCalled();
			expect(harness.notes).toEqual([]);
		});
	});

	it("keeps a footer slot of its own", () => {
		expect(EMBEDDING_STATUS_KEY).toBe("autorag-embedding");
	});
});
