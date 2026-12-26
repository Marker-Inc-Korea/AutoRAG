import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { AutomationEvent } from "../../src/automation/config.ts";
import {
	type AutomationSubscription,
	type AutomationWatcherBackend,
	rotateDaemonLogIfOversized,
	startAutomationDaemon,
} from "../../src/automation/daemon.ts";
import { appendAutomationRunLog, readLastAutomationRun } from "../../src/automation/run.ts";
import { buildLightFindWatchArgs, LightFindClient } from "../../src/lightfind/client.ts";
import { RankingLogStore, RankingRunRecorder } from "../../src/memory/ranking-log.ts";
import { createSessionMemoryService } from "../../src/memory/session-memory.ts";
import {
	buildMinSyncPathMap,
	buildMinSyncPathMapAsync,
	invalidateMinSyncPathMapCache,
} from "../../src/minsync/workspace.ts";

let root: string;
let home: string;
let inbox: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-lowspec-daemon-"));
	home = join(root, "home");
	inbox = join(root, "inbox");
	mkdirSync(home, { recursive: true });
	mkdirSync(inbox, { recursive: true });
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

function fakeBackend() {
	const handlers = new Map<string, Set<(events: readonly AutomationEvent[]) => void>>();
	let activeCount = 0;
	let subscribeCalls = 0;
	const backend: AutomationWatcherBackend = async (dir, onEvents): Promise<AutomationSubscription> => {
		subscribeCalls += 1;
		let set = handlers.get(dir);
		if (!set) {
			set = new Set();
			handlers.set(dir, set);
		}
		set.add(onEvents);
		activeCount += 1;
		return {
			unsubscribe: async () => {
				if (set?.delete(onEvents)) activeCount -= 1;
			},
		};
	};
	return {
		backend,
		activeCount: () => activeCount,
		subscribeCalls: () => subscribeCalls,
		emit(dir: string, events: readonly AutomationEvent[]): void {
			for (const fn of handlers.get(dir) ?? []) fn(events);
		},
	};
}

describe("low-spec automation daemon and runtime safeguards", () => {
	it("shares one watcher subscription across multiple rules on the same root and serializes concurrent reloads", async () => {
		writeFileSync(
			join(home, "automations.json"),
			JSON.stringify({
				automations: [
					{ id: "r1", paths: [inbox], include: ["**/*.pdf"], debounceMs: 10, run: ["node", "-e", "0"] },
					{ id: "r2", paths: [inbox], include: ["**/*.txt"], debounceMs: 10, run: ["node", "-e", "0"] },
					{ id: "r3", paths: [inbox], include: ["**/*.md"], debounceMs: 10, run: ["node", "-e", "0"] },
				],
			}),
		);
		const fb = fakeBackend();
		const triggered: string[] = [];
		const daemon = await startAutomationDaemon({
			home,
			watcher: fb.backend,
			watchConfigFile: false,
			runner: async (a, evs) => {
				triggered.push(a.id);
				return {
					id: a.id,
					startedAt: new Date().toISOString(),
					durationMs: 1,
					eventCount: evs.length,
					filesOverflow: false,
					exitCode: 0,
					signal: null,
					timedOut: false,
					stdout: "",
					stderr: "",
				};
			},
		});

		try {
			expect(fb.activeCount()).toBe(1);
			expect(fb.subscribeCalls()).toBe(1);

			fb.emit(inbox, [
				{ type: "create", path: join(inbox, "a.pdf") },
				{ type: "create", path: join(inbox, "b.txt") },
				{ type: "create", path: join(inbox, "c.md") },
			]);
			await expect.poll(() => triggered.length, { timeout: 2_000 }).toBe(3);
			expect(triggered.sort()).toEqual(["r1", "r2", "r3"]);

			await Promise.all([daemon.reload(), daemon.reload(), daemon.reload()]);
			expect(fb.activeCount()).toBe(1);
		} finally {
			await daemon.stop();
		}
		expect(fb.activeCount()).toBe(0);
	});

	it("rotates oversized daemon.log via copy and truncate", () => {
		const logDir = join(home, "automations");
		mkdirSync(logDir, { recursive: true });
		const logPath = join(logDir, "daemon.log");
		writeFileSync(logPath, "x".repeat(2_048));
		expect(rotateDaemonLogIfOversized(home, 4_096)).toBe(false);
		expect(rotateDaemonLogIfOversized(home, 1_024)).toBe(true);
		expect(statSync(logPath).size).toBe(0);
		expect(statSync(`${logPath}.1`).size).toBe(2_048);
	});

	it("reads last automation run accurately from a >128 KiB JSONL file via tail read", () => {
		const payload = "A".repeat(4_000);
		for (let i = 0; i < 40; i += 1) {
			appendAutomationRunLog(home, {
				id: "tail-test",
				startedAt: new Date(1735000000000 + i * 1000).toISOString(),
				durationMs: i,
				eventCount: 1,
				filesOverflow: false,
				exitCode: i === 39 ? 42 : 0,
				signal: null,
				timedOut: false,
				stdout: payload,
				stderr: "",
			});
		}
		const last = readLastAutomationRun(home, "tail-test");
		expect(last?.exitCode).toBe(42);
		expect(last?.durationMs).toBe(39);
	});

	it("passes --parent-pid to lightfind watch only when advertised or explicitly set", async () => {
		expect(buildLightFindWatchArgs("/db.lfdb", "/tmp/a.sock", { parentPid: 12345 })).toEqual([
			"watch",
			"--db",
			"/db.lfdb",
			"--socket",
			"/tmp/a.sock",
			"--parent-pid",
			"12345",
			"--quiet",
		]);

		const docs = join(root, "lf-docs");
		mkdirSync(docs, { recursive: true });
		let live = false;
		const launched: string[][] = [];
		const client = new LightFindClient({
			root,
			folders: [docs],
			binaryPath: "/fake/lightfind",
			watch: true,
			run: async (_cmd, args) => {
				if (args[0] === "--version") return { code: 0, stdout: "lightfind 0.2.3\n", stderr: "" };
				if (args[0] === "watch" && args[1] === "--help") {
					return { code: 0, stdout: "Usage: lightfind watch --parent-pid <PID>\n", stderr: "" };
				}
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
				return 88888;
			},
			isProcessAlive: () => false,
		});

		const res = await client.index();
		expect(res.ok).toBe(true);
		expect(launched).toHaveLength(1);
		const idx = launched[0]!.indexOf("--parent-pid");
		expect(idx).toBeGreaterThan(0);
		expect(launched[0]![idx + 1]).toBe(String(process.pid));
	});

	it("caches buildMinSyncPathMap on unchanged stamps and invalidates on demand", async () => {
		const ws = join(root, ".autorag", "minsync");
		const first = buildMinSyncPathMap(root, ws);
		const second = buildMinSyncPathMap(root, ws);
		const third = await buildMinSyncPathMapAsync(root, ws);
		expect(second).toBe(first);
		expect(third).toBe(first);
		invalidateMinSyncPathMapCache(root);
		const fourth = await buildMinSyncPathMapAsync(root, ws);
		expect(fourth).not.toBe(first);
	});

	it("debounces and coalesces rapid scheduleSync bursts in SessionMemoryService", async () => {
		const sessionDir = join(root, "sessions");
		const dataDir = join(root, "session-memory");
		const countFile = join(root, "sync-count.txt");
		mkdirSync(sessionDir, { recursive: true });
		writeFileSync(join(sessionDir, "s1.jsonl"), '{"type":"session","id":"s1"}\n');
		const fakeWombat = join(root, "fake-wombat");
		writeFileSync(
			fakeWombat,
			[
				`#!${process.execPath}`,
				'const { appendFileSync } = require("node:fs");',
				`appendFileSync(${JSON.stringify(countFile)}, "1\\n");`,
				"console.log(JSON.stringify({ total_sessions: 1, total_messages: 2 }));",
			].join("\n"),
		);
		chmodSync(fakeWombat, 0o755);

		const service = createSessionMemoryService({
			sessionDir,
			dataDir,
			binaryPath: fakeWombat,
			minSyncBinary: async () => process.execPath,
			semanticSearch: false,
			syncDebounceMs: 60,
		});
		service.scheduleSync();
		service.scheduleSync();
		service.scheduleSync();
		service.scheduleSync();

		await expect.poll(() => existsSync(countFile), { timeout: 3_000 }).toBe(true);
		await new Promise((r) => setTimeout(r, 150));
		const lines = readFileSync(countFile, "utf8").trim().split("\n").filter(Boolean);
		expect(lines).toHaveLength(1);
	});

	it("caps stored runs in RankingLogStore to maxRuns", () => {
		const dbPath = join(root, "ranking.db");
		const store = new RankingLogStore(dbPath, { maxRuns: 5 });
		try {
			for (let i = 0; i < 12; i += 1) {
				const rec = new RankingRunRecorder({
					runId: `run-${i}`,
					conversationId: "c",
					question: `q ${i}`,
					startedAt: 1_000 + i,
				});
				rec.plan({ searchQueries: [`q ${i}`], datasources: [], web: false });
				store.append(rec.finish({ finalCitationKeys: [], finishedAt: 1_100 + i }));
			}
			store.prune();
			expect(store.count()).toBe(5);
			const ids = store.list().runs.map((r) => r.runId);
			expect(ids).toEqual(["run-7", "run-8", "run-9", "run-10", "run-11"]);
		} finally {
			store.close();
		}
	});
});
