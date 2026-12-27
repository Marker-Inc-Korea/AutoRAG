import { chmodSync, existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { EvidenceLedger } from "../../src/agent/evidence-ledger.ts";
import {
	createReadPastChatTool,
	createSearchPastChatsTool,
	READ_PAST_CHAT_TOOL_NAME,
	SEARCH_PAST_CHATS_TOOL_NAME,
} from "../../src/agent/past-chats-tool.ts";
import { buildSystemPrompt } from "../../src/agent/system-prompt.ts";
import { createSessionMemoryService } from "../../src/memory/session-memory.ts";

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
	const dir = mkdtempSync(join(tmpdir(), prefix));
	tempDirs.push(dir);
	return dir;
}

afterEach(() => {
	while (tempDirs.length > 0) {
		const dir = tempDirs.pop();
		if (dir !== undefined) rmSync(dir, { recursive: true, force: true });
	}
});

function registeredToolNames(agent: AutoRAGAgent): string[] {
	const inner = (agent as unknown as { innerAgent: { state: { tools: readonly { name: string }[] } } }).innerAgent;
	return inner.state.tools.map((tool) => tool.name);
}

describe("built-in conversation memory in AutoRAGAgent", () => {
	it("registers search_past_chats and read_past_chat by default without exposing them as external datasources", () => {
		const root = makeTempDir("autorag-past-chats-default-");
		const agent = new AutoRAGAgent({
			searchPaths: [root],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			piSessionDir: join(root, "sessions"),
			persistPiSessions: false,
		});
		const toolNames = registeredToolNames(agent);
		expect(toolNames).toContain(SEARCH_PAST_CHATS_TOOL_NAME);
		expect(toolNames).toContain(READ_PAST_CHAT_TOOL_NAME);
		expect(toolNames).not.toContain("search_datasource_past_chats");
		expect(agent.listDatasources()).toEqual([]);
		const prompt = agent.getSystemPrompt();
		expect(prompt).toContain("Conversation memory");
		expect(prompt).toContain("search_past_chats");
		expect(prompt).toContain("read_past_chat");
		expect(prompt).not.toContain("External Datasource Skills");
	});

	it("omits conversation memory tools and prompt guidance when pastChatsMemory is false", () => {
		const root = makeTempDir("autorag-past-chats-disabled-");
		const agent = new AutoRAGAgent({
			searchPaths: [root],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			pastChatsMemory: false,
			persistPiSessions: false,
		});
		const toolNames = registeredToolNames(agent);
		expect(toolNames).not.toContain(SEARCH_PAST_CHATS_TOOL_NAME);
		expect(toolNames).not.toContain(READ_PAST_CHAT_TOOL_NAME);
		const prompt = buildSystemPrompt({ toolNames });
		expect(prompt).not.toContain("Conversation memory");
	});

	it("falls back from hybrid to keyword search, supports grep and turn-ranged read_past_chat, and registers citations", async () => {
		const root = makeTempDir("autorag-past-chats-fake-");
		const sessionDir = join(root, "sessions");
		const dataDir = join(root, "session-memory");
		mkdirSync(join(sessionDir, "--workspace--"), { recursive: true });
		mkdirSync(join(dataDir, "mirror"), { recursive: true });
		writeFileSync(join(sessionDir, "--workspace--", "s1.jsonl"), '{"type":"session","id":"s1"}\n');
		writeFileSync(join(dataDir, "catalog.sqlite3"), "stub");

		const fakeWombat = join(root, "fake-wombat");
		writeFileSync(
			fakeWombat,
			[
				`#!${process.execPath}`,
				"const args = process.argv.slice(2);",
				'if (args.includes("sync")) {',
				"  console.log(JSON.stringify({ total_sessions: 1, total_messages: 4, indexed: { ok: true, chunkCount: 2 } }));",
				"  process.exit(0);",
				"}",
				'if (args.includes("search")) {',
				'  if (args.includes("hybrid")) { process.stderr.write("embedder unavailable"); process.exit(1); }',
				'  console.log(JSON.stringify([{ chunk_id: "c-1", snippet: "Decided to ship Q4 budget via Seoul hub", score: 0.91, agent: "dazzi", session_id: "s1", catalog_key: "dazzi:s1", title: "Q4 Budget Plan", start_turn: 1, end_turn: 2, started_at: "2026-12-20T09:00:00Z" }]));',
				"  process.exit(0);",
				"}",
				'if (args.includes("grep")) {',
				'  console.log(JSON.stringify([{ chunk_id: "c-2", snippet: "Budget code BUD-7788 approved", score: 1.0, agent: "dazzi", session_id: "s1", catalog_key: "dazzi:s1", title: "Q4 Budget Plan", start_turn: 3, end_turn: 3, started_at: "2026-12-20T09:05:00Z" }]));',
				"  process.exit(0);",
				"}",
				'if (args.includes("show")) {',
				'  console.log(JSON.stringify({ session: { catalog_key: "dazzi:s1", agent: "dazzi", session_id: "s1", title: "Q4 Budget Plan", started_at: "2026-12-20T09:00:00Z", ended_at: "2026-12-20T09:10:00Z", turn_count: 3 }, turns: [',
				'    { turn_index: 1, role: "user", text: "Where should we route the Q4 budget?", timestamp: "2026-12-20T09:00:00Z" },',
				'    { turn_index: 2, role: "assistant", text: "Decided to ship Q4 budget via Seoul hub.", timestamp: "2026-12-20T09:01:00Z" },',
				'    { turn_index: 3, role: "user", text: "Budget code BUD-7788 approved.", timestamp: "2026-12-20T09:05:00Z" }',
				"  ] }));",
				"  process.exit(0);",
				"}",
				"process.exit(1);",
			].join("\n"),
		);
		chmodSync(fakeWombat, 0o755);

		const service = createSessionMemoryService({
			sessionDir,
			dataDir,
			binaryPath: fakeWombat,
			semanticSearch: true,
		});
		const sync = await service.syncNow();
		expect(sync.ok).toBe(true);
		expect(sync.totalSessions).toBe(1);

		const ledger = new EvidenceLedger();
		const searchTool = createSearchPastChatsTool(service, ledger);
		const readTool = createReadPastChatTool(service, ledger);

		const hybridRes = await searchTool.execute("tc-1", { query: "Q4 budget", mode: "hybrid" });
		const hybridText = hybridRes.content[0]?.type === "text" ? hybridRes.content[0].text : "";
		expect(hybridText).toContain("[e1]");
		expect(hybridText).toContain("dazzi:s1");
		expect(hybridText).toContain("Seoul hub");
		expect(hybridRes.details.sessions).toEqual(["dazzi:s1"]);

		const grepRes = await searchTool.execute("tc-2", { query: "BUD-7788", mode: "grep", literal: true });
		const grepText = grepRes.content[0]?.type === "text" ? grepRes.content[0].text : "";
		expect(grepText).toContain("[e2]");
		expect(grepText).toContain("BUD-7788");

		const readRes = await readTool.execute("tc-3", { session: "dazzi:s1", startTurn: 2, endTurn: 3 });
		const readText = readRes.content[0]?.type === "text" ? readRes.content[0].text : "";
		expect(readText).toContain("[e3]");
		expect(readText).toContain("Turn 2 (assistant");
		expect(readText).toContain("Turn 3 (user");
		expect(readText).not.toContain("Turn 1 (user");
		expect(readRes.details.turnCount).toBe(2);
	});

	it("returns empty safely before any session index exists", async () => {
		const root = makeTempDir("autorag-past-chats-empty-");
		const service = createSessionMemoryService({
			sessionDir: join(root, "empty-sessions"),
			dataDir: join(root, "session-memory"),
		});
		expect(await service.syncNow()).toEqual({ ok: true, skipped: true, reason: "no-sessions" });
		expect(await service.search("anything")).toEqual([]);
		expect(await service.grep("anything")).toEqual([]);
		const read = await service.readSession("dazzi:missing");
		expect(read.ok).toBe(false);
		expect(read.reason).toBe("not-indexed");
	});
});

const liveWombatBin = process.env.AUTORAG_LIVE_WOMBAT_BIN;
const liveMinSyncBin = process.env.AUTORAG_LIVE_MINSYNC_BIN;
const canRunLive =
	typeof liveWombatBin === "string" &&
	liveWombatBin.length > 0 &&
	existsSync(liveWombatBin) &&
	typeof liveMinSyncBin === "string" &&
	liveMinSyncBin.length > 0 &&
	existsSync(liveMinSyncBin);

describe.skipIf(!canRunLive)("live E2E built-in conversation memory with real wombat + minsync", () => {
	it("indexes AutoRAG/Pi and Dazzi JSONL sessions, recalls via search_past_chats/read_past_chat, and joins search_all_documents", async () => {
		const root = makeTempDir("autorag-past-chats-live-");
		const sessionDir = join(root, "sessions");
		const encodedProjectDir = join(sessionDir, "--Users-test-project--");
		const dataDir = join(root, "session-memory");
		mkdirSync(encodedProjectDir, { recursive: true });

		const sessionJsonl = [
			JSON.stringify({
				type: "session",
				version: 3,
				id: "live-mem-1",
				timestamp: "2026-12-22T03:00:00.000Z",
				cwd: "/Users/test/project",
				title: "Aurora Launch Checklist",
			}),
			JSON.stringify({
				type: "custom",
				customType: "autorag.user-request",
				timestamp: "2026-12-22T03:00:01.000Z",
				data: { text: "What codename did we pick for the Tokyo datacenter migration?" },
			}),
			JSON.stringify({
				type: "message",
				timestamp: "2026-12-22T03:00:02.000Z",
				message: {
					role: "user",
					content: [
						{
							type: "text",
							text: "<system-reminder>INTERNAL WRAPPER MUST NEVER LEAK</system-reminder>\nWhat codename did we pick for the Tokyo datacenter migration?",
						},
					],
				},
			}),
			JSON.stringify({
				type: "message",
				timestamp: "2026-12-22T03:00:10.000Z",
				message: {
					role: "assistant",
					content: [
						{ type: "thinking", thinking: "SECRET THINKING TRACE MUST NEVER LEAK" },
						{
							type: "text",
							text: "We finalized codename **Kestrel-904** with cutover scheduled on January 18.",
						},
					],
				},
			}),
		].join("\n");
		writeFileSync(join(encodedProjectDir, "2026-12-22_live-mem-1.jsonl"), `${sessionJsonl}\n`);

		const agent = new AutoRAGAgent({
			searchPaths: [root],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			piSessionDir: sessionDir,
			persistPiSessions: false,
			minSync: { binaryPath: liveMinSyncBin, autoInstall: false },
			pastChatsMemory: {
				sessionDir,
				dataDir,
				semanticSearch: false,
				binaryPath: liveWombatBin,
				minSyncBinary: async () => liveMinSyncBin!,
			},
		});

		const sync = await agent.syncPastChatsMemory();
		expect(sync?.ok).toBe(true);
		expect(sync?.totalSessions).toBe(1);

		const memoryService = createSessionMemoryService({
			sessionDir,
			dataDir,
			semanticSearch: false,
			binaryPath: liveWombatBin,
			minSyncBinary: async () => liveMinSyncBin!,
		});
		const ledger = new EvidenceLedger();
		const searchTool = createSearchPastChatsTool(memoryService, ledger);
		const readTool = createReadPastChatTool(memoryService, ledger);

		const searchRes = await searchTool.execute("live-1", { query: "Kestrel-904", mode: "keyword" });
		const searchText = searchRes.content[0]?.type === "text" ? searchRes.content[0].text : "";
		expect(searchText).toContain("Kestrel-904");
		expect(searchText).toContain("dazzi:live-mem-1");
		expect(searchText).not.toContain("INTERNAL WRAPPER MUST NEVER LEAK");
		expect(searchText).not.toContain("SECRET THINKING TRACE MUST NEVER LEAK");

		const grepRes = await searchTool.execute("live-2", { query: "January 18", mode: "grep", literal: true });
		const grepText = grepRes.content[0]?.type === "text" ? grepRes.content[0].text : "";
		expect(grepText).toContain("January 18");

		const readRes = await readTool.execute("live-3", { session: "dazzi:live-mem-1" });
		const readText = readRes.content[0]?.type === "text" ? readRes.content[0].text : "";
		expect(readText).toContain("Aurora Launch Checklist");
		expect(readText).toContain("Kestrel-904");
		expect(readText).not.toContain("SECRET THINKING TRACE MUST NEVER LEAK");

		const allDocs = await agent.searchAllDocuments("Kestrel-904", { topK: 10 });
		expect(allDocs.results.some((hit) => hit.content.includes("Kestrel-904"))).toBe(true);
		expect(agent.listDatasources()).toEqual([]);
	}, 30_000);
});
