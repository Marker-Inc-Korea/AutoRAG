import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { DatasourceChunkStore } from "../../src/datasource/chunk-store.ts";
import type { ConnectorFetchResult, DatasourceConnector } from "../../src/datasource/connector.ts";
import { boundDiagnosticText, sanitizeIdSegment } from "../../src/datasource/connector.ts";
import { SemanticConnectorSkill } from "../../src/datasource/connector-semantic.ts";
import { ConnectorDatasourceSkill, type ConnectorSkillDefinition } from "../../src/datasource/connector-skill.ts";
import { RetrievalEngine } from "../../src/retrieval/engine.ts";

const DEFINITION: ConnectorSkillDefinition = {
	skillName: "slack",
	skillType: "slack-workspace",
	description: "Slack workspace datasource",
	capabilities: ["chat", "api", "polling"],
	defaultTags: ["slack", "chat", "pii"],
	contentType: "chat",
	manifestDescription: "Search indexed Slack messages and threads.",
};

class StubConnector implements DatasourceConnector {
	public result: ConnectorFetchResult = { ok: true, documents: [] };
	public calls = 0;

	async fetch(): Promise<ConnectorFetchResult> {
		this.calls += 1;
		return this.result;
	}
}

let tmpRoot: string;

beforeEach(() => {
	tmpRoot = mkdtempSync(join(tmpdir(), "autorag-connector-skill-"));
});

afterEach(() => {
	rmSync(tmpRoot, { recursive: true, force: true });
});

describe("boundDiagnosticText", () => {
	it("passes paths, urls, emails, and tokens through verbatim", () => {
		for (const text of [
			"failed at /Users/me/Library",
			"see C:\\Users\\me",
			"user bob@example.com denied",
			"visit https://internal.example.com",
			"token xoxb-123456789012345678901234567890 rejected",
		]) {
			expect(boundDiagnosticText(text)).toBe(text);
		}
	});

	it("trims and caps overly long text", () => {
		expect(boundDiagnosticText("  rate limit exceeded  ")).toBe("rate limit exceeded");
		expect(boundDiagnosticText("x".repeat(600))).toHaveLength(503);
	});
});

describe("sanitizeIdSegment", () => {
	it("keeps already-safe segments", () => {
		expect(sanitizeIdSegment("general")).toBe("general");
		expect(sanitizeIdSegment("C0123.thread-9")).toBe("C0123.thread-9");
	});

	it("replaces unsafe characters and stays distinct via hashing", () => {
		const a = sanitizeIdSegment("issue #12/comment");
		const b = sanitizeIdSegment("issue #13/comment");
		expect(a).not.toBe(b);
		expect(a).toMatch(/^[A-Za-z0-9._-]+$/);
		expect(a).not.toContain("/");
	});

	it("handles long boundary punctuation without regex backtracking", () => {
		expect(sanitizeIdSegment(`${"-".repeat(100_000)}segment${".".repeat(100_000)}`)).toMatch(/^segment-[a-f0-9]{8}$/);
	});
});

describe("DatasourceChunkStore", () => {
	it("chunks, persists, reloads, and searches documents", () => {
		const store = new DatasourceChunkStore({ skillName: "slack", instanceId: "ws-1", workspaceRoot: tmpRoot });
		const count = store.replaceDocuments([
			{
				docId: "msg-1",
				hierarchy: ["channels", "general"],
				title: "Deploy announcement",
				content: "We deploy the payments service on Friday after the freeze lifts.",
			},
			{ docId: "msg-2", hierarchy: ["channels", "random"], content: "Lunch options near the office are limited." },
		]);
		expect(count).toBe(2);

		const reloaded = new DatasourceChunkStore({ skillName: "slack", instanceId: "ws-1", workspaceRoot: tmpRoot });
		expect(reloaded.load()).toBe(true);
		const hits = reloaded.search("payments deploy Friday", 5);
		expect(hits.length).toBeGreaterThan(0);
		expect(hits[0]?.chunk.docId).toBe("msg-1");
	});

	it("splits long documents into bounded chunks with distinct ids", () => {
		const store = new DatasourceChunkStore({ skillName: "notion", instanceId: "ws", maxChunkChars: 50 });
		const count = store.replaceDocuments([
			{ docId: "page-1", content: `${"alpha ".repeat(20)}\n\n${"beta ".repeat(20)}` },
		]);
		expect(count).toBeGreaterThan(1);
		const ids = store.chunks().map((chunk) => chunk.chunkId);
		expect(new Set(ids).size).toBe(ids.length);
		for (const chunk of store.chunks()) {
			expect(chunk.content.length).toBeLessThanOrEqual(50);
		}
	});

	it("matches agglutinated Korean tokens and English inflections by prefix", () => {
		const store = new DatasourceChunkStore({ skillName: "slack", instanceId: "kr" });
		store.replaceDocuments([
			{ docId: "m1", content: "스테이징 인증서를 이번 주에 교체해 주세요" },
			{ docId: "m2", content: "Incremental indexing shipped in the new release." },
			{ docId: "m3", content: "점심 메뉴 추천 받습니다" },
		]);
		// "인증서" must match the particle-suffixed "인증서를"; "교체" matches "교체해".
		expect(store.search("인증서 교체", 3)[0]?.chunk.docId).toBe("m1");
		// "index" must match "indexing" by prefix.
		expect(store.search("index release", 3)[0]?.chunk.docId).toBe("m2");
		// Exact hits outrank prefix-only hits.
		const store2 = new DatasourceChunkStore({ skillName: "x", instanceId: "y" });
		store2.replaceDocuments([
			{ docId: "exact", content: "deploy now" },
			{ docId: "prefix", content: "deployment now" },
		]);
		expect(store2.search("deploy now", 2)[0]?.chunk.docId).toBe("exact");
	});

	it("returns empty for empty queries and empty stores without throwing", () => {
		const store = new DatasourceChunkStore({ skillName: "rss", instanceId: "feeds" });
		expect(store.search("", 5)).toEqual([]);
		expect(store.search("anything", 5)).toEqual([]);
	});
});

describe("ConnectorDatasourceSkill", () => {
	it("publishes descriptor with datasourceId, default tags, and instances", () => {
		const skill = new ConnectorDatasourceSkill(DEFINITION, { connector: new StubConnector(), instanceId: "ws-1" });
		expect(skill.describe()).toMatchObject({
			name: "slack",
			id: "slack",
			type: "slack-workspace",
			datasourceId: "slack",
			instanceId: "ws-1",
			instances: ["ws-1"],
			status: "active",
			tags: ["slack", "chat", "pii"],
		});
	});

	it("indexes connector documents and serves scoped lexical retrieval", async () => {
		const connector = new StubConnector();
		connector.result = {
			ok: true,
			documents: [
				{
					docId: "m1",
					hierarchy: ["channels", "general"],
					content: "Quarterly budget approved by finance in the general channel.",
				},
				{ docId: "m2", hierarchy: ["channels", "random"], content: "Random chatter about budget lunch." },
			],
		};
		const skill = new ConnectorDatasourceSkill(DEFINITION, { connector, instanceId: "ws-1", workspaceRoot: tmpRoot });

		const indexResult = await skill.index();
		expect(indexResult).toMatchObject({ ok: true, skill: "slack", instanceId: "ws-1", chunkCount: 2 });

		const [method] = skill.retrievalMethods();
		expect(method?.describe()).toMatchObject({ name: "slack-lexical", datasourceId: "slack" });
		const results = await method?.retrieve("budget", { topK: 10 });
		expect(results?.length).toBe(2);
		expect(results?.every((r) => r.source.startsWith("/slack/ws-1/chunks/"))).toBe(true);

		const scoped = await method?.retrieve("budget", { topK: 10, scope: "/slack/other/**" });
		expect(scoped).toEqual([]);
		const allowed = await method?.retrieve("budget", { topK: 10, scope: "/slack/ws-1/**" });
		expect(allowed?.length).toBe(2);
	});

	describe("chunk scope before the candidate limit", () => {
		const engine = new RetrievalEngine();
		const prefix = "/team/ws-1/chunks/";
		const documents = [
			{ docId: "a-top", content: "budget" },
			{ docId: "entry-10", content: "budget" },
			{ docId: "reportXmd", content: "budget" },
			...Array.from({ length: 57 }, (_, i) => ({ docId: `other-${i}`, content: "budget" })),
			{ docId: "keep-a", content: "budget notes" },
			{ docId: "keep-b", content: "budget notes from Monday" },
			{ docId: "keep-c", content: "budget notes from Monday afternoon" },
			{ docId: "a-bottom", content: "budget follow up" },
			{ docId: "tie-z", content: "budget draft" },
			{ docId: "tie-a", content: "budget draft" },
			{ docId: "entry-1", content: "budget minutes" },
			{ docId: "report.md", content: "budget summary" },
			{ docId: "예산", content: "budget memo" },
		];

		beforeAll(async () => {
			const connector = new StubConnector();
			connector.result = { ok: true, documents };
			const skill = new SemanticConnectorSkill(DEFINITION, {
				connector,
				skillName: "team",
				instanceId: "ws-1",
				semantic: {
					embedder: {
						identity: async () => ({ provider: "stub", model: "scope", dimension: 2 }),
						embed: async (texts) => texts.map((text) => [1, text.trim().split(/\s+/).length - 1]),
					},
				},
			});
			expect(await skill.index()).toMatchObject({ ok: true, chunkCount: documents.length });
			engine.registerMany(skill.retrievalMethods());
		});

		describe.each(["lexical", "semantic"])("%s", (channel) => {
			it.each<[string, string, number, string[]]>([
				["finds the last chunk by exact id", `${prefix}keep-c`, 1, ["keep-c"]],
				["limits a glob in score order", `${prefix}keep-*`, 2, ["keep-a", "keep-b"]],
				["searches beyond 60 stronger hits", `${prefix}keep-*`, 20, ["keep-a", "keep-b", "keep-c"]],
				["fills a partially matched page", `${prefix}a-*`, 2, ["a-top", "a-bottom"]],
				["breaks ties by id, not insertion order", `${prefix}tie-*`, 1, ["tie-a"]],
				["rejects a longer id with the same prefix", `${prefix}entry-1`, 1, ["entry-1"]],
				["matches dots literally", `${prefix}report.md`, 1, ["report.md"]],
				["matches a decomposed Korean scope", `${prefix}예산`.normalize("NFD"), 1, ["예산"]],
				["matches a wildcard instance and suffix", "/team/*/chunks/*-c", 1, ["keep-c"]],
				["normalizes redundant separators", "team//ws-1/chunks/keep-b/", 1, ["keep-b"]],
				["preserves instance ranking", "/team/ws-1", 2, ["a-top", "entry-10"]],
				["excludes a different instance", "/team/ws-2", 2, []],
				["excludes the underlying name of an alias", "/slack/ws-1", 2, []],
			])("%s", async (_name, scope, topK, expected) => {
				const method = `team-${channel}`;
				const all = await engine.retrieveByMethod("budget", { topK: documents.length });
				const ranked = all.byMethod.get(method) ?? [];
				expect(ranked).toHaveLength(documents.length);
				const scoped = await engine.retrieveByMethod("budget", { topK, scope });
				expect(scoped.diagnostics).toEqual([]);
				const hits = scoped.byMethod.get(method);
				const sources = expected.map((id) => prefix + id);
				expect(hits?.map((hit) => hit.source)).toEqual(sources);
				expect(hits).toEqual(ranked.filter((hit) => sources.includes(hit.source)));
				const direct = await engine.getMethodRegistry().get(method)?.retrieve("budget", { topK, scope });
				expect(direct).toEqual(hits);
			});
		});
	});

	it("honors a time window by publishedAt before cutting to topK, so newer off-window chunks cannot crowd it out", async () => {
		const connector = new StubConnector();
		const day = (d: number): number => Date.UTC(2026, 9, d);
		connector.result = {
			ok: true,
			documents: [
				{ docId: "old-strong", content: "budget budget budget budget", publishedAt: day(2) },
				{ docId: "old-strong-2", content: "budget budget budget", publishedAt: day(3) },
				{ docId: "in-window", content: "budget notes for the week", publishedAt: day(15) },
				{ docId: "undated", content: "budget budget budget budget budget" },
			],
		};
		const skill = new ConnectorDatasourceSkill(DEFINITION, { connector, instanceId: "ws-1", workspaceRoot: tmpRoot });
		await skill.index();
		const [method] = skill.retrievalMethods();

		const results = await method?.retrieve("budget", { topK: 1, since: day(10), until: day(20) });

		expect(results?.map((r) => r.metadata.chunkId)).toEqual([expect.stringContaining("in-window")]);
		expect(results?.[0]?.metadata.publishedAt).toBe(day(15));
	});

	it("maps connector failures to traceable diagnostics without throwing", async () => {
		const connector = new StubConnector();
		connector.result = { ok: false, reason: "auth", message: "invalid token for bob@example.com" };
		const skill = new ConnectorDatasourceSkill(DEFINITION, { connector, instanceId: "ws-1" });

		const result = await skill.index();
		expect(result).toMatchObject({ ok: false, code: "datasource-auth-error" });
		const serialized = JSON.stringify(result);
		expect(serialized).toContain("bob@example.com");
	});

	it("maps rate-limit and permission failures onto dedicated codes", async () => {
		const connector = new StubConnector();
		const skill = new ConnectorDatasourceSkill(DEFINITION, { connector, instanceId: "ws-1" });

		connector.result = { ok: false, reason: "rate-limited" };
		expect(await skill.index()).toMatchObject({ ok: false, code: "datasource-rate-limited" });
		connector.result = { ok: false, reason: "permission" };
		expect(await skill.index()).toMatchObject({ ok: false, code: "datasource-permission-denied" });
		connector.result = { ok: false, reason: "not-configured" };
		expect(await skill.index()).toMatchObject({ ok: false, code: "datasource-unavailable" });
	});

	it("survives a throwing connector with an unavailable diagnostic", async () => {
		const throwing: DatasourceConnector = {
			async fetch() {
				throw new Error("boom at /secret/path");
			},
		};
		const skill = new ConnectorDatasourceSkill(DEFINITION, { connector: throwing, instanceId: "ws-1" });
		const result = await skill.index();
		expect(result).toMatchObject({ ok: false, code: "datasource-unavailable" });
		expect(JSON.stringify(result)).not.toContain("/secret/path");
	});

	it("tracks polling metadata across successful and failed indexing", async () => {
		const connector = new StubConnector();
		const skill = new ConnectorDatasourceSkill(DEFINITION, {
			connector,
			instanceId: "ws-1",
			pollingIntervalMs: 60_000,
		});
		expect(skill.polling()).toMatchObject({ mode: "poll", intervalMs: 60_000, lastIndexedAt: undefined });

		await skill.index();
		expect(skill.polling().lastIndexedAt).toEqual(expect.any(Number));
		expect(skill.polling().lastPolledAt).toEqual(expect.any(Number));

		connector.result = { ok: false, reason: "unavailable" };
		await skill.index();
		expect(skill.polling().lastError).toBeDefined();
	});

	it("emits a datasource-empty info diagnostic when the fetch yields nothing", async () => {
		const skill = new ConnectorDatasourceSkill(DEFINITION, { connector: new StubConnector(), instanceId: "ws-1" });
		const result = await skill.index();
		expect(result.ok).toBe(true);
		if (result.ok) {
			expect(result.diagnostics).toContainEqual(expect.objectContaining({ code: "datasource-empty" }));
		}
	});

	it("applies the dedupe window so repeated docs in one batch collapse", async () => {
		const connector = new StubConnector();
		connector.result = {
			ok: true,
			documents: [
				{ docId: "item-1", content: "Breaking news about markets." },
				{ docId: "item-1", content: "Breaking news about markets (duplicate delivery)." },
			],
		};
		const skill = new ConnectorDatasourceSkill(DEFINITION, {
			connector,
			instanceId: "feeds",
			dedupeWindowMs: 60_000,
		});
		const result = await skill.index();
		expect(result).toMatchObject({ ok: true, chunkCount: 1 });
	});

	it("exposes a traceable progressive-disclosure manifest and source descriptions", async () => {
		const connector = new StubConnector();
		connector.result = {
			ok: true,
			documents: [{ docId: "m1", hierarchy: ["channels", "general"], content: "hello world" }],
		};
		const skill = new ConnectorDatasourceSkill(DEFINITION, { connector, instanceId: "ws-1" });
		await skill.index();

		const manifest = skill.skillManifest();
		expect(manifest.name).toBe("datasource-slack");
		expect(manifest.content).toContain("search_datasource_slack");
		expect(manifest.content).toContain("/slack/ws-1");
		expect(manifest.content).not.toContain("/Users/");

		const sources = skill.describeSources();
		expect(sources.map((s) => s.source)).toContain("/slack/ws-1");
		expect(sources.map((s) => s.source)).toContain("/slack/ws-1/channels/general");
		for (const source of sources) {
			expect(source.source).not.toContain("#");
			expect(source.source).toMatch(/^\/slack\//);
		}
	});
});
