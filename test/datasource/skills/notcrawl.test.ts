import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { NotcrawlClient, NotionSkill } from "../../../src/datasource/skills/notion/index.ts";

let root: string;
let binaryPath: string;
let logPath: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-notcrawl-"));
	const binDir = join(root, "bin");
	mkdirSync(binDir, { recursive: true });
	binaryPath = join(binDir, process.platform === "win32" ? "notcrawl.mjs" : "notcrawl");
	logPath = join(root, "calls.jsonl");
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

function writeFakeNotcrawl(): void {
	writeFileSync(
		binaryPath,
		`#!/usr/bin/env node
import { appendFileSync } from "node:fs";
appendFileSync(${JSON.stringify(logPath)}, JSON.stringify({
  args: process.argv.slice(2),
  openai: process.env.OPENAI_API_KEY ?? null,
  updateCheck: process.env.CRAWLKIT_NO_UPDATE_CHECK ?? null,
}) + "\\n");
process.stdout.write(process.env.NOTCRAWL_FAKE_OUTPUT ?? process.env.CRAWLKIT_FAKE_OUTPUT ?? "{}");
`,
	);
	chmodSync(binaryPath, 0o755);
}

function calls(): readonly {
	readonly args: readonly string[];
	readonly openai: string | null;
	readonly updateCheck: string | null;
}[] {
	if (!existsSync(logPath)) return [];
	return readFileSync(logPath, "utf8")
		.trim()
		.split("\n")
		.filter((line) => line.length > 0)
		.map((line) => {
			const parsed: unknown = JSON.parse(line);
			if (!isCall(parsed)) throw new Error("unexpected fake notcrawl call");
			return parsed;
		});
}

describe("NotcrawlClient", () => {
	it("spawns sync and search with bounded private environment", async () => {
		writeFakeNotcrawl();
		const client = new NotcrawlClient({
			binaryPath,
			configPath: join(root, "notcrawl.yaml"),
			env: {
				NOTCRAWL_FAKE_OUTPUT: JSON.stringify({ synced: 7 }),
				OPENAI_API_KEY: "must-not-leak",
			},
		});

		const sync = await client.sync();
		if (!sync.ok) throw new Error(`sync failed: ${JSON.stringify(sync)}`);
		expect(sync).toMatchObject({ ok: true, count: 7 });
		const searchClient = new NotcrawlClient({
			binaryPath,
			env: {
				NOTCRAWL_FAKE_OUTPUT: JSON.stringify([
					{
						page_id: "page-1",
						title: "Onboarding",
						parent_title: "Team wiki",
						last_edited_time: "2026-08-16T01:02:03Z",
						snippet: "New hires meet their buddy on day one",
					},
				]),
			},
		});
		const search = await searchClient.search("onboarding", { topK: 5 });
		expect(search).toMatchObject({
			ok: true,
			hits: [{ id: "page-1", content: "New hires meet their buddy on day one", title: "Onboarding" }],
		});

		expect(calls()[0]?.args).toEqual(["--config", join(root, "notcrawl.yaml"), "sync"]);
		expect(calls()[1]?.args).toEqual(["search", "onboarding", "--limit", "5"]);
		expect(calls().every((call) => call.openai === null)).toBe(true);
		expect(calls().every((call) => call.updateCheck === "1")).toBe(true);
	});

	it("runs notcrawl against its own default store without a managed --db injection", async () => {
		writeFakeNotcrawl();
		const client = new NotcrawlClient({
			binaryPath,
			workspacePath: root,
			env: { NOTCRAWL_FAKE_OUTPUT: JSON.stringify({ synced: 2 }) },
		});

		expect(await client.sync()).toMatchObject({ ok: true, count: 2 });
		const args = calls()[0]?.args ?? [];
		expect(args).not.toContain("--db");
		expect(args.join(" ")).not.toContain(".autorag/datasources/notcrawl");
	});

	it("parses notcrawl 0.6 tab-separated search output without --json", async () => {
		writeFakeNotcrawl();
		const client = new NotcrawlClient({
			binaryPath,
			env: {
				NOTCRAWL_FAKE_OUTPUT:
					"page\tpage-1\tOnboarding\tNew hires meet their buddy on day one\ndatabase\tdb-2\tTeam wiki\tRollup of all team docs\n",
			},
		});
		const search = await client.search("onboarding", { topK: 5 });
		expect(search).toMatchObject({
			ok: true,
			hits: [
				{ id: "page-1", content: "New hires meet their buddy on day one", title: "Onboarding" },
				{ id: "db-2", content: "Rollup of all team docs", title: "Team wiki" },
			],
		});
		expect(calls()[0]?.args).toEqual(["search", "onboarding", "--limit", "5"]);
	});

	it("parses the notcrawl 0.6 sync text summary count", async () => {
		writeFakeNotcrawl();
		const client = new NotcrawlClient({
			binaryPath,
			env: { NOTCRAWL_FAKE_OUTPUT: "desktop: pages=3 blocks=40 teams=1 collections=2 comments=0 snapshot=\n" },
		});
		expect(await client.sync()).toMatchObject({ ok: true, count: 3 });
	});

	it("maps a missing binary and malformed output without throwing", async () => {
		const missing = new NotcrawlClient({ binaryPath: join(root, "missing") });
		expect(await missing.sync()).toMatchObject({ ok: false, reason: "binary-missing" });

		writeFakeNotcrawl();
		const malformed = new NotcrawlClient({
			binaryPath,
			env: { NOTCRAWL_FAKE_OUTPUT: "not-json" },
		});
		expect(await malformed.search("query")).toMatchObject({ ok: false, reason: "invalid-output" });
	});
});

describe("NotionSkill", () => {
	it("uses the opt-in connector for block citations without polling or reading the notcrawl archive", async () => {
		writeFakeNotcrawl();
		const url = "https://www.notion.so/child#block";
		const skill = new NotionSkill({
			datasourceId: "notion_context",
			instanceId: "demo",
			pollingIntervalMs: 1000,
			connectorOptions: {
				backend: "notion-context",
				binaryPath,
				configPath: "unused-notcrawl-config",
				env: {
					CRAWLKIT_FAKE_OUTPUT: JSON.stringify({
						results: [{ id: "block", title: "Approvals", parent_title: "Launch", snippet: "Approved", url }],
					}),
				},
			},
		});
		expect(skill.polling().mode).toBe("none");
		expect(await skill.index()).toMatchObject({ ok: true, chunkCount: 0 });
		expect(await skill.grep("Approved")).toEqual([]);
		expect(calls()).toEqual([]);
		const [method] = skill.retrievalMethods();
		const results = await method?.retrieve("-approver", { topK: 5 });
		expect(calls().map((call) => call.args)).toEqual([["search", "--limit", "5", "--", "-approver"]]);
		expect(results?.[0]).toMatchObject({
			source: "/notion_context/demo/chunks/block",
			content: "Approved",
			metadata: { backend: "notion-context", parentTitle: "Launch", title: "Approvals", url },
		});
	});

	it("indexes and retrieves Notion pages through the notcrawl surface", async () => {
		writeFakeNotcrawl();
		const syncClient = new NotcrawlClient({
			binaryPath,
			env: { NOTCRAWL_FAKE_OUTPUT: JSON.stringify({ synced: 1 }) },
		});
		const skill = new NotionSkill({ client: syncClient, instanceId: "workspace" });
		expect(skill.describe()).toMatchObject({
			name: "notion",
			type: "notion-archive",
			requiresExternalCli: true,
		});
		expect(await skill.index()).toMatchObject({ ok: true, chunkCount: 1 });

		const searchClient = new NotcrawlClient({
			binaryPath,
			env: {
				NOTCRAWL_FAKE_OUTPUT: JSON.stringify([
					{ page_id: "page-2", title: "Runbook", parent_title: "Ops", content: "Restart cluster after drain" },
				]),
			},
		});
		const searchable = new NotionSkill({ client: searchClient, instanceId: "workspace" });
		const [method] = searchable.retrievalMethods();
		const results = await method?.retrieve("restart cluster", { topK: 5 });
		expect(results?.[0]?.source).toBe("/notion/workspace/chunks/page-2");
		expect(results?.[0]?.metadata).toMatchObject({ backend: "notcrawl", title: "Runbook" });
	});
});

function isCall(
	value: unknown,
): value is { readonly args: readonly string[]; readonly openai: string | null; readonly updateCheck: string | null } {
	if (typeof value !== "object" || value === null) return false;
	if (!("args" in value) || !Array.isArray(value.args) || !value.args.every((arg) => typeof arg === "string"))
		return false;
	return (
		"openai" in value &&
		(value.openai === null || typeof value.openai === "string") &&
		"updateCheck" in value &&
		(value.updateCheck === null || typeof value.updateCheck === "string")
	);
}
