import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import type { TSchema } from "typebox";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
	createManageIndexingTool,
	type IndexingScope,
	type IndexingToolHost,
	MANAGE_INDEXING_TOOL_NAME,
	type ManageIndexingDetails,
} from "../../src/agent/indexing-tool.ts";

function makeHost(initial: IndexingScope, overrides: Partial<IndexingToolHost> = {}) {
	let current: IndexingScope = {
		searchPaths: [...initial.searchPaths],
		excludePaths: [...initial.excludePaths],
	};
	const updates: IndexingScope[] = [];
	const host: IndexingToolHost = {
		scope: () => current,
		update: (next) => {
			updates.push({ searchPaths: [...next.searchPaths], excludePaths: [...next.excludePaths] });
			current = { searchPaths: [...next.searchPaths], excludePaths: [...next.excludePaths] };
			return current;
		},
		...overrides,
	};
	return { host, updates, current: () => current };
}

async function callTool(tool: AgentTool<TSchema, ManageIndexingDetails>, params: Record<string, unknown>) {
	const result = await tool.execute("call-1", params as never);
	return {
		text: result.content.map((part) => (part.type === "text" ? part.text : "")).join("\n"),
		details: result.details,
	};
}

describe("manage_indexing tool", () => {
	let root: string;
	let docsDir: string;
	let notesDir: string;
	let subDir: string;
	let outsideDir: string;
	let keepFile: string;
	let draftFile: string;
	let subFile: string;
	let logFile: string;

	beforeEach(() => {
		root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-indexing-tool-")));
		docsDir = join(root, "docs");
		notesDir = join(root, "notes");
		subDir = join(docsDir, "archive");
		outsideDir = join(root, "outside");
		mkdirSync(subDir, { recursive: true });
		mkdirSync(notesDir, { recursive: true });
		mkdirSync(outsideDir, { recursive: true });
		keepFile = join(docsDir, "keep.md");
		draftFile = join(docsDir, "draft.md");
		subFile = join(subDir, "old.pdf");
		logFile = join(docsDir, "debug.log");
		writeFileSync(keepFile, "keep");
		writeFileSync(draftFile, "draft");
		writeFileSync(subFile, "old");
		writeFileSync(logFile, "log");
	});

	afterEach(() => {
		rmSync(root, { recursive: true, force: true });
	});

	it("is named manage_indexing", () => {
		const { host } = makeHost({ searchPaths: [docsDir], excludePaths: [] });
		expect(createManageIndexingTool(host).name).toBe(MANAGE_INDEXING_TOOL_NAME);
		expect(MANAGE_INDEXING_TOOL_NAME).toBe("manage_indexing");
	});

	it("reports current scope and checks single or batch path status without mutating", async () => {
		const { host, updates } = makeHost({
			searchPaths: [docsDir],
			excludePaths: [draftFile, subDir, "**/*.log"],
		});
		const tool = createManageIndexingTool(host);

		const plain = await callTool(tool, { action: "status" });
		expect(plain.details.action).toBe("status");
		expect(plain.details.scope).toEqual({
			searchPaths: [docsDir],
			excludePaths: [draftFile, subDir, "**/*.log"],
		});
		expect(updates).toEqual([]);

		const checked = await callTool(tool, {
			action: "status",
			paths: [keepFile, draftFile, subFile, logFile, join(outsideDir, "other.md")],
		});
		expect(checked.details.checks).toEqual([
			{ path: keepFile, state: "indexed", matchedRoot: docsDir },
			{ path: draftFile, state: "excluded", matchedRoot: docsDir, matchedExclusion: draftFile },
			{ path: subFile, state: "excluded", matchedRoot: docsDir, matchedExclusion: subDir },
			{ path: logFile, state: "excluded", matchedRoot: docsDir, matchedExclusion: "**/*.log" },
			{ path: join(outsideDir, "other.md"), state: "outside_scope" },
		]);
		expect(updates).toEqual([]);
	});

	it("excludes single and batch files, folders, and globs without duplicates", async () => {
		const { host, updates } = makeHost({ searchPaths: [docsDir], excludePaths: [] });
		const tool = createManageIndexingTool(host);

		const single = await callTool(tool, { action: "update", exclude: [draftFile] });
		expect(single.details.changed).toBe(true);
		expect(single.details.addedExclusions).toEqual([draftFile]);
		expect(single.details.scope.excludePaths).toEqual([draftFile]);

		const batch = await callTool(tool, {
			action: "update",
			exclude: [draftFile, subDir, "**/*.log", "  "],
		});
		expect(batch.details.changed).toBe(true);
		expect(batch.details.addedExclusions).toEqual([subDir, "**/*.log"]);
		expect(batch.details.scope.excludePaths).toEqual([draftFile, subDir, "**/*.log"]);
		expect(batch.details.warnings?.length).toBeGreaterThanOrEqual(1);
		expect(updates).toHaveLength(2);

		const bareGlob = await callTool(tool, {
			action: "update",
			exclude: ["*.tmp"],
		});
		expect(bareGlob.details.changed).toBe(true);
		expect(bareGlob.details.warnings?.some((w) => w.includes("**/*.tmp"))).toBe(true);
	});

	it("re-includes excluded files, folders, and globs and warns on parent-covered or non-excluded paths", async () => {
		const { host, updates } = makeHost({
			searchPaths: [docsDir],
			excludePaths: [draftFile, subDir, "**/*.log"],
		});
		const tool = createManageIndexingTool(host);

		const res = await callTool(tool, {
			action: "update",
			include: [draftFile, "**/*.log", subFile, keepFile, join(outsideDir, "x.md")],
		});
		expect(res.details.changed).toBe(true);
		expect(res.details.removedExclusions).toEqual([draftFile, "**/*.log"]);
		expect(res.details.scope.excludePaths).toEqual([subDir]);
		expect(res.details.warnings).toHaveLength(3);
		expect(res.details.warnings?.[0]).toContain(subDir);
		expect(updates).toHaveLength(1);
	});

	it("adds and removes search roots, collapses child roots, swaps roots, and prunes orphaned exclusions", async () => {
		const nestedDir = join(notesDir, "project");
		mkdirSync(nestedDir, { recursive: true });
		const nestedExcluded = join(nestedDir, "secret.md");
		const subExcluded = join(subDir, "secret.md");

		const { host } = makeHost({
			searchPaths: [docsDir, nestedDir],
			excludePaths: [nestedExcluded, subExcluded, "**/*.tmp"],
		});
		const tool = createManageIndexingTool(host);

		const addParent = await callTool(tool, { action: "update", add_roots: [notesDir] });
		expect(addParent.details.changed).toBe(true);
		expect(addParent.details.scope.searchPaths).toEqual([docsDir, notesDir]);
		expect(addParent.details.scope.excludePaths).toEqual([nestedExcluded, subExcluded, "**/*.tmp"]);

		const swapRoot = await callTool(tool, {
			action: "update",
			remove_roots: [docsDir],
			add_roots: [subDir],
		});
		expect(swapRoot.details.changed).toBe(true);
		expect(swapRoot.details.scope.searchPaths).toEqual([notesDir, subDir]);
		expect(swapRoot.details.scope.excludePaths).toEqual([nestedExcluded, subExcluded, "**/*.tmp"]);

		const removeNotes = await callTool(tool, {
			action: "update",
			remove_roots: [notesDir],
		});
		expect(removeNotes.details.changed).toBe(true);
		expect(removeNotes.details.scope.searchPaths).toEqual([subDir]);
		expect(removeNotes.details.scope.excludePaths).toEqual([subExcluded, "**/*.tmp"]);
	});

	it("validates roots and refuses removing the last root or empty updates", async () => {
		const { host, updates } = makeHost({ searchPaths: [docsDir], excludePaths: [] });
		const tool = createManageIndexingTool(host);

		await expect(callTool(tool, { action: "update" })).rejects.toThrow(/at least one/u);
		await expect(callTool(tool, { action: "update", exclude: [] })).rejects.toThrow(/at least one/u);
		await expect(callTool(tool, { action: "update", remove_roots: [docsDir] })).rejects.toThrow(/last search root/u);

		const invalidAdd = await callTool(tool, {
			action: "update",
			add_roots: [join(root, "does-not-exist"), keepFile, docsDir, subDir],
		});
		expect(invalidAdd.details.changed).toBe(false);
		expect(invalidAdd.details.warnings).toHaveLength(4);
		expect(updates).toEqual([]);
	});

	it("resolves relative paths using resolveBaseDir and surfaces missing persistence errors", async () => {
		const { host } = makeHost(
			{ searchPaths: [docsDir], excludePaths: [] },
			{
				resolveBaseDir: () => docsDir,
			},
		);
		const tool = createManageIndexingTool(host);
		const res = await callTool(tool, { action: "update", exclude: ["draft.md"] });
		expect(res.details.scope.excludePaths).toEqual([draftFile]);

		const unpersisted = makeHost(
			{ searchPaths: [docsDir], excludePaths: [] },
			{
				update: () => {
					throw new Error("this session has no config file to save settings to");
				},
			},
		);
		await expect(
			callTool(createManageIndexingTool(unpersisted.host), { action: "update", exclude: [draftFile] }),
		).rejects.toThrow(/no config file/u);
	});
});
