import { afterEach, describe, expect, it } from "vitest";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { parseAutomations } from "../../src/automation/config.ts";
import { resolveConfigReadOnly } from "../../src/cli/config.ts";
import { createRetrievalToolkit, hasRetrievalTools } from "../../src/profiles/retrieval-tools.ts";

const tempDirs: string[] = [];

afterEach(async () => {
	while (tempDirs.length > 0) {
		const dir = tempDirs.pop();
		if (dir !== undefined) await rm(dir, { recursive: true, force: true });
	}
});

async function makeWorkspaceConfig(): Promise<{ readonly root: string; readonly workspace: string }> {
	const root = await mkdtemp(join(tmpdir(), "autorag-retrieval-tools-"));
	tempDirs.push(root);
	const workspace = join(root, "ws");
	const docs = join(root, "docs");
	await mkdir(workspace, { recursive: true });
	await mkdir(docs, { recursive: true });
	await writeFile(join(docs, "apple.pdf"), "sample", "utf8");
	await writeFile(
		join(root, "config.json"),
		JSON.stringify({
			workspacePath: workspace,
			searchPaths: [docs],
			lightfind: { watch: false },
		}),
		"utf8",
	);
	return { root, workspace };
}

describe("createRetrievalToolkit lightfind support", () => {
	it("treats lightfind: true as enabling retrieval tools", () => {
		expect(hasRetrievalTools(undefined)).toBe(false);
		expect(hasRetrievalTools({ searchAll: false, datasources: [] })).toBe(false);
		expect(hasRetrievalTools({ lightfind: true })).toBe(true);
		expect(hasRetrievalTools({ searchAll: true })).toBe(true);
	});

	it("exposes lightfind_search when lightfind is enabled or searchAll is enabled, and respects explicit opt-out", async () => {
		const { root } = await makeWorkspaceConfig();
		const config = resolveConfigReadOnly({
			flags: { config: join(root, "config.json") },
			env: { ...process.env, AUTORAG_HOME: root },
			cwd: root,
		});

		const lightfindOnly = await createRetrievalToolkit(config, { lightfind: true });
		try {
			expect(lightfindOnly.tools.map((t) => t.name)).toEqual(["lightfind_search"]);
			const tool = lightfindOnly.tools[0]!;
			const result = await (
				tool.execute as unknown as (
					id: string,
					params: Record<string, unknown>,
				) => Promise<{ content: Array<{ text?: string }> }>
			)("call-1", { query: "apple" });
			expect(result.content[0]?.text).toContain("apple.pdf");
		} finally {
			await lightfindOnly.dispose();
		}

		const withSearchAll = await createRetrievalToolkit(config, { searchAll: true });
		try {
			const names = withSearchAll.tools.map((t) => t.name);
			expect(names).toContain("search_all_documents");
			expect(names).toContain("lightfind_search");
		} finally {
			await withSearchAll.dispose();
		}

		const optedOut = await createRetrievalToolkit(config, { searchAll: true, lightfind: false });
		try {
			const names = optedOut.tools.map((t) => t.name);
			expect(names).toContain("search_all_documents");
			expect(names).not.toContain("lightfind_search");
		} finally {
			await optedOut.dispose();
		}
	});

	it("parses automation retrieval.lightfind option and rejects non-boolean values", () => {
		const parsed = parseAutomations({
			automations: [
				{
					id: "find-invoices",
					enabled: true,
					paths: ["/tmp"],
					events: ["create"],
					agent: {
						profile: "file-organizer",
						task: "Find related files",
						retrieval: { searchAll: false, lightfind: true, datasources: [] },
					},
				},
			],
		});
		expect(parsed[0]?.agent?.retrieval).toEqual({
			searchAll: false,
			lightfind: true,
			datasources: [],
		});

		expect(() =>
			parseAutomations({
				automations: [
					{
						id: "bad-lightfind",
						enabled: true,
						paths: ["/tmp"],
						events: ["create"],
						agent: {
							profile: "file-organizer",
							task: "Find related files",
							retrieval: { lightfind: "yes" },
						},
					},
				],
			}),
		).toThrow(/lightfind/);
	});
});
