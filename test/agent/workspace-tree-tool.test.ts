import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { createWorkspaceTreeTool } from "../../src/agent/workspace-tree-tool.ts";

const tempDirs: string[] = [];

afterEach(() => {
	while (tempDirs.length > 0) {
		rmSync(tempDirs.pop()!, { recursive: true, force: true });
	}
});

describe("workspace_tree tool", () => {
	it("summarizes folders, counts, extensions, and modified dates while skipping hidden dirs", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-tree-"));
		tempDirs.push(root);
		mkdirSync(join(root, "Archive"), { recursive: true });
		mkdirSync(join(root, "Calendar"), { recursive: true });
		mkdirSync(join(root, ".git"), { recursive: true });
		writeFileSync(join(root, "Archive", "2024.pdf"), "pdf-bytes");
		writeFileSync(join(root, "Archive", "notes.md"), "md-bytes");
		writeFileSync(join(root, "Calendar", "nov.ics"), "ics-bytes");
		writeFileSync(join(root, ".git", "HEAD"), "ref: refs/heads/main");

		const tool = createWorkspaceTreeTool({ searchPaths: [root] });
		const result = await tool.execute("call-1", { maxDepth: 2 });
		const text = (result.content[0] as { text: string }).text;

		expect(result.details.files).toBe(3);
		expect(result.details.directories).toBe(3);
		expect(text).toContain("Archive/");
		expect(text).toContain(".pdf");
		expect(text).toContain("Calendar/");
		expect(text).toContain(".ics");
		expect(text).toContain("latest ");
		expect(text).not.toContain(".git");
	});

	it("rejects paths outside configured searchPaths", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-tree-root-"));
		const outside = mkdtempSync(join(tmpdir(), "autorag-tree-out-"));
		tempDirs.push(root, outside);

		const tool = createWorkspaceTreeTool({ searchPaths: [root] });
		const result = await tool.execute("call-2", { path: outside });
		const text = (result.content[0] as { text: string }).text;

		expect(result.details.directories).toBe(0);
		expect(text).toContain("outside");
	});
});
