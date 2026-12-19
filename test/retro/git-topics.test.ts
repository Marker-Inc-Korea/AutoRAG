import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { normalizeRetroConfig } from "../../src/cli/config.ts";
import { extractGitKeywords, findGitRepos, gitActivity, keywordProbes } from "../../src/retro/index.ts";

let root: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-retro-git-"));
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

describe("retro Git keywords", () => {
	it("finds repositories under the search roots, skipping excluded, hidden, and too-deep folders", () => {
		for (const dir of ["work/app/.git", "work/excluded/.git", ".hidden/repo/.git", "a/b/c/d/deep/.git", "notes"]) {
			mkdirSync(join(root, dir), { recursive: true });
		}
		const excluded = join(root, "work", "excluded");
		const repos = findGitRepos([root], (path) => path === excluded);
		expect(repos).toEqual([join(root, "work", "app")]);
	});

	it("reads only the configured author's commits and skips repositories without an author", async () => {
		const calls: string[][] = [];
		const activity = await gitActivity(["/with", "/without"], 0, 1_000, async (cwd, args) => {
			calls.push([cwd, ...args]);
			if (args[0] === "config") return cwd === "/with" ? "me@example.com\n" : "";
			return "\u001efeat(asr): speed up audio transcript\nsrc/asr/transcriptMerger.ts\n\n\u001efix: changelog app\nCHANGELOG.md\n";
		});
		expect(activity.subjects).toEqual(["feat(asr): speed up audio transcript", "fix: changelog app"]);
		expect(activity.files).toEqual(["src/asr/transcriptMerger.ts", "CHANGELOG.md"]);
		expect(calls.filter((call) => call[1] === "log")).toHaveLength(1);
		expect(calls.find((call) => call[1] === "log")).toContain("--author=me@example.com");
	});

	it("ranks keywords by frequency without commit types or stopwords and groups them into probes", () => {
		const keywords = extractGitKeywords(
			{
				subjects: ["feat(asr): speed up audio transcript", "fix(asr): audio drift", "docs: update readme"],
				files: ["src/asr/transcriptMerger.ts", "README.md"],
			},
			4,
		);
		expect(keywords).toEqual(["asr", "audio", "transcript", "speed"]);
		expect(keywordProbes(keywords)).toEqual(["asr audio transcript", "speed"]);
	});

	it("normalizes the retro config section", () => {
		expect(normalizeRetroConfig({}, "retro")).toEqual({ extraQueries: [], gitTopics: true });
		expect(normalizeRetroConfig({ extraQueries: [" 견적서 ", ""], gitTopics: false }, "retro")).toEqual({
			extraQueries: ["견적서"],
			gitTopics: false,
		});
		expect(() => normalizeRetroConfig({ topics: "life" }, "retro")).toThrow();
		expect(() => normalizeRetroConfig({ extraQueries: "견적서" }, "retro")).toThrow();
	});
});
