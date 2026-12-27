import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import type { LightFindRunner } from "../../src/lightfind/index.ts";
import {
	buildSpotlightPredicate,
	buildWindowsSearchSql,
	osNativeFileSearch,
	parsePortableFileQuery,
} from "../../src/lightfind/os-search.ts";

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
	const dir = mkdtempSync(join(tmpdir(), prefix));
	tempDirs.push(dir);
	return dir;
}

afterEach(() => {
	while (tempDirs.length > 0) {
		const dir = tempDirs.pop()!;
		rmSync(dir, { recursive: true, force: true });
	}
});

describe("parsePortableFileQuery", () => {
	it("extracts inline ext tokens, explicit extensions, quoted phrases, and AND terms", () => {
		const parsed = parsePortableFileQuery('ext:pdf;docx "Q4 report" budget', ["xlsx", ".PDF"]);
		expect(parsed).toEqual({
			terms: ["Q4 report", "budget"],
			extensions: ["pdf", "docx", "xlsx"],
		});
	});

	it("returns empty terms when query only specifies extension filter", () => {
		expect(parsePortableFileQuery("ext:hwp;hwpx")).toEqual({
			terms: [],
			extensions: ["hwp", "hwpx"],
		});
	});
});

describe("buildSpotlightPredicate", () => {
	it("builds case-insensitive AND predicates with extensions and file/folder kind", () => {
		const predicate = buildSpotlightPredicate({
			query: "refund policy",
			extensions: ["pdf", ".docx"],
			kind: "files",
		});
		expect(predicate).toBe(
			"kMDItemFSName == '*refund*'cd && kMDItemFSName == '*policy*'cd && (kMDItemFSName == '*.pdf'cd || kMDItemFSName == '*.docx'cd) && kMDItemContentTypeTree != 'public.folder'",
		);
	});

	it("omits c modifier when matchCase is true and escapes quotes and backslashes", () => {
		const predicate = buildSpotlightPredicate({
			query: "O'Brien\\draft",
			matchCase: true,
			kind: "folders",
		});
		expect(predicate).toBe("kMDItemFSName == '*O\\'Brien\\\\draft*'d && kMDItemContentTypeTree == 'public.folder'");
	});

	it("returns undefined for unsupported regex or matchPath requests", () => {
		expect(buildSpotlightPredicate({ query: "report.*\\.pdf", regex: true })).toBeUndefined();
		expect(buildSpotlightPredicate({ query: "finance/q4", matchPath: true })).toBeUndefined();
		expect(buildSpotlightPredicate({ query: "a OR b" })).toBeUndefined();
		expect(buildSpotlightPredicate({ query: "!draft report" })).toBeUndefined();
	});
});

describe("buildWindowsSearchSql", () => {
	it("builds a scoped Windows Search SQL query for SystemIndex", () => {
		const sql = buildWindowsSearchSql(["C:\\Users\\alice\\Docs"], {
			query: "contract 2026",
			extensions: ["pdf", "docx"],
			kind: "files",
		});
		expect(sql).toContain("FROM SystemIndex");
		expect(sql).toContain("SCOPE('file:C:/Users/alice/Docs')");
		expect(sql).toContain("System.FileName LIKE '%contract%'");
		expect(sql).toContain("System.FileName LIKE '%2026%'");
		expect(sql).toContain("System.FileExtension = '.pdf'");
		expect(sql).toContain("System.FileExtension = '.docx'");
		expect(sql).toContain("System.ItemType != 'Directory'");
	});

	it("returns undefined for regex or matchPath queries", () => {
		expect(buildWindowsSearchSql(["C:\\Docs"], { query: "foo.*bar", regex: true })).toBeUndefined();
		expect(buildWindowsSearchSql(["C:\\Docs"], { query: "sub\\foo", matchPath: true })).toBeUndefined();
	});
});

describe("osNativeFileSearch", () => {
	it("queries macOS mdfind per root, applies exclusions, scope, and sort", async () => {
		const root = makeTempDir("autorag-os-spotlight-");
		const sub = join(root, "contracts");
		const secret = join(root, "secret");
		mkdirSync(sub, { recursive: true });
		mkdirSync(secret, { recursive: true });
		const fileA = join(sub, "alpha-contract.pdf");
		const fileB = join(sub, "beta-contract.pdf");
		const hidden = join(secret, "hidden-contract.pdf");
		const missing = join(sub, "deleted-contract.pdf");
		writeFileSync(fileA, "aaa");
		writeFileSync(fileB, "bbbbbb");
		writeFileSync(hidden, "secret");

		const calls: { readonly cmd: string; readonly args: readonly string[] }[] = [];
		const run: LightFindRunner = async (cmd, args) => {
			calls.push({ cmd, args });
			return {
				code: 0,
				stdout: [fileB, hidden, missing, fileA, fileA].join("\n"),
				stderr: "",
			};
		};

		const result = await osNativeFileSearch(
			[root],
			{ query: "contract", extensions: ["pdf"], kind: "files", sort: "name-ascending" },
			{ platform: "darwin", excludeFolders: [secret], run },
		);

		expect(calls).toHaveLength(1);
		expect(calls[0]?.cmd).toBe("mdfind");
		expect(calls[0]?.args.slice(0, 2)).toEqual(["-onlyin", root]);
		expect(result?.backend).toBe("spotlight");
		expect(result?.entries.map((entry) => entry.path)).toEqual([fileA, fileB]);
		expect(result?.entries[0]?.size).toBe(3);
	});

	it("returns undefined when mdfind returns zero live matches so caller falls back to walk", async () => {
		const root = makeTempDir("autorag-os-spotlight-empty-");
		const run: LightFindRunner = async () => ({ code: 0, stdout: "", stderr: "" });
		const result = await osNativeFileSearch([root], { query: "missing" }, { platform: "darwin", run });
		expect(result).toBeUndefined();
	});

	it("returns undefined when mdfind exits non-zero", async () => {
		const root = makeTempDir("autorag-os-spotlight-err-");
		const run: LightFindRunner = async () => ({ code: 1, stdout: "", stderr: "mdfind failed" });
		const result = await osNativeFileSearch([root], { query: "report" }, { platform: "darwin", run });
		expect(result).toBeUndefined();
	});

	it("queries Windows Search via powershell and returns windows-search backend entries", async () => {
		const root = makeTempDir("autorag-os-win-");
		const file = join(root, "invoice-2026.pdf");
		writeFileSync(file, "invoice");
		const calls: { readonly cmd: string; readonly args: readonly string[] }[] = [];
		const run: LightFindRunner = async (cmd, args) => {
			calls.push({ cmd, args });
			return { code: 0, stdout: `${file}\r\n`, stderr: "" };
		};
		const result = await osNativeFileSearch(
			[root],
			{ query: "invoice", extensions: ["pdf"], kind: "files" },
			{ platform: "win32", run },
		);
		expect(calls).toHaveLength(1);
		expect(calls[0]?.cmd).toBe("powershell");
		expect(result?.backend).toBe("windows-search");
		expect(result?.entries.map((entry) => entry.path)).toEqual([file]);
	});

	it("returns undefined on linux", async () => {
		const root = makeTempDir("autorag-os-linux-");
		const result = await osNativeFileSearch([root], { query: "report" }, { platform: "linux" });
		expect(result).toBeUndefined();
	});
});
