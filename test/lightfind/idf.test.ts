import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { LightFindClient, type LightFindRunResult } from "../../src/lightfind/client.ts";
import {
	DEFAULT_LIGHTFIND_PREFETCH_MAX_CHARS,
	DEFAULT_LIGHTFIND_PREFETCH_TOP_K,
	extractLightFindIdfTerms,
	formatLightFindPrefetchSection,
	fusePerTermLightFindHits,
	type LightFindIdfHit,
} from "../../src/lightfind/idf.ts";

let root: string;
let docs: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-lightfind-idf-"));
	docs = join(root, "docs");
	mkdirSync(docs, { recursive: true });
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

describe("extractLightFindIdfTerms", () => {
	it("strips Korean postpositions, removes stopwords, and preserves distinctive keywords", () => {
		const terms = extractLightFindIdfTerms([
			"2026년 4분기 벤더 에스크로 계약서에서 환불 예외 조항은 누가 승인해야 해?",
		]);
		expect(terms).toContain("에스크로");
		expect(terms).toContain("계약서");
		expect(terms).toContain("환불");
		expect(terms).toContain("벤더");
		expect(terms).not.toContain("누가");
		expect(terms).not.toContain("해야");
		expect(terms).not.toContain("해");
		expect(terms.length).toBeLessThanOrEqual(32);
	});

	it("prioritizes short acronyms and proper nouns ahead of longer generic words", () => {
		const terms = extractLightFindIdfTerms([
			"A client asked whether, under the confidentiality agreement with FNHA and Kenway, consultants and advisors can receive explanations.",
		]);
		expect(terms[0]).toBe("fnha");
		expect(terms.slice(0, 3)).toContain("kenway");
		expect(terms).not.toContain("whether");
		expect(terms).not.toContain("client");
		expect(terms).not.toContain("asked");
	});

	it("preserves alphanumeric codes and filters English file-domain stopwords", () => {
		const terms = extractLightFindIdfTerms(["Where is the Q4 REF-7721 vendor escrow addendum document file?"]);
		expect(terms).toContain("ref-7721");
		expect(terms).toContain("escrow");
		expect(terms).toContain("addendum");
		expect(terms).toContain("vendor");
		expect(terms).not.toContain("where");
		expect(terms).not.toContain("document");
		expect(terms).not.toContain("file");
	});
});

describe("formatLightFindPrefetchSection", () => {
	it("enforces default top-k and stays strictly within the character budget", () => {
		const longDir = `/Users/example/${"nested-project-folder/".repeat(10)}`;
		const hits: LightFindIdfHit[] = Array.from({ length: 30 }, (_, index) => ({
			path: `${longDir}vendor-escrow-contract-${index}.pdf`,
			name: `vendor-escrow-contract-${index}.pdf`,
			type: "file",
			size: 1024,
			dateModified: "2026-12-01T00:00:00.000Z",
			score: 10 - index * 0.1,
			matched: ["escrow", "vendor"],
		}));

		const formatted = formatLightFindPrefetchSection(hits);
		expect(formatted.startsWith("Matching file names (lightfind):\n")).toBe(true);
		expect(formatted.length).toBeLessThanOrEqual(DEFAULT_LIGHTFIND_PREFETCH_MAX_CHARS);
		const lines = formatted.split("\n").slice(1);
		expect(lines.length).toBeGreaterThan(0);
		expect(lines.length).toBeLessThanOrEqual(DEFAULT_LIGHTFIND_PREFETCH_TOP_K);
	});

	it("returns empty string for empty hits", () => {
		expect(formatLightFindPrefetchSection([])).toBe("");
	});
});

describe("fusePerTermLightFindHits", () => {
	it("ranks rare multi-term hits above high-DF generic hits", () => {
		const genericEntries = Array.from({ length: 20 }, (_, i) => ({
			path: `/docs/report-2026-${i}.txt`,
			name: `report-2026-${i}.txt`,
			type: "file" as const,
			size: 10,
			dateModified: "2026-12-01T00:00:00.000Z",
		}));
		const target = {
			path: "/docs/2026-vendor-escrow-addendum.pdf",
			name: "2026-vendor-escrow-addendum.pdf",
			type: "file" as const,
			size: 10,
			dateModified: "2026-12-10T00:00:00.000Z",
		};
		const fused = fusePerTermLightFindHits(
			[
				{ term: "2026", entries: [...genericEntries, target], total: 21 },
				{ term: "escrow", entries: [target], total: 1 },
				{ term: "addendum", entries: [target], total: 1 },
			],
			{ limit: 5, corpusFiles: 30 },
		);
		expect(fused[0]?.path).toBe(target.path);
		expect(fused[0]?.matched).toEqual(["escrow", "addendum"]);
	});
});

describe("LightFindClient.searchIdf", () => {
	it("runs native lightfind idf in one call and filters excluded folders", async () => {
		mkdirSync(join(root, ".autorag", "lightfind"), { recursive: true });
		writeFileSync(join(root, ".autorag", "lightfind", "lightfind.lfdb"), "lfdb");
		const calls: string[][] = [];
		const client = new LightFindClient({
			root,
			folders: [docs],
			excludeFolders: [join(docs, "secret")],
			binaryPath: "/usr/local/bin/lightfind",
			run: async (_cmd, args): Promise<LightFindRunResult> => {
				calls.push([...args]);
				if (args[0] === "--version") return { code: 0, stdout: "lightfind 0.2.2\n", stderr: "" };
				if (args[0] === "idf") {
					const lines = [
						JSON.stringify({
							path: join(docs, "secret", "escrow-private.pdf"),
							name: "escrow-private.pdf",
							type: "file",
							size: 10,
							mtime: 100,
							score: 8.5,
							matched: ["escrow"],
						}),
						JSON.stringify({
							path: join(docs, "vendor-escrow.pdf"),
							name: "vendor-escrow.pdf",
							type: "file",
							size: 20,
							mtime: 200,
							score: 7.2,
							matched: ["escrow", "vendor"],
						}),
						JSON.stringify({
							done: true,
							total: 2,
							corpus_files: 50,
							term_df: { escrow: 2, vendor: 1 },
						}),
					];
					return { code: 0, stdout: `${lines.join("\n")}\n`, stderr: "" };
				}
				return { code: 2, stdout: "", stderr: "unexpected" };
			},
		});

		const res = await client.searchIdf({ terms: ["escrow", "vendor"], kind: "files", maxResults: 10 });
		expect(res.ok).toBe(true);
		if (!res.ok) return;
		expect(res.backend).toBe("lightfind-idf");
		expect(res.results.map((r) => r.path)).toEqual([join(docs, "vendor-escrow.pdf")]);
		expect(res.results[0]?.matched).toEqual(["escrow", "vendor"]);
		expect(res.corpusFiles).toBe(50);
		expect(calls.filter((c) => c[0] === "idf")).toHaveLength(1);
	});

	it("skips immediately without walking when the lightfind db is missing", async () => {
		const client = new LightFindClient({
			root,
			folders: [docs],
			binaryPath: "/usr/local/bin/lightfind",
			run: async (_cmd, args): Promise<LightFindRunResult> => {
				if (args[0] === "--version") return { code: 0, stdout: "lightfind 0.2.2\n", stderr: "" };
				throw new Error("should not invoke search when db is missing");
			},
		});
		const res = await client.searchIdf({ terms: ["escrow"], kind: "files" });
		expect(res.ok).toBe(false);
	});

	it("falls back to parallel per-term lightfind search on older binaries lacking idf subcommand", async () => {
		mkdirSync(join(root, ".autorag", "lightfind"), { recursive: true });
		writeFileSync(join(root, ".autorag", "lightfind", "lightfind.lfdb"), "lfdb");
		const target = join(docs, "vendor-escrow.pdf");
		const client = new LightFindClient({
			root,
			folders: [docs],
			binaryPath: "/usr/local/bin/lightfind",
			run: async (_cmd, args): Promise<LightFindRunResult> => {
				if (args[0] === "--version") return { code: 0, stdout: "lightfind 0.2.1\n", stderr: "" };
				if (args[0] === "idf") {
					return { code: 2, stdout: "", stderr: "error: unrecognized subcommand 'idf'\n" };
				}
				if (args[0] === "search") {
					const query = args.at(-1);
					if (query === "escrow") {
						return {
							code: 0,
							stdout:
								`${JSON.stringify({ path: target, name: "vendor-escrow.pdf", type: "file", size: 1, mtime: 100 })}\n` +
								`${JSON.stringify({ done: true, total: 1 })}\n`,
							stderr: "",
						};
					}
					return { code: 0, stdout: `${JSON.stringify({ done: true, total: 0 })}\n`, stderr: "" };
				}
				return { code: 2, stdout: "", stderr: "unexpected" };
			},
		});

		const res = await client.searchIdf({ terms: ["escrow", "nonexistent"], kind: "files", maxResults: 5 });
		expect(res.ok).toBe(true);
		if (!res.ok) return;
		expect(res.backend).toBe("lightfind-fallback");
		expect(res.results).toHaveLength(1);
		expect(res.results[0]?.path).toBe(target);
		expect(res.results[0]?.matched).toEqual(["escrow"]);
	});
});
