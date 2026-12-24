import { describe, expect, it } from "vitest";
import { extractLocalHintKeywords, probeExtraLocalHints } from "../../src/agent/extra-local-hint.ts";

describe("extractLocalHintKeywords", () => {
	it("extracts distinctive English, Korean, and code tokens while dropping stopwords", () => {
		expect(extractLocalHintKeywords("I'm thinking about picking up the guitar. How might I get started?")).toContain(
			"guitar",
		);
		const korean = extractLocalHintKeywords("냉장고가 덜 시원하면 어떻게 해줘?");
		expect(korean.some((token) => token.includes("냉장고"))).toBe(true);
		expect(extractLocalHintKeywords("hello")).toEqual([]);
	});
});

describe("probeExtraLocalHints", () => {
	it("returns undefined when no local hits match extracted keywords", async () => {
		const hint = await probeExtraLocalHints({
			query: "Explain Python decorators",
			searchLightfind: async () => ({ ok: true, backend: "lightfind", results: [] }),
			peekBm25: async () => [],
		});
		expect(hint).toBeUndefined();
	});

	it("merges matching LightFind and BM25 hits and ignores slow filesystem walk fallback", async () => {
		const hint = await probeExtraLocalHints({
			query: "If the refrigerator is not cold enough what should I do?",
			searchLightfind: async () => ({
				ok: true,
				backend: "walk",
				results: [
					{
						name: "refrigerator-walk.txt",
						path: "/docs/refrigerator-walk.txt",
						type: "file",
						size: 10,
						dateModified: "2025-10-01",
					},
				],
			}),
			peekBm25: async () => [
				{
					id: "1",
					source: "/docs/Guidebook/owners-manual.pdf",
					content: "If the refrigerator is not cold enough turn the dial to 7.",
					score: 12.4,
					metadata: { sourceMtimeMs: Date.UTC(2025, 9, 10) },
				},
			],
		});
		expect(hint).toBeDefined();
		expect(hint).toContain("/docs/Guidebook/owners-manual.pdf");
		expect(hint).toContain("modified=2025-10-10");
		expect(hint).not.toContain("refrigerator-walk.txt");
	});

	it("aborts cleanly on timeout without throwing", async () => {
		const hint = await probeExtraLocalHints({
			query: "Check guitar lesson notes",
			timeoutMs: 30,
			peekBm25: () => new Promise(() => {}),
		});
		expect(hint).toBeUndefined();
	});
});
