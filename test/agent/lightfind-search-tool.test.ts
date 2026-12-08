import { describe, expect, it } from "vitest";
import {
	createLightFindSearchTool,
	LIGHTFIND_SEARCH_TOOL_NAME,
	type LightFindSearchProvider,
} from "../../src/agent/lightfind-search-tool.ts";
import type { LightFindSearchRequest, LightFindSearchResult } from "../../src/lightfind/index.ts";

describe("createLightFindSearchTool", () => {
	it("registers under lightfind_search and forwards search options", async () => {
		const calls: LightFindSearchRequest[] = [];
		const provider: LightFindSearchProvider = {
			async searchLightfind(request): Promise<LightFindSearchResult> {
				calls.push(request);
				return {
					ok: true,
					backend: "lightfind",
					total: 1,
					results: [
						{
							path: "/docs/refund-policy.pdf",
							name: "refund-policy.pdf",
							type: "file",
							size: 2048,
							dateModified: "2026-12-01T00:00:00.000Z",
						},
					],
				};
			},
		};
		const tool = createLightFindSearchTool(provider);
		expect(tool.name).toBe(LIGHTFIND_SEARCH_TOOL_NAME);

		const result = await tool.execute("call-1", {
			query: "refund",
			kind: "files",
			maxResults: 10,
		});
		expect(calls).toHaveLength(1);
		expect(calls[0]).toMatchObject({ query: "refund", kind: "files", maxResults: 10 });
		expect(result.details.method).toBe("lightfind_search");
		expect(result.details.resultCount).toBe(1);
		expect(result.details.sources).toEqual(["/docs/refund-policy.pdf"]);
	});

	it("merges alternative candidate names and reports walk fallback", async () => {
		const provider: LightFindSearchProvider = {
			async searchLightfind(request): Promise<LightFindSearchResult> {
				if (request.query === "환불") {
					return {
						ok: true,
						backend: "walk",
						results: [
							{
								path: "/docs/환불정책.md",
								name: "환불정책.md",
								type: "file",
								size: 120,
								dateModified: undefined,
							},
						],
						note: "lightfind is unavailable",
					};
				}
				return { ok: true, backend: "walk", results: [] };
			},
		};
		const tool = createLightFindSearchTool(provider);
		const result = await tool.execute("call-2", {
			query: "refund",
			alternatives: ["환불"],
		});
		expect(result.details.resultCount).toBe(1);
		expect(result.details.sources).toEqual(["/docs/환불정책.md"]);
	});

	it("returns failure details when provider fails", async () => {
		const provider: LightFindSearchProvider = {
			async searchLightfind(): Promise<LightFindSearchResult> {
				return { ok: false, reason: "search-failed", message: "db corrupt" };
			},
		};
		const tool = createLightFindSearchTool(provider);
		const result = await tool.execute("call-3", { query: "invoice" });
		expect(result.details.resultCount).toBe(0);
		expect(result.content[0]?.type).toBe("text");
		if (result.content[0]?.type === "text") {
			expect(result.content[0].text).toContain("db corrupt");
		}
	});
});
