import { describe, expect, it, vi } from "vitest";
import {
	createFinderTagsAssignTool,
	createFinderTagsListTool,
	createFinderTagsSearchTool,
} from "../../src/agent/finder-tags-tool.ts";
import type { FinderTagsProvider } from "../../src/finder-tags/types.ts";

function mockProvider() {
	return {
		listTags: vi.fn<FinderTagsProvider["listTags"]>(),
		searchTags: vi.fn<FinderTagsProvider["searchTags"]>(),
		assignTags: vi.fn<FinderTagsProvider["assignTags"]>(),
	};
}

describe("Finder tag tools", () => {
	it("lists observations in the requested scope", async () => {
		const provider = mockProvider();
		const details = {
			status: "ok",
			colorSource: "file-suffix",
			tags: [{ name: "Project", count: 2, colors: [0, 7] }],
		} satisfies Awaited<ReturnType<FinderTagsProvider["listTags"]>>;
		provider.listTags.mockResolvedValue(details);
		const tool = createFinderTagsListTool(provider);
		expect(tool.name).toBe("finder_tags_list");
		expect((await tool.execute("list", { scope: "/docs" })).details).toEqual(details);
		expect(provider.listTags.mock.calls).toEqual([[{ scope: "/docs" }]]);
	});

	it("forwards search options and preserves truncation", async () => {
		const provider = mockProvider();
		const details = { status: "ok", paths: ["/docs/Project"], truncated: true } as const;
		provider.searchTags.mockResolvedValue({ ...details, paths: [...details.paths] });
		const tool = createFinderTagsSearchTool(provider);
		expect(tool.name).toBe("finder_tags_search");
		const request = {
			tags: ["A", "B"],
			match: "all" as const,
			scope: "/docs",
			kind: "folders" as const,
			filename: "Project",
			maxResults: 1,
		};
		expect((await tool.execute("search", request)).details).toEqual(details);
		await tool.execute("defaults", { tags: ["B"] });
		expect(provider.searchTags.mock.calls).toEqual([[request], [{ tags: ["B"], match: "any", maxResults: 500 }]]);
	});

	it("checks the session on each assignment and preserves per-path outcomes", async () => {
		const provider = mockProvider();
		const details = {
			status: "ok" as const,
			ok: ["/a"],
			unchanged: ["/b"],
			failed: [{ path: "/c", reason: "locked" }],
		};
		provider.assignTags.mockResolvedValue(details);
		let remote = true;
		const tool = createFinderTagsAssignTool(provider, { isRemoteSession: () => remote });
		expect(tool.name).toBe("finder_tags_assign");
		const request = { paths: ["/a", "/b", "/c"], tags: ["Project"] };
		const blocked = await tool.execute("blocked", request);
		expect(blocked.details).toEqual({ status: "blocked", reason: "remote-session" });
		expect(blocked.isError).toBe(true);
		expect(provider.assignTags).not.toHaveBeenCalled();
		remote = false;
		expect((await tool.execute("allowed", request)).details).toEqual(details);
		expect(provider.assignTags.mock.calls).toEqual([[request]]);
	});

	it("propagates platform unavailability for every operation", async () => {
		const provider = mockProvider();
		const details = { status: "unavailable", platform: "linux" } as const;
		provider.listTags.mockResolvedValue(details);
		provider.searchTags.mockResolvedValue(details);
		provider.assignTags.mockResolvedValue(details);
		expect((await createFinderTagsListTool(provider).execute("list", {})).details).toEqual(details);
		expect((await createFinderTagsSearchTool(provider).execute("search", { tags: ["A"] })).details).toEqual(details);
		expect(
			(await createFinderTagsAssignTool(provider).execute("assign", { paths: ["/a"], tags: ["A"] })).details,
		).toEqual(details);
	});

	it.each([[], [""], [" "], ["A\0B"], ["A\n6"], ["A\rB"], ["a".repeat(256)]].map((tags) => ({ tags })))(
		"rejects invalid tags before calling the provider",
		async ({ tags }) => {
			const provider = mockProvider();
			await expect(createFinderTagsSearchTool(provider).execute("search", { tags })).rejects.toThrow();
			await expect(
				createFinderTagsAssignTool(provider).execute("assign", { tags, paths: ["/a"] }),
			).rejects.toThrow();
			expect(provider.searchTags).not.toHaveBeenCalled();
			expect(provider.assignTags).not.toHaveBeenCalled();
		},
	);

	it("rejects invalid path counts and search limits before calling the provider", async () => {
		const provider = mockProvider();
		for (const paths of [[], Array<string>(101).fill("/a")]) {
			await expect(createFinderTagsAssignTool(provider).execute("assign", { paths, tags: ["A"] })).rejects.toThrow();
		}
		for (const maxResults of [0, 1.5, 501]) {
			await expect(
				createFinderTagsSearchTool(provider).execute("search", { maxResults, tags: ["A"] }),
			).rejects.toThrow();
		}
		expect(provider.searchTags).not.toHaveBeenCalled();
		expect(provider.assignTags).not.toHaveBeenCalled();
	});
});
