import { describe, expect, it } from "vitest";
import { AliasedDatasourceSkill } from "../../src/datasource/aliased-skill.ts";
import { filterDatasourceScope } from "../../src/datasource/scope.ts";
import { normalizeBookmarkScope } from "../../src/datasource/skills/bookmarks/scope.ts";
import type { DatasourceSkill } from "../../src/datasource/types.ts";

function chatSkill(): DatasourceSkill {
	return {
		describe: () => ({
			name: "chat",
			id: "chat",
			type: "chat",
			description: "chat",
			capabilities: ["chat"],
			tags: ["chat"],
			status: "active",
			datasourceId: "chat",
			instanceId: "default",
			instances: ["default"],
		}),
		polling: () => ({ mode: "none" }),
		index: async () => ({
			ok: true,
			instanceId: "default",
			skill: "chat",
			chunkCount: 2,
			indexedAt: 1,
			diagnostics: [],
		}),
		retrievalMethods: () => [
			{
				describe: () => ({
					name: "chat-fts",
					type: "bm25",
					description: "chat search",
					status: "active",
					capabilities: ["chat"],
					datasourceId: "chat",
					tags: ["chat"],
				}),
				retrieve: async () => [
					{ id: "1", content: "family", source: "/chat/default/1", score: 1, metadata: { chatName: "가족방" } },
					{
						id: "2",
						content: "work",
						source: "/chat/default/2",
						score: 0.9,
						metadata: { channelName: "engineering" },
					},
				],
			},
		],
		describeSources: () => [
			{
				source: "/chat/default/**",
				datasourceId: "chat",
				skill: "chat",
				instanceId: "default",
				contentType: "chat",
				metadata: {},
			},
		],
		skillManifest: () => ({ name: "datasource-chat", description: "chat", content: "search /chat/default/**" }),
	};
}

it("rewrites alias scopes before delegating retrieval", async () => {
	const received: { scope?: string }[] = [];
	const base = chatSkill();
	const originalMethod = base.retrievalMethods()[0];
	base.retrievalMethods = () => [
		{
			...originalMethod,
			retrieve: async (_query, options) => {
				received.push(options);
				return originalMethod.retrieve(_query, options);
			},
		},
	];

	const aliased = new AliasedDatasourceSkill(base, { alias: "account-a" });
	await aliased.retrievalMethods()[0].retrieve("query", {
		scope: "/account-a/channel-1",
	});

	expect(received).toEqual([
		{
			scope: "/chat/channel-1",
		},
	]);
});

describe("AliasedDatasourceSkill", () => {
	it("searches every channel by default", async () => {
		const skill = new AliasedDatasourceSkill(chatSkill(), { alias: "all-chats" });
		const results = await skill.retrievalMethods()[0]?.retrieve("hello", { topK: 5 });
		expect(results).toHaveLength(2);
		expect(results?.every((result) => result.source.startsWith("/all-chats/"))).toBe(true);
	});

	it("restricts an alias to explicitly configured channel names", async () => {
		const skill = new AliasedDatasourceSkill(chatSkill(), { alias: "family-kakao", channelNames: ["가족방"] });
		const results = await skill.retrievalMethods()[0]?.retrieve("hello", { topK: 5 });
		expect(results?.map((result) => result.content)).toEqual(["family"]);
		expect(skill.skillManifest().content).toContain("가족방");
	});

	it("rewrites only the leading datasource segment of a source or scope, never a folder that shares its name", async () => {
		const received: (string | undefined)[] = [];
		const base = chatSkill();
		const original = base.retrievalMethods()[0];
		base.retrievalMethods = () => [
			{
				...original,
				retrieve: async (_query, options) => {
					received.push(options.scope);
					return [
						{ id: "1", content: "x", source: "/chat/default/chat/notes/chat/a.md", score: 1, metadata: {} },
						{ id: "2", content: "y", source: "/chat", score: 1, metadata: {} },
					];
				},
			},
		];
		const skill = new AliasedDatasourceSkill(base, { alias: "work" });
		const results = await skill.retrievalMethods()[0]?.retrieve("q", { scope: "/work/default/work/**" });

		expect(received).toEqual(["/chat/default/work/**"]);
		expect(results?.map((result) => result.source)).toEqual(["/work/default/chat/notes/chat/a.md", "/work"]);
	});

	it("normalizes aliased scope filters without cross-datasource leakage", () => {
		const base = chatSkill();
		const original = base.retrievalMethods()[0]!;
		const bookmarkBase: DatasourceSkill = {
			...base,
			describe: () => ({ ...base.describe(), name: "bookmarks", id: "bookmarks", datasourceId: "bookmarks" }),
			retrievalMethods: () => [
				{
					...original,
					describe: () => ({
						...original.describe(),
						datasourceId: "bookmarks",
						capabilities: ["chat", "scoped"],
					}),
					normalizeScope: (scope: string | undefined) => normalizeBookmarkScope(scope, "bookmarks", "default"),
				},
			],
		};
		const aliased = new AliasedDatasourceSkill(bookmarkBase, { alias: "work-bookmarks" });
		const [method] = aliased.retrievalMethods();
		expect(method?.normalizeScope?.("/work-bookmarks/default/chrome/Profile 1")).toBe(
			"/work-bookmarks/default/chrome/Profile-1-e7be810d",
		);
		expect(method?.normalizeScope?.("/bookmarks/default/chrome/Profile 1")).toBe(
			"/bookmarks/default/chrome/Profile 1",
		);
		const byMethod = new Map([
			[
				method!.describe().name,
				[
					{
						id: "1",
						content: "ok",
						source: "/work-bookmarks/default/chrome/Profile-1-e7be810d/chunks/c1",
						score: 1,
						metadata: {},
					},
				],
			],
		]);
		expect(
			filterDatasourceScope(byMethod, [method!], "/work-bookmarks/default/chrome/Profile 1").get(
				method!.describe().name,
			),
		).toHaveLength(1);
		expect(
			filterDatasourceScope(byMethod, [method!], "/bookmarks/default/chrome/Profile 1").get(method!.describe().name),
		).toEqual([]);
	});
});
