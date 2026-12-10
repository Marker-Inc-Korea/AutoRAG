import { describe, expect, it } from "vitest";
import {
	ConfigError,
	DEFAULT_VELOG_ACCESS_TOKEN_ENV,
	DEFAULT_VELOG_ENDPOINT,
	DEFAULT_VELOG_REFRESH_TOKEN_ENV,
	normalizePublishConfig,
} from "../../src/cli/config.ts";
import {
	buildRetroReport,
	collectRetroEvidence,
	publishVelogPost,
	renderRetroMarkdown,
	retroPost,
	splitRetroPeriods,
	type VelogPostRequest,
	VelogPublishError,
} from "../../src/retro/index.ts";

const local = (year: number, month: number, day: number) => new Date(year, month - 1, day).getTime();

const request: VelogPostRequest = {
	endpoint: "https://velog.example/graphql",
	credentials: { accessToken: "acc", refreshToken: "ref" },
	title: "T",
	body: "B",
	tags: ["회고"],
	urlSlug: "retro-2026-11-01-to-2026-11-30",
	isPrivate: true,
};

function reply(body: unknown, status = 200): Response {
	return new Response(typeof body === "string" ? body : JSON.stringify(body), { status });
}

describe("normalizePublishConfig", () => {
	it("fills velog defaults from an empty opt-in block", () => {
		expect(normalizePublishConfig({ velog: {} }, "publish")).toEqual({
			velog: {
				accessTokenEnv: DEFAULT_VELOG_ACCESS_TOKEN_ENV,
				refreshTokenEnv: DEFAULT_VELOG_REFRESH_TOKEN_ENV,
				endpoint: DEFAULT_VELOG_ENDPOINT,
			},
		});
		expect(normalizePublishConfig({}, "publish")).toEqual({});
	});

	it("rejects unknown fields, bad env names, and non-https endpoints", () => {
		expect(() => normalizePublishConfig({ tistory: {} }, "publish")).toThrow(ConfigError);
		expect(() => normalizePublishConfig({ velog: { token: "x" } }, "publish")).toThrow(ConfigError);
		expect(() => normalizePublishConfig({ velog: { accessTokenEnv: "1BAD" } }, "publish")).toThrow(ConfigError);
		expect(() => normalizePublishConfig({ velog: { endpoint: "http://x" } }, "publish")).toThrow(ConfigError);
	});
});

describe("publishVelogPost", () => {
	it("posts a WritePost mutation with the login cookies and returns the post URL", async () => {
		const calls: { url: string; init: RequestInit }[] = [];
		const result = await publishVelogPost(request, async (url, init) => {
			calls.push({ url, init });
			return reply({ data: { writePost: { id: "p1", url_slug: "retro-x", user: { id: "u", username: "judy" } } } });
		});
		expect(calls).toHaveLength(1);
		expect(calls[0]?.url).toBe(request.endpoint);
		const [call] = calls;
		if (call === undefined) throw new Error("no request was sent");
		expect((call.init.headers as Record<string, string>).cookie).toBe("access_token=acc; refresh_token=ref");
		const sent = JSON.parse(String(call.init.body));
		expect(sent.operationName).toBe("WritePost");
		expect(sent.variables).toMatchObject({
			title: "T",
			body: "B",
			tags: ["회고"],
			is_markdown: true,
			is_temp: false,
			is_private: true,
			url_slug: request.urlSlug,
		});
		expect(result).toEqual({
			id: "p1",
			username: "judy",
			urlSlug: "retro-x",
			url: "https://velog.io/@judy/retro-x",
			isPrivate: true,
		});
	});

	it("fails on HTTP errors, GraphQL errors, and a missing post", async () => {
		await expect(publishVelogPost(request, async () => reply("nope", 401))).rejects.toThrow(VelogPublishError);
		await expect(
			publishVelogPost(request, async () => reply({ errors: [{ message: "Not Logged In" }] })),
		).rejects.toThrow(/Not Logged In/u);
		await expect(publishVelogPost(request, async () => reply({ data: { writePost: null } }))).rejects.toThrow(
			VelogPublishError,
		);
	});
});

describe("retroPost", () => {
	it("leaves the source list and local paths out of the blog body only", async () => {
		const periods = splitRetroPeriods(local(2026, 11, 1), local(2026, 12, 1), "month");
		const collection = await collectRetroEvidence({
			periods,
			probes: ["a"],
			retrieve: async () => ({
				diagnostics: [],
				unsearched: [{ surface: "slack", methods: ["cli"], reason: "/Users/me/.slack missing" }],
				results: [
					{
						id: "x",
						content: "notes",
						source: "/Users/me/secret/notes.md",
						score: 1,
						metadata: { method: "minsync", sourceMtimeMs: local(2026, 11, 3) },
					},
				],
			}),
		});
		const report = buildRetroReport({
			since: local(2026, 11, 1),
			until: local(2026, 12, 1),
			granularity: "month",
			language: "ko",
			probes: ["a"],
			collection,
		});
		const post = retroPost(report);
		expect(post.urlSlug).toBe("retro-2026-11-01-to-2026-11-30");
		expect(post.tags).toEqual(["회고"]);
		expect(post.body).not.toContain("/Users/me/");
		expect(post.body).not.toContain("<details>");
		expect(post.body.startsWith("# ")).toBe(false);
		const file = renderRetroMarkdown(report);
		expect(file).toContain("/Users/me/secret/notes.md");
		expect(file).toContain("<details>");
	});
});
