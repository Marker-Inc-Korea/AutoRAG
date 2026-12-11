import { describe, expect, it } from "vitest";
import { GitHubConnector } from "../../../src/datasource/skills/github/connector.ts";
import { GitHubSkill } from "../../../src/datasource/skills/github/skill.ts";
import { createMockFetch } from "../../fixtures/mock-fetch.ts";

const ISSUES = [
	{
		number: 12,
		title: "Crash on startup",
		body: "The app crashes when the config file is missing.",
		state: "open",
		updated_at: "2024-03-01T00:00:00.000Z",
		labels: [{ name: "bug" }],
	},
	{
		number: 13,
		title: "Add dark mode",
		body: "",
		state: "open",
		updated_at: "2024-03-02T00:00:00.000Z",
		labels: [],
		pull_request: { url: "pr" },
	},
];

const COMMENTED_ISSUES = [
	{ ...ISSUES[0], comments: 2, created_at: "2024-02-20T00:00:00.000Z" },
	{ ...ISSUES[1], comments: 1, created_at: "2024-03-02T00:00:00.000Z" },
	{
		number: 11,
		title: "Document the release flow",
		state: "closed",
		comments: 0,
		created_at: "2024-01-10T00:00:00.000Z",
	},
];

const COMMENT_URL = {
	pull: "https://github.com/acme/app/pull/13#issuecomment-503",
	second: "https://github.com/acme/app/issues/12#issuecomment-502",
	first: "https://github.com/acme/app/issues/12#issuecomment-501",
	unindexed: "https://github.com/acme/app/issues/7#issuecomment-499",
	lib: "https://github.com/acme/lib/issues/12#issuecomment-601",
	blank: "https://github.com/acme/app/issues/12#issuecomment-504",
};

const COMMENTS = [
	{
		issue_url: "https://api.github.com/repos/acme/app/issues/13",
		id: 503,
		html_url: COMMENT_URL.pull,
		user: { login: "carol" },
		created_at: "2024-03-05T00:00:00.000Z",
		body: "Palette tokens landed upstream.",
	},
	{
		issue_url: "https://api.github.com/repos/acme/app/issues/12",
		id: 502,
		html_url: COMMENT_URL.second,
		user: { login: "bob" },
		created_at: "2024-03-04T00:00:00.000Z",
		body: "Reproduced on the nightly build.",
	},
	{
		issue_url: "https://api.github.com/repos/acme/app/issues/12",
		id: 501,
		html_url: COMMENT_URL.first,
		user: { login: "alice" },
		created_at: "2024-03-03T00:00:00.000Z",
		body: "I will take this and start with a regression fixture.",
	},
	{
		issue_url: "https://api.github.com/repos/acme/app/issues/7",
		id: 499,
		html_url: COMMENT_URL.unindexed,
		user: { login: "dave" },
		created_at: "2024-03-02T06:00:00.000Z",
		body: "Thread on an issue outside the indexed set.",
	},
];

const LIB_COMMENT = {
	...COMMENTS[2],
	id: 601,
	issue_url: "https://api.github.com/repos/acme/lib/issues/12",
	html_url: COMMENT_URL.lib,
};

const COMMENTED_ISSUES_ROUTE = { match: "/repos/acme/app/issues", json: COMMENTED_ISSUES };
const COMMENT_ROUTES = [{ match: "/repos/acme/app/issues/comments", json: COMMENTS }, COMMENTED_ISSUES_ROUTE];
const LIB_ROUTES = [
	{ match: "/repos/acme/lib/issues/comments", json: [LIB_COMMENT] },
	{ match: "/repos/acme/lib/issues", json: COMMENTED_ISSUES },
];

const FULL_COMMENT_PAGE = Array.from({ length: 100 }, (_, index) => ({ ...COMMENTS[1], id: index + 1 }));
const LATER_COMMENT_PAGE = "/repos/acme/app/issues/comments?sort=created&direction=desc&per_page=100&page=2";

function commentRequests(requests: readonly string[]): readonly string[] {
	return requests.filter((request) => request.includes("/issues/comments"));
}

describe("GitHubConnector", () => {
	it("returns not-configured without repos", async () => {
		expect(await new GitHubConnector({}).fetch()).toMatchObject({ ok: false, reason: "not-configured" });
	});

	it("works unauthenticated for public repos", async () => {
		const mock = createMockFetch([{ match: "/repos/acme/app/issues", json: ISSUES }]);
		const result = await new GitHubConnector({
			repos: ["acme/app"],
			tokenEnv: "GITHUB_TEST_UNSET",
			fetchImpl: mock.fetchImpl,
		}).fetch();
		expect(result.ok).toBe(true);
		if (result.ok) {
			expect(result.documents).toHaveLength(2);
			const issue = result.documents.find((d) => d.docId === "acme-app-12");
			expect(issue).toMatchObject({
				hierarchy: ["acme", "app", "issues"],
				title: "#12 Crash on startup",
				metadata: { kind: "issue", labels: ["bug"] },
			});
			const pull = result.documents.find((d) => d.docId === "acme-app-13");
			expect(pull).toMatchObject({ hierarchy: ["acme", "app", "pulls"], metadata: { kind: "pull" } });
		}
	});

	it("degrades a missing repo to a warning and keeps other repos", async () => {
		const mock = createMockFetch([
			{ match: "/repos/acme/missing/issues", status: 404 },
			{ match: "/repos/acme/app/issues", json: ISSUES },
		]);
		const result = await new GitHubConnector({
			repos: ["acme/missing", "acme/app"],
			fetchImpl: mock.fetchImpl,
		}).fetch();
		expect(result.ok).toBe(true);
		if (result.ok) {
			expect(result.documents).toHaveLength(2);
			expect(result.warnings?.some((w) => w.includes("acme-missing"))).toBe(true);
		}
	});

	it("maps 401 to auth and 403 to rate-limited", async () => {
		const authMock = createMockFetch([{ match: "/issues", status: 401 }]);
		expect(await new GitHubConnector({ repos: ["a/b"], fetchImpl: authMock.fetchImpl }).fetch()).toMatchObject({
			ok: false,
			reason: "auth",
		});
		const rateMock = createMockFetch([{ match: "/issues", status: 403 }]);
		expect(await new GitHubConnector({ repos: ["a/b"], fetchImpl: rateMock.fetchImpl }).fetch()).toMatchObject({
			ok: false,
			reason: "rate-limited",
		});
	});

	it("warns on malformed repo entries without failing", async () => {
		const mock = createMockFetch([{ match: "/repos/acme/app/issues", json: [] }]);
		const result = await new GitHubConnector({
			repos: ["not-a-repo", "acme/app"],
			fetchImpl: mock.fetchImpl,
		}).fetch();
		expect(result.ok).toBe(true);
		if (result.ok) expect(result.warnings?.length).toBeGreaterThan(0);
	});

	it("attaches conversation comments to their issue or pull request, oldest first", async () => {
		const mock = createMockFetch(COMMENT_ROUTES);
		const result = await new GitHubConnector({ repos: ["acme/app"], fetchImpl: mock.fetchImpl }).fetch();
		expect(result.ok).toBe(true);
		if (result.ok) {
			expect(result.documents).toHaveLength(3);
			const issue = result.documents.find((d) => d.docId === "acme-app-12")?.content ?? "";
			const body = issue.indexOf(ISSUES[0]?.body ?? "");
			const first = issue.indexOf(COMMENT_URL.first);
			expect(body).toBeGreaterThan(-1);
			expect(first).toBeGreaterThan(body);
			expect(issue.indexOf(COMMENT_URL.second)).toBeGreaterThan(first);
			const pull = result.documents.find((d) => d.docId === "acme-app-13")?.content ?? "";
			expect(pull.indexOf(COMMENT_URL.pull)).toBeGreaterThan(-1);
			expect(JSON.stringify(result.documents).indexOf(COMMENT_URL.unindexed)).toBe(-1);
		}
	});

	it("requests comments newest first, bounded by the oldest commented issue", async () => {
		const mock = createMockFetch(COMMENT_ROUTES);
		await new GitHubConnector({ repos: ["acme/app"], fetchImpl: mock.fetchImpl }).fetch();
		expect(commentRequests(mock.requests)).toEqual([
			"GET https://api.github.com/repos/acme/app/issues/comments?sort=created&direction=desc&per_page=100&page=1&since=2024-02-20T00%3A00%3A00.000Z",
		]);
	});

	it("skips the comments request when no issue reports comments", async () => {
		const mock = createMockFetch([{ match: "/repos/acme/app/issues", json: ISSUES }]);
		await new GitHubConnector({ repos: ["acme/app"], fetchImpl: mock.fetchImpl }).fetch();
		expect(commentRequests(mock.requests)).toHaveLength(0);
	});

	it("stops paging comments at maxPages and attaches a repeated comment once", async () => {
		const routes = [{ match: "/repos/acme/app/issues/comments", json: FULL_COMMENT_PAGE }, COMMENTED_ISSUES_ROUTE];
		for (const maxPages of [1, 2]) {
			const mock = createMockFetch(routes);
			const result = await new GitHubConnector({ repos: ["acme/app"], maxPages, fetchImpl: mock.fetchImpl }).fetch();
			expect(commentRequests(mock.requests)).toHaveLength(maxPages);
			expect(result.ok).toBe(true);
			if (result.ok) {
				const issue = result.documents.find((d) => d.docId === "acme-app-12")?.content ?? "";
				expect(issue.split(COMMENT_URL.second)).toHaveLength(101);
			}
		}
	});

	it("reads later comment pages and puts their older comments first", async () => {
		const mock = createMockFetch([
			{ match: LATER_COMMENT_PAGE, json: [COMMENTS[2]] },
			{ match: "/repos/acme/app/issues/comments", json: FULL_COMMENT_PAGE },
			COMMENTED_ISSUES_ROUTE,
		]);
		const result = await new GitHubConnector({ repos: ["acme/app"], fetchImpl: mock.fetchImpl }).fetch();
		expect(commentRequests(mock.requests)).toHaveLength(2);
		expect(result.ok).toBe(true);
		if (result.ok) {
			const issue = result.documents.find((d) => d.docId === "acme-app-12")?.content ?? "";
			const older = issue.indexOf(COMMENT_URL.first);
			expect(older).toBeGreaterThan(-1);
			expect(issue.indexOf(COMMENT_URL.second)).toBeGreaterThan(older);
		}
	});

	it("keeps the comments already fetched when a later page fails", async () => {
		const mock = createMockFetch([
			{ match: LATER_COMMENT_PAGE, status: 500 },
			{ match: "/repos/acme/app/issues/comments", json: FULL_COMMENT_PAGE },
			COMMENTED_ISSUES_ROUTE,
		]);
		const result = await new GitHubConnector({ repos: ["acme/app"], fetchImpl: mock.fetchImpl }).fetch();
		expect(result.ok).toBe(true);
		if (result.ok) {
			expect(result.warnings).toHaveLength(1);
			const issue = result.documents.find((d) => d.docId === "acme-app-12")?.content ?? "";
			expect(issue.split(COMMENT_URL.second)).toHaveLength(101);
		}
	});

	it("skips a comment without text and keeps one whose author is gone", async () => {
		const comments = [
			{ ...COMMENTS[1], id: 504, html_url: COMMENT_URL.blank, body: " \n" },
			{ ...COMMENTS[2], user: null },
		];
		const routes = [{ match: "/repos/acme/app/issues/comments", json: comments }, COMMENTED_ISSUES_ROUTE];
		const result = await new GitHubConnector({
			repos: ["acme/app"],
			fetchImpl: createMockFetch(routes).fetchImpl,
		}).fetch();
		expect(result.ok).toBe(true);
		if (result.ok) {
			const issue = result.documents.find((d) => d.docId === "acme-app-12")?.content ?? "";
			expect(issue.indexOf(COMMENT_URL.blank)).toBe(-1);
			expect(issue.indexOf(COMMENT_URL.first)).toBeGreaterThan(-1);
		}
	});

	it("requests comments after every repository's issues and keeps same-numbered issues apart", async () => {
		const mock = createMockFetch([...COMMENT_ROUTES, ...LIB_ROUTES]);
		const result = await new GitHubConnector({ repos: ["acme/app", "acme/lib"], fetchImpl: mock.fetchImpl }).fetch();
		expect(mock.requests.map((request) => request.includes("/issues/comments"))).toEqual([false, false, true, true]);
		expect(result.ok).toBe(true);
		if (result.ok) {
			expect(result.documents).toHaveLength(6);
			const app = result.documents.find((d) => d.docId === "acme-app-12")?.content ?? "";
			const lib = result.documents.find((d) => d.docId === "acme-lib-12")?.content ?? "";
			expect(lib.indexOf(COMMENT_URL.lib)).toBeGreaterThan(-1);
			expect(lib.indexOf(COMMENT_URL.first)).toBe(-1);
			expect(app.indexOf(COMMENT_URL.lib)).toBe(-1);
		}
	});

	it("keeps every repository's issues when a comments request fails, and stops asking once rejected", async () => {
		for (const [status, requested, warned] of [
			[500, 2, 1],
			[401, 1, 2],
			[403, 1, 2],
			[429, 1, 2],
		] as const) {
			const mock = createMockFetch([
				{ match: "/repos/acme/app/issues/comments", status },
				COMMENTED_ISSUES_ROUTE,
				...LIB_ROUTES,
			]);
			const result = await new GitHubConnector({
				repos: ["acme/app", "acme/lib"],
				fetchImpl: mock.fetchImpl,
			}).fetch();
			expect(commentRequests(mock.requests)).toHaveLength(requested);
			expect(result.ok).toBe(true);
			if (result.ok) {
				expect(result.documents).toHaveLength(6);
				expect(result.warnings).toHaveLength(warned);
			}
		}
	});
});

describe("GitHubSkill", () => {
	it("indexes and searches with opaque /github sources", async () => {
		const mock = createMockFetch([{ match: "/repos/acme/app/issues", json: ISSUES }]);
		const skill = new GitHubSkill({
			instanceId: "acme",
			connectorOptions: { repos: ["acme/app"], token: "ghp_secret", fetchImpl: mock.fetchImpl },
		});
		expect(skill.describe()).toMatchObject({ name: "github", datasourceId: "github" });
		expect(await skill.index()).toMatchObject({ ok: true, chunkCount: 2 });
		const [method] = skill.retrievalMethods();
		const hits = await method?.retrieve("crash startup config", { topK: 5 });
		expect(hits?.[0]?.source).toMatch(/^\/github\/acme\/chunks\//);
		expect(JSON.stringify(hits)).not.toContain("ghp_secret");
	});

	it("retrieves an issue by its comment text and comment author", async () => {
		const mock = createMockFetch(COMMENT_ROUTES);
		const skill = new GitHubSkill({
			instanceId: "acme",
			connectorOptions: { repos: ["acme/app"], fetchImpl: mock.fetchImpl },
		});
		expect(await skill.index()).toMatchObject({ ok: true, chunkCount: 3 });
		const [method] = skill.retrievalMethods();
		const byText = await method?.retrieve("regression fixture", { topK: 5 });
		expect(byText?.[0]?.source).toBe("/github/acme/chunks/acme-app-12");
		const byAuthor = await method?.retrieve("carol", { topK: 5 });
		expect(byAuthor?.[0]?.source).toBe("/github/acme/chunks/acme-app-13");
		expect(await method?.retrieve("dave", { topK: 5 })).toHaveLength(0);
	});

	it("indexes issue bodies and reports a warning diagnostic when the comments request fails", async () => {
		for (const status of [500, 403]) {
			const mock = createMockFetch([{ match: "/repos/acme/app/issues/comments", status }, COMMENTED_ISSUES_ROUTE]);
			const skill = new GitHubSkill({
				instanceId: "acme",
				connectorOptions: { repos: ["acme/app"], fetchImpl: mock.fetchImpl },
			});
			const indexed = await skill.index();
			expect(indexed).toMatchObject({ ok: true, chunkCount: 3 });
			expect(indexed.diagnostics?.map((diagnostic) => diagnostic.code)).toEqual(["datasource-index-failed"]);
		}
	});
});
