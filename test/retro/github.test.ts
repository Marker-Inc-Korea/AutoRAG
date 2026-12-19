import { describe, expect, it } from "vitest";
import { ConfigError, DEFAULT_GITHUB_RETRO_FOLDER, normalizePublishConfig } from "../../src/cli/config.ts";
import {
	buildRetroReport,
	collectRetroEvidence,
	createPrivateRepo,
	GitHubPublishError,
	type GitHubPublishRequest,
	githubContentsPath,
	githubLogin,
	githubRepoVisibility,
	listPrivateRepos,
	parseGitHubRepo,
	publishGitHubFile,
	retroRepoFile,
	splitRetroPeriods,
} from "../../src/retro/index.ts";

const local = (year: number, month: number, day: number) => new Date(year, month - 1, day).getTime();

const base: GitHubPublishRequest = {
	apiBase: "https://api.example",
	token: "tok",
	repo: { owner: "me", name: "notes" },
	folder: "회고",
	path: "회고/2026-11-01_11월-회고.md",
	content: "# 회고\n",
	message: "retro: 2026년 11월 회고",
	allowPublicRepo: false,
	overwrite: false,
};

interface Route {
	readonly method: string;
	readonly url: string;
	readonly status: number;
	readonly body: unknown;
}

function fakeGitHub(routes: readonly Route[]) {
	const calls: { method: string; url: string; body?: string }[] = [];
	const fetchImpl = async (url: string, init: RequestInit) => {
		const method = init.method ?? "GET";
		calls.push({ method, url, ...(typeof init.body === "string" ? { body: init.body } : {}) });
		const route = routes.find((candidate) => candidate.method === method && candidate.url === url);
		if (route === undefined) return new Response("not found", { status: 404 });
		return new Response(JSON.stringify(route.body), { status: route.status });
	};
	return { calls, fetchImpl };
}

const repoUrl = "https://api.example/repos/me/notes";
const folderUrl = `${repoUrl}/contents/${encodeURIComponent("회고")}?ref=main`;
const fileUrl = `${repoUrl}/contents/${encodeURIComponent("회고")}/${encodeURIComponent("2026-11-01_11월-회고.md")}`;
const privateRepo: Route = {
	method: "GET",
	url: repoUrl,
	status: 200,
	body: { private: true, default_branch: "main" },
};
const put: Route = {
	method: "PUT",
	url: fileUrl,
	status: 201,
	body: { content: { html_url: "https://github.com/me/notes/blob/main/x.md" } },
};

describe("publish.github config", () => {
	it("requires owner/name and fills defaults", () => {
		expect(normalizePublishConfig({ github: { repo: "me/notes" } }, "publish").github).toEqual({
			repo: "me/notes",
			folder: DEFAULT_GITHUB_RETRO_FOLDER,
			tokenEnv: "GITHUB_TOKEN",
			apiBase: "https://api.github.com",
			allowPublicRepo: false,
		});
		expect(
			normalizePublishConfig({ github: { repo: "me/notes", allowPublicRepo: true } }, "publish").github
				?.allowPublicRepo,
		).toBe(true);
		expect(() => normalizePublishConfig({ github: { repo: "me/notes", allowPublicRepo: "yes" } }, "publish")).toThrow(
			ConfigError,
		);
		expect(
			normalizePublishConfig({ github: { repo: "me/notes", folder: "/journal/retro/" } }, "publish").github?.folder,
		).toBe("journal/retro");
		expect(() => normalizePublishConfig({ github: {} }, "publish")).toThrow(ConfigError);
		expect(() => normalizePublishConfig({ github: { repo: "notes" } }, "publish")).toThrow(ConfigError);
		expect(() => normalizePublishConfig({ github: { repo: "me/notes", folder: "../x" } }, "publish")).toThrow(
			ConfigError,
		);
	});
});

describe("publishGitHubFile", () => {
	it("writes into an existing folder without asking", async () => {
		let asked = false;
		const { calls, fetchImpl } = fakeGitHub([
			privateRepo,
			{ method: "GET", url: folderUrl, status: 200, body: [{ name: "old.md" }] },
			put,
		]);
		const result = await publishGitHubFile(
			{
				...base,
				confirmCreateFolder: async () => {
					asked = true;
					return true;
				},
			},
			fetchImpl,
		);
		expect(asked).toBe(false);
		expect(result).toMatchObject({ branch: "main", created: true, folderCreated: false, isPrivate: true });
		const sent = JSON.parse(calls.find((call) => call.method === "PUT")?.body ?? "{}");
		expect(Buffer.from(sent.content, "base64").toString("utf8")).toBe(base.content);
		expect(sent.branch).toBe("main");
		expect(sent.sha).toBeUndefined();
	});

	it("asks before creating a missing folder and stops when declined or not interactive", async () => {
		const routes = [privateRepo, put];
		const questions: string[] = [];
		const yes = await publishGitHubFile(
			{
				...base,
				confirmCreateFolder: async (folder) => {
					questions.push(folder);
					return true;
				},
			},
			fakeGitHub(routes).fetchImpl,
		);
		expect(questions).toEqual(["회고"]);
		expect(yes.folderCreated).toBe(true);

		const declined = fakeGitHub(routes);
		await expect(
			publishGitHubFile({ ...base, confirmCreateFolder: async () => false }, declined.fetchImpl),
		).rejects.toThrow(GitHubPublishError);
		expect(declined.calls.some((call) => call.method === "PUT")).toBe(false);

		const headless = fakeGitHub(routes);
		await expect(publishGitHubFile(base, headless.fetchImpl)).rejects.toThrow(GitHubPublishError);
		expect(headless.calls.some((call) => call.method === "PUT")).toBe(false);
	});

	it("refuses a public repo without --public and an existing file without --force", async () => {
		const publicRepo = fakeGitHub([{ ...privateRepo, body: { private: false, default_branch: "main" } }]);
		await expect(publishGitHubFile(base, publicRepo.fetchImpl)).rejects.toThrow(GitHubPublishError);
		expect(publicRepo.calls).toHaveLength(1);

		const existing: Route = { method: "GET", url: `${fileUrl}?ref=main`, status: 200, body: { sha: "abc" } };
		const folder: Route = { method: "GET", url: folderUrl, status: 200, body: [] };
		await expect(publishGitHubFile(base, fakeGitHub([privateRepo, folder, existing, put]).fetchImpl)).rejects.toThrow(
			GitHubPublishError,
		);
		const forced = fakeGitHub([privateRepo, folder, existing, put]);
		const result = await publishGitHubFile({ ...base, overwrite: true }, forced.fetchImpl);
		expect(result.created).toBe(false);
		expect(JSON.parse(forced.calls.find((call) => call.method === "PUT")?.body ?? "{}").sha).toBe("abc");
	});
});

describe("github naming", () => {
	it("parses repos and encodes path segments", () => {
		expect(parseGitHubRepo("me/notes")).toEqual({ owner: "me", name: "notes" });
		expect(parseGitHubRepo("bad")).toBeUndefined();
		expect(githubContentsPath("/회고/a b.md")).toBe(`${encodeURIComponent("회고")}/a%20b.md`);
	});

	it("names the file by start date and a short title inside the folder", async () => {
		const retrieve = async () => ({ diagnostics: [], unsearched: [], results: [] });
		const month = buildRetroReport({
			since: local(2026, 11, 1),
			until: local(2026, 12, 1),
			granularity: "month",
			language: "ko",
			probes: ["a"],
			collection: await collectRetroEvidence({
				retrieve,
				periods: splitRetroPeriods(local(2026, 11, 1), local(2026, 12, 1), "month"),
				probes: ["a"],
			}),
		});
		expect(retroRepoFile(month, "회고").path).toBe("회고/2026-11-01_11월-회고.md");
		const week = buildRetroReport({
			since: local(2026, 11, 30),
			until: local(2026, 12, 7),
			granularity: "week",
			language: "en",
			probes: ["a"],
			collection: await collectRetroEvidence({
				retrieve,
				periods: splitRetroPeriods(local(2026, 11, 30), local(2026, 12, 7), "week"),
				probes: ["a"],
			}),
		});
		expect(retroRepoFile(week, "journal").path).toBe("journal/2026-11-30_weekly-retro.md");
		expect(retroRepoFile(week, "journal").content.startsWith("# ")).toBe(true);
	});
});

describe("GitHub account helpers", () => {
	const auth = { apiBase: "https://api.example", token: "tok" };
	const listUrl = "https://api.example/user/repos?visibility=private&affiliation=owner&sort=pushed&per_page=100";

	it("reads the login and lists only private repositories", async () => {
		const { fetchImpl } = fakeGitHub([
			{ method: "GET", url: "https://api.example/user", status: 200, body: { login: "me" } },
			{
				method: "GET",
				url: listUrl,
				status: 200,
				body: [
					{ full_name: "me/work-log", private: true },
					{ full_name: "me/blog", private: false },
				],
			},
		]);
		expect(await githubLogin(auth, fetchImpl)).toBe("me");
		expect(await listPrivateRepos(auth, fetchImpl)).toEqual(["me/work-log"]);
	});

	it("creates private repositories under the user or an organization", async () => {
		const created = { full_name: "me/retro", private: true };
		const { calls, fetchImpl } = fakeGitHub([
			{ method: "POST", url: "https://api.example/user/repos", status: 201, body: created },
			{
				method: "POST",
				url: "https://api.example/orgs/acme/repos",
				status: 201,
				body: { full_name: "acme/retro", private: true },
			},
		]);
		expect(await createPrivateRepo(auth, { owner: "me", name: "retro" }, "me", fetchImpl)).toBe("me/retro");
		expect(await createPrivateRepo(auth, { owner: "acme", name: "retro" }, "me", fetchImpl)).toBe("acme/retro");
		expect(JSON.parse(calls[0]?.body ?? "{}")).toMatchObject({ name: "retro", private: true, auto_init: true });
	});

	it("reports whether a repository is private, public, or missing", async () => {
		const { fetchImpl } = fakeGitHub([
			{ method: "GET", url: "https://api.example/repos/me/a", status: 200, body: { private: true } },
			{ method: "GET", url: "https://api.example/repos/me/b", status: 200, body: { private: false } },
		]);
		expect(await githubRepoVisibility(auth, { owner: "me", name: "a" }, fetchImpl)).toBe("private");
		expect(await githubRepoVisibility(auth, { owner: "me", name: "b" }, fetchImpl)).toBe("public");
		expect(await githubRepoVisibility(auth, { owner: "me", name: "c" }, fetchImpl)).toBe("missing");
	});
});
