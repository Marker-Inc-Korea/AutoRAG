import { afterEach, describe, expect, it, vi } from "vitest";
import { buildDatasourceSkills } from "../../../src/datasource/skills/factory.ts";
import { JupyterConnector } from "../../../src/datasource/skills/jupyter/connector.ts";
import { JupyterSkill } from "../../../src/datasource/skills/jupyter/skill.ts";
import type { Embedder } from "../../../src/embedding/embedder.ts";
import { createMockFetch, type MockRoute } from "../../fixtures/mock-fetch.ts";

const BASE_URL = "http://127.0.0.1:8888";

function directory(path: string, entries: readonly { path: string; type: string }[]) {
	return {
		type: "directory",
		path,
		name: path.split("/").pop() ?? "",
		content: entries.map((entry) => ({ ...entry, name: entry.path.split("/").pop(), content: null })),
	};
}

function experimentNotebook(table: string, marker: string) {
	return {
		nbformat: 4,
		nbformat_minor: 5,
		metadata: {},
		cells: [
			{ cell_type: "markdown", metadata: {}, source: "# 모의 분류 실험" },
			{ cell_type: "markdown", metadata: {}, source: "" },
			{ cell_type: "markdown", metadata: {}, source: table },
			{
				cell_type: "code",
				metadata: {},
				execution_count: 1,
				source: "print('done')",
				outputs: [{ output_type: "stream", name: "stdout", text: `${marker}\n` }],
			},
		],
	};
}

function notebookModel(path: string, content: unknown) {
	return { type: "notebook", path, name: path.split("/").pop(), last_modified: "2026-12-01T00:00:00Z", content };
}

const COMPARISON_TABLE = "### 두 평가 비교\n| 지표 | 개발 | 봉인 |\n|---|---:|---:|\n| Macro F1 | 0.710 | 0.745 |";
const DEVELOPMENT_TABLE = "### 개발 평가\n| 지표 | 개발 |\n|---|---:|\n| Macro F1 | 0.710 |";

function serverRoutes(): MockRoute[] {
	return [
		{
			match: "/api/contents?type=directory",
			json: directory("", [
				{ path: "comparison", type: "directory" },
				{ path: "development", type: "directory" },
				{ path: "README.md", type: "file" },
			]),
		},
		{
			match: "/api/contents/comparison?type=directory",
			json: directory("comparison", [{ path: "comparison/run.ipynb", type: "notebook" }]),
		},
		{
			match: "/api/contents/development?type=directory",
			json: directory("development", [{ path: "development/run.ipynb", type: "notebook" }]),
		},
		{
			match: "/api/contents/comparison/run.ipynb?type=notebook",
			json: notebookModel("comparison/run.ipynb", experimentNotebook(COMPARISON_TABLE, "RUN-DEMO-COMPARISON-OK")),
		},
		{
			match: "/api/contents/development/run.ipynb?type=notebook",
			json: notebookModel("development/run.ipynb", experimentNotebook(DEVELOPMENT_TABLE, "RUN-DEMO-DEVELOPMENT-OK")),
		},
	];
}

afterEach(() => {
	vi.unstubAllGlobals();
	vi.unstubAllEnvs();
});

describe("JupyterConnector", () => {
	it("requires an http(s) baseUrl and a root without dot segments", async () => {
		expect(await new JupyterConnector({}).fetch()).toMatchObject({ ok: false, reason: "not-configured" });
		expect(await new JupyterConnector({ baseUrl: "file:///srv/notebooks" }).fetch()).toMatchObject({
			ok: false,
			reason: "not-configured",
		});
		const mock = createMockFetch(serverRoutes());
		expect(
			await new JupyterConnector({ baseUrl: BASE_URL, root: "../secrets", fetchImpl: mock.fetchImpl }).fetch(),
		).toMatchObject({ ok: false, reason: "not-configured" });
		expect(mock.requests).toEqual([]);
	});

	it("walks folders and emits one document per non-empty cell keyed by path and 1-based cell index", async () => {
		const mock = createMockFetch(serverRoutes());
		const result = await new JupyterConnector({ baseUrl: BASE_URL, fetchImpl: mock.fetchImpl }).fetch();
		expect(result.ok).toBe(true);
		if (!result.ok) return;
		expect(result.documents.map((document) => document.docId)).toEqual([
			"comparison/run.ipynb#cell-1",
			"comparison/run.ipynb#cell-3",
			"comparison/run.ipynb#cell-4",
			"development/run.ipynb#cell-1",
			"development/run.ipynb#cell-3",
			"development/run.ipynb#cell-4",
		]);
		const table = result.documents.find((document) => document.docId === "comparison/run.ipynb#cell-3");
		expect(table).toMatchObject({
			hierarchy: ["contents", "comparison", "run.ipynb", "cells", "3"],
			metadata: { path: "comparison/run.ipynb", cellIndex: 3, cellType: "markdown" },
			publishedAt: Date.parse("2026-12-01T00:00:00Z"),
		});
		expect(table?.content).toBe(COMPARISON_TABLE);
		const output = result.documents.find((document) => document.docId === "comparison/run.ipynb#cell-4");
		expect(output?.metadata).toMatchObject({ cellIndex: 4, cellType: "code" });
		expect(output?.content).toContain("RUN-DEMO-COMPARISON-OK");
		expect(mock.requests.some((request) => request.includes("README.md"))).toBe(false);
	});

	it("limits requests to the configured root and skips entries the server reports outside it", async () => {
		const mock = createMockFetch([
			{
				match: "/api/contents/comparison?type=directory",
				json: directory("comparison", [
					{ path: "comparison/run.ipynb", type: "notebook" },
					{ path: "development/run.ipynb", type: "notebook" },
					{ path: "comparison/../secret.ipynb", type: "notebook" },
				]),
			},
			...serverRoutes(),
		]);
		const result = await new JupyterConnector({
			baseUrl: `${BASE_URL}/`,
			root: "/comparison/",
			fetchImpl: mock.fetchImpl,
		}).fetch();
		expect(result.ok).toBe(true);
		if (!result.ok) return;
		expect(new Set(result.documents.map((document) => document.metadata?.path))).toEqual(
			new Set(["comparison/run.ipynb"]),
		);
		expect(result.warnings).toHaveLength(2);
		expect(mock.requests.every((request) => request.includes("/api/contents/comparison"))).toBe(true);
	});

	it("keeps a JupyterHub-style base path and percent-encodes path segments", async () => {
		const mock = createMockFetch([
			{
				match: "/user/me/api/contents?type=directory",
				json: directory("", [{ path: "실험/실험기록.ipynb", type: "notebook" }]),
			},
			{
				match: `/user/me/api/contents/${encodeURIComponent("실험")}/${encodeURIComponent("실험기록.ipynb")}?type=notebook`,
				json: notebookModel("실험/실험기록.ipynb", experimentNotebook(COMPARISON_TABLE, "OK")),
			},
		]);
		const result = await new JupyterConnector({ baseUrl: `${BASE_URL}/user/me`, fetchImpl: mock.fetchImpl }).fetch();
		expect(result.ok).toBe(true);
		if (result.ok) expect(result.documents[0]?.docId).toBe("실험/실험기록.ipynb#cell-1");
	});

	it.each([
		[401, "auth"],
		[403, "permission"],
		[404, "not-configured"],
		[500, "api-error"],
	] as const)("maps HTTP %i on the root folder to %s with the status and body kept", async (status, reason) => {
		vi.stubEnv("JUPYTER_TEST_TOKEN_ENV", "secret-token");
		const mock = createMockFetch([{ match: "/api/contents", status, text: `{"message": "server said ${status}"}` }]);
		const result = await new JupyterConnector({
			baseUrl: BASE_URL,
			tokenEnv: "JUPYTER_TEST_TOKEN_ENV",
			fetchImpl: mock.fetchImpl,
		}).fetch();
		expect(result).toMatchObject({ ok: false, reason });
		if (!result.ok) {
			expect(result.message).toContain(`HTTP ${status}`);
			expect(result.message).toContain(`server said ${status}`);
		}
	});

	it("treats a 403 sent without any token as an auth failure", async () => {
		const mock = createMockFetch([{ match: "/api/contents", status: 403, text: '{"message": "Forbidden"}' }]);
		const withoutToken = await new JupyterConnector({
			baseUrl: BASE_URL,
			tokenEnv: "JUPYTER_TEST_UNSET_ENV",
			fetchImpl: mock.fetchImpl,
		}).fetch();
		expect(withoutToken).toMatchObject({ ok: false, reason: "auth" });
		if (!withoutToken.ok) expect(withoutToken.message).toContain("JUPYTER_TEST_UNSET_ENV");
		vi.stubEnv("JUPYTER_TEST_TOKEN_ENV", "secret-token");
		expect(
			await new JupyterConnector({
				baseUrl: BASE_URL,
				tokenEnv: "JUPYTER_TEST_TOKEN_ENV",
				fetchImpl: mock.fetchImpl,
			}).fetch(),
		).toMatchObject({ ok: false, reason: "permission" });
	});

	it("fails the whole fetch on a 401 for a notebook", async () => {
		const mock = createMockFetch([
			{ match: "/api/contents/comparison/run.ipynb", status: 401, text: "token expired" },
			...serverRoutes(),
		]);
		expect(await new JupyterConnector({ baseUrl: BASE_URL, fetchImpl: mock.fetchImpl }).fetch()).toMatchObject({
			ok: false,
			reason: "auth",
		});
	});

	it("degrades a failing folder or a malformed notebook to a warning and keeps the rest", async () => {
		const mock = createMockFetch([
			{ match: "/api/contents/development?type=directory", status: 500, text: "boom" },
			{
				match: "/api/contents/comparison/run.ipynb?type=notebook",
				json: notebookModel("comparison/run.ipynb", { nbformat: 4 }),
			},
			...serverRoutes(),
		]);
		const result = await new JupyterConnector({ baseUrl: BASE_URL, fetchImpl: mock.fetchImpl }).fetch();
		expect(result).toMatchObject({ ok: true, documents: [] });
		if (result.ok) {
			expect(result.warnings).toHaveLength(2);
			expect(result.warnings?.some((warning) => warning.includes("HTTP 500"))).toBe(true);
			expect(result.warnings?.some((warning) => warning.startsWith("comparison/run.ipynb:"))).toBe(true);
		}
	});

	it("reports a network failure as unavailable with the underlying error", async () => {
		const mock = createMockFetch([{ match: "/api/contents", networkError: true }]);
		const result = await new JupyterConnector({ baseUrl: BASE_URL, fetchImpl: mock.fetchImpl }).fetch();
		expect(result).toMatchObject({ ok: false, reason: "unavailable" });
		if (!result.ok) expect(result.message).toContain("fetch failed");
	});

	it("sends the token from tokenEnv in the Authorization header and refuses redirects", async () => {
		vi.stubEnv("JUPYTER_TEST_TOKEN_ENV", "secret-token");
		const seen: RequestInit[] = [];
		const mock = createMockFetch(serverRoutes());
		const fetchImpl = (async (input: string | URL | Request, init?: RequestInit) => {
			if (init !== undefined) seen.push(init);
			return mock.fetchImpl(input, init);
		}) as typeof fetch;
		await new JupyterConnector({ baseUrl: BASE_URL, tokenEnv: "JUPYTER_TEST_TOKEN_ENV", fetchImpl }).fetch();
		expect(seen.length).toBeGreaterThan(0);
		for (const init of seen) {
			expect((init.headers as Record<string, string>).Authorization).toBe("token secret-token");
			expect(init.redirect).toBe("error");
			expect(init.method).toBe("GET");
		}
	});
});

describe("JupyterSkill", () => {
	it("indexes cells and returns the comparison table cell with its notebook location", async () => {
		const mock = createMockFetch(serverRoutes());
		const skill = new JupyterSkill({ connectorOptions: { baseUrl: BASE_URL, fetchImpl: mock.fetchImpl } });
		expect(skill.describe()).toMatchObject({ name: "jupyter", datasourceId: "jupyter", type: "jupyter-notebooks" });
		expect(await skill.index()).toMatchObject({ ok: true, chunkCount: 6 });
		const [method] = skill.retrievalMethods();
		const hits = await method?.retrieve("Macro F1 봉인", { topK: 3 });
		expect(hits?.[0]?.source).toMatch(/^\/jupyter\/default\/chunks\//);
		expect(hits?.[0]?.metadata).toMatchObject({
			path: "comparison/run.ipynb",
			cellIndex: 3,
			cellType: "markdown",
			hierarchy: "contents/comparison/run.ipynb/cells/3",
		});
		const grep = await skill.grep("RUN-DEMO-COMPARISON-OK", { literal: true });
		expect(grep.map((hit) => hit.source)).toEqual(["/jupyter/default/contents/comparison/run.ipynb/cells/4"]);
	});

	it("tells an auth failure apart from an empty server", async () => {
		const denied = new JupyterSkill({
			connectorOptions: {
				baseUrl: BASE_URL,
				fetchImpl: createMockFetch([{ match: "/api/contents", status: 401 }]).fetchImpl,
			},
		});
		expect(await denied.index()).toMatchObject({ ok: false, code: "datasource-auth-error" });
		const empty = new JupyterSkill({
			connectorOptions: {
				baseUrl: BASE_URL,
				fetchImpl: createMockFetch([{ match: "/api/contents", json: directory("", []) }]).fetchImpl,
			},
		});
		const result = await empty.index();
		expect(result).toMatchObject({ ok: true, chunkCount: 0 });
		expect(result.diagnostics.map((diagnostic) => diagnostic.code)).toEqual(["datasource-empty"]);
	});
});

function conceptEmbedder(): Embedder {
	const sealed = (text: string) => (text.includes("봉인") || text.includes("held-out") ? 1 : 0);
	const title = (text: string) => (text.includes("모의") || text.includes("mock") ? 1 : 0);
	return {
		identity: async () => ({ provider: "stub", model: "concept", dimension: 3 }),
		embed: async (texts) => texts.map((text) => [sealed(text), title(text), 0.01]),
	};
}

describe("JupyterSkill semantic retrieval", () => {
	it("serves only lexical retrieval without an embedder", () => {
		const skill = new JupyterSkill({ connectorOptions: { baseUrl: BASE_URL } });
		expect(skill.retrievalMethods().map((method) => method.describe().name)).toEqual(["jupyter-lexical"]);
	});

	it("finds a cell by meaning when the query shares no word with it", async () => {
		const mock = createMockFetch(serverRoutes());
		const skill = new JupyterSkill({
			connectorOptions: { baseUrl: BASE_URL, fetchImpl: mock.fetchImpl },
			semantic: { embedder: conceptEmbedder() },
		});
		expect(await skill.index()).toMatchObject({ ok: true, chunkCount: 6, diagnostics: [] });
		const methods = skill.retrievalMethods();
		expect(methods.map((method) => [method.describe().name, method.describe().type])).toEqual([
			["jupyter-lexical", "bm25"],
			["jupyter-semantic", "vector"],
		]);
		const query = "held-out evaluation";
		expect(await methods[0]?.retrieve(query, { topK: 3 })).toEqual([]);
		const hits = await methods[1]?.retrieve(query, { topK: 1 });
		expect(hits?.[0]?.source).toMatch(/^\/jupyter\/default\/chunks\//);
		expect(hits?.[0]?.metadata).toMatchObject({
			method: "jupyter-semantic",
			path: "comparison/run.ipynb",
			cellIndex: 3,
			cellType: "markdown",
		});
	});

	it("keeps the lexical index and reports a warning when the embedder fails", async () => {
		const mock = createMockFetch(serverRoutes());
		const failing: Embedder = {
			identity: async () => ({ provider: "stub", model: "concept", dimension: 3 }),
			embed: async () => {
				throw new Error("embedding gateway unavailable");
			},
		};
		const skill = new JupyterSkill({
			connectorOptions: { baseUrl: BASE_URL, fetchImpl: mock.fetchImpl },
			semantic: { embedder: failing },
		});
		const result = await skill.index();
		expect(result).toMatchObject({ ok: true, chunkCount: 6 });
		expect(result.diagnostics.map((diagnostic) => [diagnostic.code, diagnostic.severity])).toEqual([
			["datasource-index-failed", "warning"],
		]);
		const [lexical, semantic] = skill.retrievalMethods();
		expect((await lexical?.retrieve("Macro F1 봉인", { topK: 3 }))?.length).toBeGreaterThan(0);
		expect(await semantic?.retrieve("held-out evaluation", { topK: 3 })).toEqual([]);
	});
});

describe("jupyter factory registration", () => {
	it("adds semantic retrieval when an embedder is supplied, unless the connector turns it off", () => {
		const embedding = { embedder: conceptEmbedder() };
		const names = (connector: Record<string, unknown>) =>
			buildDatasourceSkills({ lab: { type: "jupyter", connector } }, undefined, embedding).skills.flatMap((skill) =>
				skill.retrievalMethods().map((method) => method.describe().name),
			);
		expect(names({ baseUrl: BASE_URL })).toEqual(["lab-lexical", "lab-semantic"]);
		expect(names({ baseUrl: BASE_URL, semantic: false })).toEqual(["lab-lexical"]);
		expect(names({ baseUrl: BASE_URL, semantic: { enabled: false } })).toEqual(["lab-lexical"]);
	});

	it("builds a jupyter skill and ignores a literal token in config", async () => {
		const seen: RequestInit[] = [];
		const mock = createMockFetch([{ match: "/api/contents", json: directory("", []) }]);
		vi.stubGlobal("fetch", (async (input: string | URL | Request, init?: RequestInit) => {
			if (init !== undefined) seen.push(init);
			return mock.fetchImpl(input, init);
		}) as typeof fetch);
		const { skills, unknown } = buildDatasourceSkills({
			lab: {
				type: "jupyter",
				connector: { baseUrl: BASE_URL, token: "literal-token", tokenEnv: "JUPYTER_TEST_UNSET_ENV" },
			},
		});
		expect(unknown).toEqual([]);
		expect(skills.map((skill) => [skill.describe().name, skill.describe().type])).toEqual([
			["lab", "jupyter-notebooks"],
		]);
		expect(await skills[0]?.index()).toMatchObject({ ok: true });
		expect(seen.length).toBe(1);
		expect(((seen[0]?.headers ?? {}) as Record<string, string>).Authorization).toBeUndefined();
	});
});
