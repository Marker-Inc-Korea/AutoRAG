import { mkdtempSync, rmSync } from "node:fs";
import { createServer, type Server } from "node:http";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { DatasourceSkillRegistry } from "../../src/datasource/registry.ts";
import {
	buildExtensionDatasourceSkills,
	configureExtension,
	createExtensionSecretManager,
	createMemorySecretStore,
	healthcheckExtension,
	installExtensionFromLocal,
	setExtensionSecretValue,
} from "../../src/extensions/index.ts";

const tempDirs: string[] = [];
const servers: Server[] = [];

function makeTempDir(prefix: string): string {
	const dir = mkdtempSync(join(tmpdir(), prefix));
	tempDirs.push(dir);
	return dir;
}

async function startMockServer(
	handler: (req: { url: string; auth: string | undefined }) => { status: number; body: unknown },
): Promise<string> {
	const server = createServer((req, res) => {
		const out = handler({ url: req.url ?? "/", auth: req.headers.authorization });
		res.statusCode = out.status;
		res.setHeader("Content-Type", "application/json");
		res.end(JSON.stringify(out.body));
	});
	servers.push(server);
	await new Promise<void>((resolveListen) => server.listen(0, "127.0.0.1", resolveListen));
	const addr = server.address();
	if (addr === null || typeof addr === "string") throw new Error("Failed to bind mock server");
	return `http://127.0.0.1:${addr.port}`;
}

afterEach(async () => {
	while (servers.length > 0) {
		const s = servers.pop()!;
		await new Promise<void>((resolveClose) => s.close(() => resolveClose()));
	}
	while (tempDirs.length > 0) {
		rmSync(tempDirs.pop()!, { recursive: true, force: true });
	}
});

describe("real community datasource extensions (Canvas LMS & Jupyter Server)", () => {
	it("installs, healthchecks, indexes, searches, and previews the Canvas LMS extension", async () => {
		const baseUrl = await startMockServer(({ url, auth }) => {
			if (auth !== "Bearer canvas-test-token") {
				return { status: 401, body: { errors: [{ message: "Invalid access token" }] } };
			}
			if (url.startsWith("/api/v1/users/self/profile")) {
				return { status: 200, body: { id: 1, name: "Kyounghoon Student" } };
			}
			if (url.startsWith("/api/v1/courses?")) {
				return {
					status: 200,
					body: [
						{
							id: 101,
							name: "Database Systems",
							course_code: "CS301",
							syllabus_body: "<p>Midterm 30%, Final 40%, Assignments 30%. Three absences fail.</p>",
						},
					],
				};
			}
			if (url.startsWith("/api/v1/courses/101/assignments")) {
				return {
					status: 200,
					body: [
						{
							id: 501,
							name: "B+ Tree Indexing Lab",
							due_at: "2026-12-31T23:59:00Z",
							points_possible: 100,
							description: "<p>Implement split and range scan on leaf pages.</p>",
							submission: { workflow_state: "unsubmitted" },
						},
					],
				};
			}
			if (url.startsWith("/api/v1/courses/101/discussion_topics")) {
				return {
					status: 200,
					body: [
						{
							id: 901,
							title: "Midterm Room Change",
							posted_at: "2026-12-20T09:00:00Z",
							message: "<p>Exam moved to Engineering Hall 402.</p>",
						},
					],
				};
			}
			return { status: 404, body: { error: "not found" } };
		});

		const home = makeTempDir("autorag-canvas-home-");
		const workspace = makeTempDir("autorag-canvas-ws-");
		const secrets = createExtensionSecretManager(createMemorySecretStore());
		const canvasExtDir = resolve("examples/extensions/canvas-lms");

		await installExtensionFromLocal(canvasExtDir, { home });
		configureExtension("canvas-lms", { baseUrl }, { home });

		const unauthed = await healthcheckExtension("canvas-lms", { home, secrets });
		expect(unauthed.ok).toBe(false);
		expect(unauthed.reason).toBe("auth");

		await setExtensionSecretValue("canvas-lms", "CANVAS_API_TOKEN", "canvas-test-token", { home, secrets });
		const authed = await healthcheckExtension("canvas-lms", { home, secrets });
		expect(authed.ok).toBe(true);

		const built = buildExtensionDatasourceSkills({ home, workspaceRoot: workspace, secrets });
		expect(built.loadedIds).toEqual(["canvas-lms"]);
		expect(built.skills.length).toBe(1);

		const registry = new DatasourceSkillRegistry();
		registry.register(built.skills[0]!);
		const skill = registry.get("canvas-lms")!.skill;

		const indexResult = await skill.index();
		expect(indexResult.ok).toBe(true);
		if (indexResult.ok) expect(indexResult.chunkCount).toBeGreaterThanOrEqual(3);

		const methods = skill.retrievalMethods();
		const hits = await methods[0]!.retrieve("B+ Tree Indexing", { topK: 5 });
		expect(hits.length).toBeGreaterThan(0);
		expect(hits[0]!.content).toContain("B+ Tree Indexing Lab");

		const filters = await skill.searchFilters?.();
		expect(filters?.length).toBe(1);
		expect(filters?.[0]?.values[0]?.id).toBe("/canvas-lms/default/courses/CS301");

		const preview = await skill.preview?.("/canvas-lms/default/courses/CS301/assignments/501");
		expect(preview?.kind).toBe("web");
	});

	it("installs, healthchecks, indexes, and searches the Jupyter Server extension", async () => {
		const baseUrl = await startMockServer(({ url, auth }) => {
			if (auth !== "token jup-secret-42") {
				return { status: 403, body: { message: "Forbidden" } };
			}
			if (url.startsWith("/api/contents?content=")) {
				return {
					status: 200,
					body: {
						type: "directory",
						path: "",
						content: [{ type: "notebook", path: "experiments/eval.ipynb" }],
					},
				};
			}
			if (url.startsWith("/api/contents/experiments/eval.ipynb")) {
				return {
					status: 200,
					body: {
						type: "notebook",
						path: "experiments/eval.ipynb",
						last_modified: "2026-12-25T10:00:00Z",
						content: {
							cells: [
								{ cell_type: "markdown", source: ["# Macro F1 Comparison\n", "Baseline vs Reranked"] },
								{
									cell_type: "code",
									source: ["print('RUN-DEMO-COMPARISON-OK', 0.914)"],
									outputs: [{ output_type: "stream", text: "RUN-DEMO-COMPARISON-OK 0.914\n" }],
								},
							],
						},
					},
				};
			}
			return { status: 404, body: { message: "Not Found" } };
		});

		const home = makeTempDir("autorag-jupyter-home-");
		const workspace = makeTempDir("autorag-jupyter-ws-");
		const secrets = createExtensionSecretManager(createMemorySecretStore());
		const jupyterExtDir = resolve("examples/extensions/jupyter-server");

		await installExtensionFromLocal(jupyterExtDir, { home });
		configureExtension("jupyter-server", { baseUrl }, { home });
		await setExtensionSecretValue("jupyter-server", "JUPYTER_TOKEN", "jup-secret-42", { home, secrets });

		const hc = await healthcheckExtension("jupyter-server", { home, secrets });
		expect(hc.ok).toBe(true);

		const built = buildExtensionDatasourceSkills({ home, workspaceRoot: workspace, secrets });
		expect(built.loadedIds).toEqual(["jupyter-server"]);
		const skill = built.skills[0]!;
		const indexed = await skill.index();
		expect(indexed.ok).toBe(true);
		if (indexed.ok) expect(indexed.chunkCount).toBe(2);

		const grepHits = await skill.grep?.("RUN-DEMO-COMPARISON-OK");
		expect(grepHits?.length).toBe(2);
		expect(grepHits?.[0]?.source).toContain("experiments/eval.ipynb");
	});
});
