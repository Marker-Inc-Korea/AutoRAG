import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { runModels } from "../../src/cli/commands/models.ts";
import type { CommandContext } from "../../src/cli/commands/types.ts";
import { buildStoreEntry, mapServerModels } from "../../src/cloud/models.ts";
import { type FakeServer, startFakeServer } from "../cloud/helpers/fake-server.ts";

function context(positionals: string[], flags: CommandContext["flags"] = {}) {
	const stdout: string[] = [];
	const stderr: string[] = [];
	const ctx: CommandContext = {
		positionals,
		flags,
		json: flags.json === true,
		debug: false,
		cwd: "/tmp",
		stdout: (v) => stdout.push(v),
		stderr: (v) => stderr.push(v),
	};
	return { ctx, stdout, stderr };
}

describe("models commands", () => {
	it("no longer manages an embedding cache: prefetch, import and verify are usage errors", async () => {
		for (const sub of ["prefetch", "import", "verify"]) {
			const { ctx, stderr } = context([sub]);
			expect(await runModels(ctx)).toBe(2);
			expect(stderr.join("\n")).toContain("Usage");
		}
	});

	it("lists chat models through the injected pi runtime lister as JSON", async () => {
		const listModels = vi.fn(async () => [
			{ provider: "openai", id: "gpt-6-luna", name: "GPT-6 Luna", api: "openai-responses", available: true },
		]);
		const { ctx, stdout } = context(["list"], { json: true });
		expect(await runModels(ctx, { listModels })).toBe(0);
		expect(listModels).toHaveBeenCalledWith({});
		const parsed = JSON.parse(stdout[0]) as { ok: boolean; action: string; count: number; models: unknown[] };
		expect(parsed).toMatchObject({ ok: true, action: "list", count: 1 });
		expect(parsed.models).toHaveLength(1);
	});

	it("forwards --provider, --search, and --available to the model lister", async () => {
		const listModels = vi.fn(async () => []);
		const { ctx } = context(["list"], { provider: "openai", search: "solar", available: true });
		expect(await runModels(ctx, { listModels })).toBe(0);
		expect(listModels).toHaveBeenCalledWith({ provider: "openai", search: "solar", available: true });
	});

	it("lists a seeded dazzi catalog snapshot, available once signed in", async () => {
		const agentDir = mkdtempSync(join(tmpdir(), "autorag-models-"));
		const previousAgentDir = process.env.PI_CODING_AGENT_DIR;
		const previousBaseUrl = process.env.AUTORAG_BASE_URL;
		process.env.PI_CODING_AGENT_DIR = agentDir;
		// Signed in, the list is read from the server too: the one this snapshot came from.
		const server = await startFakeServer((request) =>
			request.url === "/v1/models"
				? {
						body: {
							object: "list",
							data: [
								{
									id: "anthropic/claude-haiku-5.5",
									name: "Claude Haiku 5.5",
									context_window: 200_000,
									max_output_tokens: 8_192,
								},
							],
						},
					}
				: { status: 404 },
		);
		process.env.AUTORAG_BASE_URL = server.url;
		try {
			const models = mapServerModels({
				object: "list",
				data: [
					{
						id: "anthropic/claude-haiku-5.5",
						name: "Claude Haiku 5.5",
						context_window: 200_000,
						max_output_tokens: 8_192,
					},
				],
			});
			writeFileSync(
				join(agentDir, "models-store.json"),
				JSON.stringify({ dazzi: buildStoreEntry(models, "dazzi", "https://api.dazziapp.com/v1") }),
			);
			writeFileSync(
				join(agentDir, "auth.json"),
				JSON.stringify({
					dazzi: { type: "oauth", access: "dz_login", refresh: "", expires: Number.MAX_SAFE_INTEGER },
				}),
			);

			const { ctx, stdout } = context(["list"], { provider: "dazzi", json: true });
			expect(await runModels(ctx)).toBe(0);

			const parsed = JSON.parse(stdout[0]) as { count: number; models: unknown[] };
			expect(parsed.count).toBe(1);
			expect(parsed.models).toEqual([
				{
					provider: "dazzi",
					id: "anthropic/claude-haiku-5.5",
					name: "Claude Haiku 5.5",
					api: "openai-responses",
					available: true,
				},
			]);
		} finally {
			await server.close();
			if (previousBaseUrl === undefined) delete process.env.AUTORAG_BASE_URL;
			else process.env.AUTORAG_BASE_URL = previousBaseUrl;
			if (previousAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = previousAgentDir;
			rmSync(agentDir, { recursive: true, force: true });
		}
	});

	describe("the hosted plan's list is the server's", () => {
		let agentDir: string;
		let server: FakeServer | undefined;
		const saved = { agentDir: process.env.PI_CODING_AGENT_DIR, baseUrl: process.env.AUTORAG_BASE_URL };

		beforeEach(() => {
			agentDir = mkdtempSync(join(tmpdir(), "autorag-models-live-"));
			process.env.PI_CODING_AGENT_DIR = agentDir;
		});

		afterEach(async () => {
			await server?.close();
			server = undefined;
			if (saved.agentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = saved.agentDir;
			if (saved.baseUrl === undefined) delete process.env.AUTORAG_BASE_URL;
			else process.env.AUTORAG_BASE_URL = saved.baseUrl;
			rmSync(agentDir, { recursive: true, force: true });
		});

		const entry = (id: string) => ({ id, name: id, context_window: 200_000, max_output_tokens: 8_192 });

		function seedSnapshot(ids: readonly string[]): void {
			const models = mapServerModels({ object: "list", data: ids.map(entry) });
			writeFileSync(
				join(agentDir, "models-store.json"),
				JSON.stringify({ dazzi: buildStoreEntry(models, "dazzi", "https://api.dazziapp.com/v1") }),
			);
		}

		const signIn = (): void =>
			writeFileSync(
				join(agentDir, "auth.json"),
				JSON.stringify({
					dazzi: { type: "oauth", access: "dz_login", refresh: "", expires: Number.MAX_SAFE_INTEGER },
				}),
			);

		async function serve(ids: readonly string[]): Promise<FakeServer> {
			server = await startFakeServer((request) =>
				request.url === "/v1/models" ? { body: { object: "list", data: ids.map(entry) } } : { status: 404 },
			);
			process.env.AUTORAG_BASE_URL = server.url;
			return server;
		}

		async function listDazzi(): Promise<string[]> {
			const { ctx, stdout } = context(["list"], { provider: "dazzi", json: true });
			expect(await runModels(ctx)).toBe(0);
			return (JSON.parse(stdout[0]) as { models: { id: string }[] }).models.map((model) => model.id);
		}

		it("shows a model the server added since the snapshot, without signing in again", async () => {
			seedSnapshot(["vendor/main"]);
			signIn();
			await serve(["vendor/main", "qwen/qwen3.8-flash"]);

			expect(await listDazzi()).toEqual(["qwen/qwen3.8-flash", "vendor/main"]);
		});

		it("lists the snapshot when the server cannot be reached", async () => {
			seedSnapshot(["vendor/main"]);
			signIn();
			const plan = await serve(["vendor/main", "qwen/qwen3.8-flash"]);
			await plan.close();
			server = undefined;

			expect(await listDazzi()).toEqual(["vendor/main"]);
		});

		it("asks nothing of the server when signed out", async () => {
			seedSnapshot(["vendor/main"]);
			const plan = await serve(["vendor/main", "qwen/qwen3.8-flash"]);

			await listDazzi();

			expect(plan.requests).toHaveLength(0);
		});

		it("does not read the chat list when listing decision models", async () => {
			signIn();
			const plan = await serve(["vendor/main"]);
			const { ctx } = context(["list"], { provider: "dazzi", decision: true, json: true });

			await runModels(ctx);

			expect(plan.requests.map((request) => request.url)).not.toContain("/v1/models");
		});
	});

	it("lists decision models with --decision, GPT-6 Luna and the hosted Jev among them", async () => {
		const agentDir = mkdtempSync(join(tmpdir(), "autorag-models-decision-"));
		const previousAgentDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = agentDir;
		try {
			const { ctx, stdout } = context(["list"], { decision: true, json: true });
			expect(await runModels(ctx)).toBe(0);
			const parsed = JSON.parse(stdout[0]) as { type: string; models: { provider: string; id: string }[] };
			expect(parsed.type).toBe("decision");
			const ids = parsed.models.map((model) => `${model.provider}/${model.id}`);
			expect(ids).toEqual(
				expect.arrayContaining(["openai/gpt-6-luna", "bivia/dec-1", "dazzi/~typesafe/jev-latest"]),
			);
			// pi's catalog re-versions these on every bump, so match the model family, not a version.
			for (const family of [
				/^openrouter\/.*typesafe\/jev/u,
				/^vercel-ai-gateway\/liquid\/d1/u,
				/gpt-6-luna-decisions$/u,
			]) {
				expect(
					ids.some((id) => family.test(id)),
					String(family),
				).toBe(true);
			}
			// No chat model is a decision model.
			expect(ids).not.toContain("openrouter/qwen/qwen3.7-flash");
		} finally {
			if (previousAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = previousAgentDir;
			rmSync(agentDir, { recursive: true, force: true });
		}
	});

	it("lists the decision models the signed-in hosted plan serves, and only the default when it cannot be asked", async () => {
		const agentDir = mkdtempSync(join(tmpdir(), "autorag-models-dazzi-decision-"));
		const previousAgentDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = agentDir;
		const server = await startFakeServer((request) =>
			request.url === "/v1/models?operation=jev" && request.headers.authorization === "Bearer dz_login"
				? {
						body: {
							object: "list",
							data: [
								{ id: "jev-1.13", object: "model", description: "Jev 1.13 from TypeSafe. Decision model." },
								{
									id: "openai/gpt-6-luna-decisions",
									object: "model",
									description: "GPT-6 Luna served through OpenAI's Decisions API.",
								},
							],
						},
					}
				: { status: 401, body: { error: { message: "bad key" } } },
		);
		vi.stubEnv("AUTORAG_BASE_URL", server.url);
		try {
			writeFileSync(
				join(agentDir, "auth.json"),
				JSON.stringify({
					dazzi: { type: "oauth", access: "dz_login", refresh: "", expires: Number.MAX_SAFE_INTEGER },
				}),
			);
			const signedIn = context(["list"], { decision: true, provider: "dazzi", json: true });
			expect(await runModels(signedIn.ctx)).toBe(0);
			expect(JSON.parse(signedIn.stdout[0] ?? "{}").models).toEqual([
				{ provider: "dazzi", id: "jev-1.13", name: "Jev 1.13 from TypeSafe", api: "jev", available: true },
				{
					provider: "dazzi",
					id: "openai/gpt-6-luna-decisions",
					name: "GPT-6 Luna served through OpenAI's Decisions API",
					api: "jev",
					available: true,
				},
			]);

			// The server cannot be asked (offline, or the key was revoked): the hosted default stays listed.
			await server.close();
			const offline = context(["list"], { decision: true, provider: "dazzi", json: true });
			expect(await runModels(offline.ctx)).toBe(0);
			expect(JSON.parse(offline.stdout[0] ?? "{}").models.map((model: { id: string }) => model.id)).toEqual([
				"~typesafe/jev-latest",
			]);
		} finally {
			vi.unstubAllEnvs();
			await server.close().catch(() => undefined);
			if (previousAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = previousAgentDir;
			rmSync(agentDir, { recursive: true, force: true });
		}
	});

	it("discovers new OpenRouter models via /models and filters by --search", async () => {
		const agentDir = mkdtempSync(join(tmpdir(), "autorag-models-openrouter-"));
		const previousAgentDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = agentDir;
		// pi only refreshes a provider that has a credential, so a runner without OPENROUTER_API_KEY would
		// never ask the fake /models endpoint. Pin a fake key instead of relying on the developer's shell.
		const previousOpenRouterKey = process.env.OPENROUTER_API_KEY;
		process.env.OPENROUTER_API_KEY = "sk-or-test-key";
		const server = await startFakeServer((request) =>
			request.url === "/v1/models"
				? {
						body: {
							data: [
								{
									id: "upstage/solar-mini-4-5-dynamic-test",
									name: "Upstage: Solar Mini 4.5 Dynamic Test",
									context_length: 524_288,
									top_provider: { context_length: 524_288, max_completion_tokens: 131_072 },
									architecture: { input_modalities: ["text"], output_modalities: ["text"] },
									pricing: { prompt: "0.00000001", completion: "0.00000004" },
									supported_parameters: ["reasoning", "tools"],
								},
							],
						},
					}
				: { status: 404 },
		);
		try {
			writeFileSync(
				join(agentDir, "models.json"),
				JSON.stringify({ providers: { openrouter: { baseUrl: `${server.url}/v1` } } }),
			);
			const { ctx, stdout } = context(["list"], {
				provider: "openrouter",
				search: "solar-mini-4-5-dynamic-test",
				json: true,
			});
			expect(await runModels(ctx)).toBe(0);
			const parsed = JSON.parse(stdout[0] ?? "{}") as {
				models: { provider: string; id: string; name: string }[];
			};
			expect(parsed.models).toEqual([
				expect.objectContaining({
					provider: "openrouter",
					id: "upstage/solar-mini-4-5-dynamic-test",
					name: "Upstage: Solar Mini 4.5 Dynamic Test",
				}),
			]);
		} finally {
			await server.close().catch(() => undefined);
			if (previousAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = previousAgentDir;
			if (previousOpenRouterKey === undefined) delete process.env.OPENROUTER_API_KEY;
			else process.env.OPENROUTER_API_KEY = previousOpenRouterKey;
			rmSync(agentDir, { recursive: true, force: true });
		}
	});

	it("lists official Upstage chat models under --provider upstage", async () => {
		const agentDir = mkdtempSync(join(tmpdir(), "autorag-models-upstage-"));
		const previousAgentDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = agentDir;
		try {
			const { ctx, stdout } = context(["list"], { provider: "upstage", json: true });
			expect(await runModels(ctx)).toBe(0);
			const parsed = JSON.parse(stdout[0] ?? "{}") as {
				models: { provider: string; id: string }[];
			};
			const ids = parsed.models.map((m) => m.id);
			expect(ids).toContain("solar-pro-4");
			expect(ids).toContain("solar-mini-4");
			expect(ids).toContain("solar-mini-4-5-preview");
		} finally {
			if (previousAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = previousAgentDir;
			rmSync(agentDir, { recursive: true, force: true });
		}
	});

	it("lists official AI/ML API chat models under --provider aimlapi", async () => {
		const agentDir = mkdtempSync(join(tmpdir(), "autorag-models-aimlapi-"));
		const previousAgentDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = agentDir;
		try {
			const { ctx, stdout } = context(["list"], { provider: "aimlapi", json: true });
			expect(await runModels(ctx)).toBe(0);
			const parsed = JSON.parse(stdout[0] ?? "{}") as {
				models: { provider: string; id: string; api: string }[];
			};
			const ids = parsed.models.map((m) => m.id);
			expect(ids).toContain("openai/gpt-4o-mini");
			expect(ids).toContain("anthropic/claude-sonnet-4-6");
			expect(ids).toContain("google/gemini-2.5-flash");
			expect(parsed.models.every((model) => model.provider === "aimlapi")).toBe(true);
			expect(parsed.models.every((model) => model.api === "openai-completions")).toBe(true);
		} finally {
			if (previousAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = previousAgentDir;
			rmSync(agentDir, { recursive: true, force: true });
		}
	});
});
