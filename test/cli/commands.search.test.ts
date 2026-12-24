import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import type { Model } from "@earendil-works/pi-ai";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DecisionModelUnavailableError } from "../../src/agent/decision-model-check.ts";
import type { SearchDocumentsResponse } from "../../src/agent/search-documents.ts";
import { runLiteRetrieve } from "../../src/cli/commands/lite-retrieve.ts";
import { classifySearchHealthHint, runSearch } from "../../src/cli/commands/search.ts";
import type { CommandContext } from "../../src/cli/commands/types.ts";
import { ConfigError } from "../../src/cli/config.ts";
import { main } from "../../src/cli/index.ts";
import * as core from "../../src/core.ts";
import { writeFakeMinSyncExecutable } from "../helpers/fake-minsync.ts";

let root: string;
let previousHome: string | undefined;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-search-cli-"));
	previousHome = process.env.HOME;
	process.env.HOME = join(root, "home");
});

afterEach(() => {
	vi.restoreAllMocks();
	if (previousHome === undefined) delete process.env.HOME;
	else process.env.HOME = previousHome;
	rmSync(root, { recursive: true, force: true });
});

function context(positionals: string[], flags: CommandContext["flags"] = {}) {
	const stdout: string[] = [];
	const stderr: string[] = [];
	const ctx: CommandContext = {
		positionals,
		flags,
		json: true,
		debug: false,
		cwd: root,
		stdout: (line) => stdout.push(line),
		stderr: (line) => stderr.push(line),
	};
	return { ctx, stdout, stderr };
}

const response: SearchDocumentsResponse = {
	sessionId: "session",
	query: "query",
	answer: "[1] answer",
	results: [
		{
			number: 1,
			title: "A",
			summary: "answer",
			evidence: [{ excerpt: "answer" }],
			confidence: 1,
		},
	],
	searched: 1,
	warnings: [],
	diagnostics: [],
};

function model(): Model<"openai-responses"> {
	return {
		id: "single-agent",
		name: "Single Agent",
		api: "openai-responses",
		provider: "test",
		baseUrl: "https://example.test/v1",
		reasoning: true,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 1000,
		maxTokens: 100,
	};
}

function completeStream(result: SearchDocumentsResponse = response, onOptions?: (options: unknown) => void) {
	return {
		async *searchDocumentsStream(_query: string, options?: unknown) {
			onOptions?.(options);
			yield { type: "complete" as const, response: result };
		},
	};
}

describe("runSearch", () => {
	it("unloads the in-process embedding model after a completed search so the process can exit", async () => {
		const releaseEmbedders = vi.fn(async () => {});
		const { ctx } = context(["krill habitats"]);
		const code = await runSearch(ctx, { agentFactory: () => completeStream(), releaseEmbedders });
		expect(code).toBe(0);
		expect(releaseEmbedders).toHaveBeenCalledTimes(1);
	});

	it("unloads the in-process embedding model even when the search fails", async () => {
		const releaseEmbedders = vi.fn(async () => {});
		const { ctx } = context(["krill habitats"]);
		const code = await runSearch(ctx, {
			agentFactory: () => ({
				async *searchDocumentsStream() {
					yield* [];
					throw new Error("model exploded");
				},
			}),
			releaseEmbedders,
		});
		expect(code).toBe(1);
		expect(releaseEmbedders).toHaveBeenCalledTimes(1);
	});

	it("exits 3 with the decision-model-unavailable code when the session's decision model cannot answer", async () => {
		const { ctx, stderr } = context(["krill habitats"]);
		const code = await runSearch(ctx, {
			agentFactory: () => ({
				async *searchDocumentsStream() {
					yield* [];
					throw new DecisionModelUnavailableError({
						reason: "unauthorized",
						detail: "[openrouter] HTTP 401: No auth credentials found",
						backend: "openrouter",
						model: "typesafe/jev-1.13",
					});
				},
			}),
			releaseEmbedders: async () => {},
		});
		expect(code).toBe(3);
		const envelope = JSON.parse(stderr.join("\n"));
		expect(envelope).toMatchObject({
			ok: false,
			code: "decision-model-unavailable",
			reason: "unauthorized",
			backend: "openrouter",
			model: "typesafe/jev-1.13",
		});
		expect(envelope.error).toMatch(/cannot be used/u);
		// `autorag health` does not check the decision model, so no hint sends the user there.
		expect(envelope.hint).toBeUndefined();
	});

	it("prints the code and the warning in human output", async () => {
		const { ctx, stderr } = context(["krill habitats"]);
		ctx.json = false;
		await runSearch(ctx, {
			agentFactory: () => ({
				async *searchDocumentsStream() {
					yield* [];
					throw new DecisionModelUnavailableError({
						reason: "missing-credential",
						detail: "No Jev credentials found.",
					});
				},
			}),
			releaseEmbedders: async () => {},
		});
		expect(stderr.join("\n")).toMatch(/^error: \[decision-model-unavailable\] AutoRAG cannot be used/u);
	});

	it("lists every decision model it tried in the JSON envelope", async () => {
		const { ctx, stderr } = context(["krill habitats"]);
		await runSearch(ctx, {
			agentFactory: () => ({
				async *searchDocumentsStream() {
					yield* [];
					throw new DecisionModelUnavailableError(
						{ reason: "missing-credential", detail: "needs OPENROUTER_API_KEY", backend: "openrouter" },
						{
							reason: "unreachable",
							detail: "request timed out",
							backend: "sllm",
							model: "openrouter/qwen/qwen3.7-flash",
						},
					);
				},
			}),
			releaseEmbedders: async () => {},
		});
		const envelope = JSON.parse(stderr.join("\n"));
		expect(envelope.reason).toBe("missing-credential");
		expect(envelope.attempts).toEqual([
			{ reason: "missing-credential", detail: "needs OPENROUTER_API_KEY", backend: "openrouter" },
			{
				reason: "unreachable",
				detail: "request timed out",
				backend: "sllm",
				model: "openrouter/qwen/qwen3.7-flash",
			},
		]);
	});

	it("hands the agent Jev's sLLM fallback, resolved like the decomposition model", async () => {
		let jev: unknown;
		await runSearch(context(["query"]).ctx, {
			modelResolver: () => ({ model: model() }),
			agentFactory: (options) => {
				jev = options.jev;
				return completeStream();
			},
			releaseEmbedders: async () => {},
		});
		expect(jev).toMatchObject({
			backend: "openrouter",
			sllm: { model: { provider: "openrouter", id: "qwen/qwen3.7-flash" } },
		});
	});

	it("reports usage for an empty query", async () => {
		const { ctx, stderr } = context([]);
		expect(await runSearch(ctx, { agentFactory: () => completeStream() })).toBe(2);
		expect(stderr.join("\n")).toContain("Usage");
	});

	it("constructs the agent with one model and credentials", async () => {
		let received: { model?: string; apiKey?: string } = {};
		const { ctx, stdout } = context(["query"]);
		expect(
			await runSearch(ctx, {
				modelResolver: () => ({ model: model(), apiKey: "secret" }),
				agentFactory: (options) => {
					received = { model: options.model?.id, apiKey: options.apiKey };
					return completeStream();
				},
			}),
		).toBe(0);
		expect(received).toEqual({ model: "single-agent", apiKey: "secret" });
		expect(JSON.parse(stdout[0]).answer).toBe("[1] answer");
	});

	it("defaults to readonly permission mode and honours an explicit override", async () => {
		const modes: unknown[] = [];
		const factory = (options: { permissionMode?: unknown }) => {
			modes.push(options.permissionMode);
			return completeStream();
		};
		await runSearch(context(["query"]).ctx, { modelResolver: () => ({ model: model() }), agentFactory: factory });
		await runSearch(context(["query"], { "permission-mode": "full" }).ctx, {
			modelResolver: () => ({ model: model() }),
			agentFactory: factory,
		});
		expect(modes).toEqual(["readonly", "full"]);
	});

	it("forwards retrieval options", async () => {
		let options: unknown;
		const { ctx } = context(["query"], { "top-k": "3", scope: "/docs" });
		await runSearch(ctx, {
			agentFactory: () =>
				completeStream(response, (received) => {
					options = received;
				}),
		});
		expect(options).toMatchObject({ topK: 3, scope: "/docs" });
	});

	it("forwards --mode to routeOverride (and leaves routeOverride unset for auto)", async () => {
		const seen: unknown[] = [];
		const factory = () =>
			completeStream(response, (received) => {
				seen.push(received);
			});

		expect(await runSearch(context(["q"]).ctx, { agentFactory: factory })).toBe(0);
		expect(await runSearch(context(["q"], { mode: "auto" }).ctx, { agentFactory: factory })).toBe(0);
		expect(await runSearch(context(["q"], { mode: "organize" }).ctx, { agentFactory: factory })).toBe(0);
		expect(await runSearch(context(["q"], { mode: "find" }).ctx, { agentFactory: factory })).toBe(0);
		expect(await runSearch(context(["q"], { mode: "automate" }).ctx, { agentFactory: factory })).toBe(0);
		expect(await runSearch(context(["q"], { mode: "extra" }).ctx, { agentFactory: factory })).toBe(0);

		expect(seen).toEqual([
			{},
			{},
			{ routeOverride: "organize" },
			{ routeOverride: "local" },
			{ routeOverride: "config" },
			{ routeOverride: "extra" },
		]);
	});

	it("exits 2 for an invalid --mode value before constructing the agent", async () => {
		const factory = vi.fn(() => completeStream());
		const { ctx, stderr } = context(["q"], { mode: "bogus" });
		expect(await runSearch(ctx, { agentFactory: factory })).toBe(2);
		expect(factory).not.toHaveBeenCalled();
		expect(stderr.join("\n")).toContain("Invalid route mode");
	});

	it("renders progress events before the final response", async () => {
		const { ctx, stdout } = context(["query"]);
		await runSearch(ctx, {
			agentFactory: () => ({
				async *searchDocumentsStream() {
					yield { type: "progress" as const, sessionId: "session", query: "query", text: "checking evidence" };
					yield { type: "complete" as const, response };
				},
			}),
		});
		expect(stdout[0]).toContain("checking evidence");
		expect(JSON.parse(stdout[1]).answer).toBe("[1] answer");
	});

	it("does not fail agent construction for unknown datasource names", async () => {
		const configPath = join(root, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [root],
				workspacePath: root,
				datasources: { "discord-nomadamas": {}, "slack-local": {} },
			}),
		);
		let received: { startupDiagnostics?: unknown; datasourceSkills?: unknown } = {};
		const { ctx, stdout, stderr } = context(["find a local document"], { config: configPath });
		const code = await runSearch(ctx, {
			agentFactory: (options) => {
				received = {
					startupDiagnostics: options.startupDiagnostics,
					datasourceSkills: options.datasourceSkills,
				};
				return completeStream();
			},
		});
		expect(code).toBe(0);
		expect(stderr.join("\n")).not.toMatch(/Unknown datasource/);
		expect(received.datasourceSkills ?? []).toEqual([]);
		expect(received.startupDiagnostics).toEqual([
			expect.objectContaining({
				code: "unknown-datasource-skill",
				severity: "warning",
				source: "datasources",
			}),
		]);
		expect(JSON.parse(stdout[0]).answer).toBe("[1] answer");
	});

	it("renders the preliminary fast answer before the final response", async () => {
		const { ctx, stdout } = context(["query"]);
		await runSearch(ctx, {
			agentFactory: () => ({
				async *searchDocumentsStream() {
					yield {
						type: "preliminary" as const,
						response: { ...response, answer: "[1] fast answer" },
					};
					yield { type: "complete" as const, response };
				},
			}),
		});
		expect(stdout).toHaveLength(2);
		const first = JSON.parse(stdout[0]);
		expect(first.type).toBe("preliminary");
		expect(first.response.answer).toBe("[1] fast answer");
		expect(JSON.parse(stdout[1]).answer).toBe("[1] answer");
	});

	it("marks the preliminary fast answer distinctly in human output", async () => {
		const { ctx, stdout } = context(["query"]);
		ctx.json = false;
		await runSearch(ctx, {
			agentFactory: () => ({
				async *searchDocumentsStream() {
					yield {
						type: "preliminary" as const,
						response: { ...response, answer: "[1] fast answer" },
					};
					yield { type: "complete" as const, response };
				},
			}),
		});
		expect(stdout[0]).toContain("fast answer");
		expect(stdout[0].toLowerCase()).toContain("verif");
		expect(stdout[1]).toContain("[1] answer");
	});

	it("emits each revision between the preliminary and the final response as its own JSON event", async () => {
		const { ctx, stdout } = context(["query"]);
		await runSearch(ctx, {
			agentFactory: () => ({
				async *searchDocumentsStream() {
					yield { type: "preliminary" as const, response: { ...response, answer: "Lyon [1]" } };
					yield {
						type: "revision" as const,
						revision: {
							op: "replace" as const,
							claimId: "c1",
							original: "Lyon [1]",
							replacement: "Paris [2]",
							reason: "Lyon is not the capital",
						},
					};
					yield { type: "complete" as const, response };
				},
			}),
		});
		expect(stdout).toHaveLength(3);
		expect(JSON.parse(stdout[1])).toEqual({
			type: "revision",
			revision: {
				op: "replace",
				claimId: "c1",
				original: "Lyon [1]",
				replacement: "Paris [2]",
				reason: "Lyon is not the capital",
			},
		});
	});

	it("keeps the change marks distinct from a claim's own bullet in human output", async () => {
		const { ctx, stdout } = context(["query"]);
		ctx.json = false;
		await runSearch(ctx, {
			agentFactory: () => ({
				async *searchDocumentsStream() {
					yield {
						type: "revision" as const,
						revision: {
							op: "retract" as const,
							claimId: "c2",
							original: "- Paid monthly [3]",
							reason: "no source",
						},
					};
					yield { type: "complete" as const, response };
				},
			}),
		});
		expect(stdout[0]).toBe(["Retracted c2 — no source", "− - Paid monthly [3]"].join("\n"));
	});

	it("shows a revision in human output as the struck-out original, its replacement and the reason", async () => {
		const { ctx, stdout } = context(["query"]);
		ctx.json = false;
		await runSearch(ctx, {
			agentFactory: () => ({
				async *searchDocumentsStream() {
					yield {
						type: "revision" as const,
						revision: {
							op: "replace" as const,
							claimId: "c1",
							original: "Lyon [1]",
							replacement: "Paris [2]",
							reason: "Lyon is not the capital",
						},
					};
					yield { type: "complete" as const, response };
				},
			}),
		});
		expect(stdout[0]).toBe(["Corrected c1 — Lyon is not the capital", "− Lyon [1]", "+ Paris [2]"].join("\n"));
	});

	it("preserves the preliminary answer and results in the final JSON envelope when verification confirms without changes", async () => {
		const preliminaryResponse: SearchDocumentsResponse = {
			sessionId: "session",
			query: "query",
			answer: "P95 latency threshold is 2000 ms for 10 minutes [1].",
			results: [
				{
					number: 1,
					title: "runbook.txt",
					source: "/corpus/confluence/dsid_9c8c__runbook.txt",
					summary: "threshold",
					evidence: [{ excerpt: "P95 > 2000 ms for 10 min" }],
					confidence: 0.95,
				},
			],
			searched: 4,
			warnings: [],
			diagnostics: [],
		};
		const confirmComplete: SearchDocumentsResponse = {
			sessionId: "session",
			query: "query",
			answer: "Verification complete: the first answer holds up.",
			results: [],
			searched: 12,
			warnings: [],
			diagnostics: [],
		};
		const { ctx, stdout } = context(["query"]);
		await runSearch(ctx, {
			agentFactory: () => ({
				async *searchDocumentsStream() {
					yield { type: "preliminary" as const, response: preliminaryResponse };
					yield {
						type: "complete" as const,
						response: confirmComplete,
						confirmedPreliminary: true,
					};
				},
			}),
		});
		expect(stdout).toHaveLength(2);
		const finalEnvelope = JSON.parse(stdout[1]);
		expect(finalEnvelope.answer).toBe(preliminaryResponse.answer);
		expect(finalEnvelope.results).toHaveLength(1);
		expect(finalEnvelope.results[0].source).toBe("/corpus/confluence/dsid_9c8c__runbook.txt");
		expect(finalEnvelope.verificationNote).toBe("Verification complete: the first answer holds up.");
	});

	it("renders the verified preliminary answer, sources, and verification note in human output on zero-revision confirm", async () => {
		const preliminaryResponse: SearchDocumentsResponse = {
			sessionId: "session",
			query: "query",
			answer: "MRPI weights are 50/30/20 [1].",
			results: [
				{
					number: 1,
					title: "mrpi.txt",
					source: "/corpus/linear/dsid_8412__mrpi.txt",
					summary: "weights",
					evidence: [{ excerpt: "50/30/20" }],
					confidence: 1,
				},
			],
			searched: 2,
			warnings: [],
			diagnostics: [],
		};
		const { ctx, stdout } = context(["query"]);
		ctx.json = false;
		await runSearch(ctx, {
			agentFactory: () => ({
				async *searchDocumentsStream() {
					yield { type: "preliminary" as const, response: preliminaryResponse };
					yield {
						type: "revision" as const,
						revision: {
							op: "confirm" as const,
							claimId: "c1",
							original: "MRPI weights are 50/30/20 [1].",
							reason: "matches primary doc",
						},
					};
					yield {
						type: "complete" as const,
						response: {
							...preliminaryResponse,
							answer: "The first answer holds.",
							results: [],
						},
						confirmedPreliminary: true,
					};
				},
			}),
		});
		expect(stdout).toHaveLength(3);
		expect(stdout[1]).toBe("Checked c1 — matches primary doc");
		expect(stdout[2]).toContain("verified: The first answer holds.");
		expect(stdout[2]).toContain("MRPI weights are 50/30/20 [1].");
		expect(stdout[2]).toContain("/corpus/linear/dsid_8412__mrpi.txt");
	});

	it("includes applied revisions in the final JSON envelope while keeping the revised complete answer", async () => {
		const revisedResponse: SearchDocumentsResponse = {
			...response,
			answer: "Paris [1]",
			results: [
				{
					number: 1,
					title: "atlas.txt",
					source: "/corpus/atlas.txt",
					summary: "capital",
					evidence: [{ excerpt: "Paris" }],
					confidence: 1,
				},
			],
		};
		const { ctx, stdout } = context(["query"]);
		await runSearch(ctx, {
			agentFactory: () => ({
				async *searchDocumentsStream() {
					yield { type: "preliminary" as const, response: { ...response, answer: "Lyon [1]" } };
					yield {
						type: "revision" as const,
						revision: {
							op: "replace" as const,
							claimId: "c1",
							original: "Lyon [1]",
							replacement: "Paris [1]",
							reason: "Lyon is not the capital",
						},
					};
					yield { type: "complete" as const, response: revisedResponse };
				},
			}),
		});
		const finalEnvelope = JSON.parse(stdout[2]);
		expect(finalEnvelope.answer).toBe("Paris [1]");
		expect(finalEnvelope.results[0].source).toBe("/corpus/atlas.txt");
		expect(finalEnvelope.revisions).toEqual([
			{
				op: "replace",
				claimId: "c1",
				original: "Lyon [1]",
				replacement: "Paris [1]",
				reason: "Lyon is not the capital",
			},
		]);
		expect(finalEnvelope.verificationNote).toBeUndefined();
	});

	it("forwards thinking-level flags to the agent", async () => {
		let received: unknown;
		const { ctx } = context(["query"], { "fast-thinking": "low", "final-thinking": "max" });
		expect(
			await runSearch(ctx, {
				agentFactory: (options) => {
					received = options.thinking;
					return completeStream();
				},
			}),
		).toBe(0);
		expect(received).toEqual({ fast: "low", final: "max" });
	});

	it("rejects an unknown thinking level", async () => {
		const { ctx, stderr } = context(["query"], { "final-thinking": "bogus" });
		expect(await runSearch(ctx, { agentFactory: () => completeStream() })).toBe(2);
		expect(stderr.join("\n")).toContain("thinking");
	});
});

describe("classifySearchHealthHint", () => {
	it("classifies model, auth, provider, and timeout failures", () => {
		expect(classifySearchHealthHint(new ConfigError("bad config"))?.reason).toBe("model_resolution");
		expect(classifySearchHealthHint(new Error("401 unauthorized"))?.reason).toBe("auth_missing");
		expect(classifySearchHealthHint(new Error("ENOTFOUND provider"))?.reason).toBe("provider_unreachable");
		expect(classifySearchHealthHint(new Error("request timed out"))?.reason).toBe("timeout");
	});
});

describe("autorag lite retrieve", () => {
	it("returns a deterministic refresh-first JSON envelope instead of claiming success", async () => {
		const configPath = join(root, "lite-config.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [root],
				workspacePath: root,
				memoryPath: join(root, "memory.json"),
				minSync: { autoInstall: false },
				lightfind: false,
			}),
		);
		const out = vi.spyOn(process.stdout, "write").mockReturnValue(true);
		const err = vi.spyOn(process.stderr, "write").mockReturnValue(true);

		const code = await main([
			"lite",
			"retrieve",
			"helper function",
			"--config",
			configPath,
			"--top-k",
			"3",
			"--scope",
			"/docs",
			"--json",
		]);

		const output = [...out.mock.calls, ...err.mock.calls]
			.map(([line]) => String(line))
			.join("")
			.replace(/\s+/gu, "");
		expect(code).toBe(2);
		expect(output).toContain('"ok":false');
		expect(output).toContain('"query":"helperfunction"');
		expect(output).toContain('"diagnostics"');
		expect(output).toContain("index-not-ready");
		expect(output).not.toContain("Unknowncommand");
	});

	function deferred<T>(): { promise: Promise<T>; resolve: (value: T) => void } {
		let resolve!: (value: T) => void;
		const promise = new Promise<T>((resolver) => {
			resolve = resolver;
		});
		return { promise, resolve };
	}

	function fakeRetrieveLite(options: {
		readonly statusGate?: Promise<void>;
		readonly statusDiagnostics?: readonly Record<string, unknown>[];
		readonly stale?: boolean;
	}) {
		mkdirSync(join(root, ".autorag"), { recursive: true });
		writeFileSync(
			join(root, ".autorag", "refresh-complete.json"),
			JSON.stringify({ version: 1, completed: true, parsed: true }),
		);
		const retrieveCalls: { query: string; options: unknown }[] = [];
		const lite = {
			config: { workspacePath: root },
			getRefreshStatus: async () => {
				if (options.statusGate !== undefined) await options.statusGate;
				return {
					state: "success",
					inFlight: false,
					stale: options.stale ?? false,
					diagnostics: options.statusDiagnostics ?? [],
					components: {},
				};
			},
			retrieve: async (query: string, retrieveOptions: unknown) => {
				retrieveCalls.push({ query, options: retrieveOptions });
				return { results: [], diagnostics: [], unsearched: [] };
			},
		} as unknown as core.AutoRAGLite;
		vi.spyOn(core, "createAutoRAGLite").mockReturnValue(lite);
		return { retrieveCalls };
	}

	const staleStatusDiagnostic = {
		code: "stale-index",
		severity: "warning",
		message: "Source /docs is parser-changed since the last refresh; indexes may be stale.",
		source: "/docs",
		reason: "parser-changed",
	};

	it("starts a non-strict retrieve before the staleness check finishes and keeps the stale envelope", async () => {
		const statusGate = deferred<void>();
		const { retrieveCalls } = fakeRetrieveLite({
			statusGate: statusGate.promise,
			stale: true,
			statusDiagnostics: [staleStatusDiagnostic],
		});
		const { ctx, stdout } = context(["helper function"]);
		const pending = runLiteRetrieve(ctx);
		try {
			await vi.waitFor(() => expect(retrieveCalls).toHaveLength(1));
		} finally {
			statusGate.resolve();
		}
		expect(await pending).toBe(0);
		const envelope = JSON.parse(stdout.at(-1) ?? "");
		expect(envelope).toMatchObject({ ok: true, query: "helper function", stale: true });
		expect(envelope.diagnostics).toContainEqual(
			expect.objectContaining({ code: "stale-index", source: "/docs", reason: "parser-changed" }),
		);
	});

	it("keeps strict retrieve serial and refuses a stale index without retrieving", async () => {
		const statusGate = deferred<void>();
		const { retrieveCalls } = fakeRetrieveLite({
			statusGate: statusGate.promise,
			stale: true,
			statusDiagnostics: [staleStatusDiagnostic],
		});
		const { ctx, stdout } = context(["helper function"], { strict: true });
		const pending = runLiteRetrieve(ctx);
		await new Promise((resolve) => setTimeout(resolve, 20));
		expect(retrieveCalls).toHaveLength(0);
		statusGate.resolve();
		expect(await pending).toBe(2);
		expect(retrieveCalls).toHaveLength(0);
		const envelope = JSON.parse(stdout.at(-1) ?? "");
		expect(envelope).toMatchObject({ ok: false, query: "helper function" });
		expect(envelope.diagnostics).toContainEqual(
			expect.objectContaining({ code: "index-not-ready", source: "/docs", reason: "parser-changed" }),
		);
	});

	it("fails a non-strict retrieve on unsupported_protocol even when retrieval succeeds", async () => {
		const { retrieveCalls } = fakeRetrieveLite({
			stale: true,
			statusDiagnostics: [
				{
					code: "minsync-sync-failed",
					severity: "error",
					source: "minsync",
					reason: "unsupported_protocol",
					message: "protocol-failure-token",
				},
			],
		});
		const { ctx, stdout, stderr } = context(["helper function"]);
		expect(await runLiteRetrieve(ctx)).toBe(1);
		expect(retrieveCalls).toHaveLength(1);
		expect(stdout).toEqual([]);
		expect(stderr.join("\n")).toContain("protocol-failure-token");
	});

	it("accepts an empty corpus after a successful refresh", async () => {
		const configPath = join(root, "empty-config.json");
		const emptyDocs = join(root, "empty-docs");
		mkdirSync(emptyDocs, { recursive: true });
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [emptyDocs],
				workspacePath: root,
				memoryPath: join(root, "memory.json"),
				minSync: { autoInstall: false },
				lightfind: false,
			}),
		);
		const out = vi.spyOn(process.stdout, "write").mockReturnValue(true);
		try {
			writeFakeMinSyncExecutable(root);
			vi.stubEnv("PATH", `${root}${delimiter}${process.env.PATH ?? ""}`);
			expect(await main(["lite", "refresh", "--config", configPath, "--json"])).toBe(0);
			expect(await main(["lite", "retrieve", "anything", "--config", configPath, "--json"])).toBe(0);
			const output = String(out.mock.calls.at(-1)?.[0] ?? "");
			expect(JSON.parse(output)).toMatchObject({ ok: true, results: [] });
		} finally {
			vi.unstubAllEnvs();
			vi.restoreAllMocks();
		}
	});
});

describe("autorag search: send_message approval", () => {
	it("hands the agent a terminal approver when a person is at the terminal, and none when piped", async () => {
		const run = async (interactive: boolean) => {
			let approveSend: unknown;
			const { ctx } = context(["tell ops"]);
			await runSearch(ctx, {
				isInteractive: () => interactive,
				agentFactory: (options) => {
					approveSend = options.approveSend;
					return completeStream();
				},
				releaseEmbedders: async () => {},
			});
			return approveSend;
		};
		expect(typeof (await run(true))).toBe("function");
		expect(await run(false)).toBeUndefined();
	});
});
