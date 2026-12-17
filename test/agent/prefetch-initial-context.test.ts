import { randomUUID } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Context } from "@earendil-works/pi-ai";
import { type FauxProviderRegistration, fauxAssistantMessage } from "@earendil-works/pi-ai";
import { registerFauxProvider } from "@earendil-works/pi-ai/compat";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { baselineJev } from "../helpers/baseline-jev.ts";
import { writeFakeMinSync } from "../helpers/fake-minsync.ts";

let root: string;
let docs: string;
let registrations: FauxProviderRegistration[];

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-prefetch-"));
	docs = join(root, "docs");
	registrations = [];
	mkdirSync(docs, { recursive: true });
	writeFileSync(
		join(docs, "refund-policy.txt"),
		"Refund exceptions require director approval before payout.\nFinance acknowledged the policy in the July review.\n",
	);
});

afterEach(() => {
	for (const registration of registrations) registration.unregister();
	rmSync(root, { recursive: true, force: true });
});

function extractUserText(context: Context): string {
	const chunks: string[] = [];
	for (const message of context.messages) {
		if (message.role !== "user") continue;
		const content = message.content;
		if (typeof content === "string") chunks.push(content);
		else if (Array.isArray(content)) {
			for (const part of content) {
				if (part && typeof part === "object" && "text" in part && typeof part.text === "string") {
					chunks.push(part.text);
				}
			}
		}
	}
	return chunks.join("\n");
}

function emitModel(onPrompt?: (text: string) => void) {
	const registration = registerFauxProvider({ api: `faux-${randomUUID()}`, models: [{ id: "prefetch-model" }] });
	// The model cites evidence by id; this local ref is the absolute path of a
	// real file the model verified itself, which the final emit resolves.
	const refundRef = realpathSync(join(docs, "refund-policy.txt"));
	registration.setResponses([
		(context) => {
			onPrompt?.(extractUserText(context));
			return fauxAssistantMessage([{ type: "text", text: "초기 후보를 확인하고 있습니다." }], {
				stopReason: "stop",
			});
		},
		(context) => {
			onPrompt?.(extractUserText(context));
			return fauxAssistantMessage(`Refund exceptions require director approval. [file:${refundRef}]`, {
				stopReason: "stop",
			});
		},
	]);
	registrations.push(registration);
	return registration.getModel();
}

describe("AutoRAGAgent prefetchInitialRetrievalContext", () => {
	it("injects MinSync source paths into the first search prompt", async () => {
		writeFakeMinSync(join(root, "fake-minsync.mjs"));
		const source = realpathSync(join(docs, "refund-policy.txt"));
		const prompts: string[] = [];
		const agent = new AutoRAGAgent({
			model: emitModel((text) => prompts.push(text)),
			searchPaths: [docs],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { binaryPath: join(root, "fake-minsync.mjs"), autoInstall: false },
			lightfind: false,
			jev: baselineJev(),
		});
		await agent.refresh(true);
		const response = await agent.searchDocuments("refund director approval");
		expect(response.results).toHaveLength(1);
		expect(prompts.join("\n")).toContain(source);
	});

	it("never indexes or prepares during a query, even on a never-refreshed workspace", async () => {
		// Inference must only read prebuilt indexes. Index builds belong to
		// `autorag refresh` / `watch`, never to the turn a user is waiting on.
		const minSyncLog = join(root, "minsync.log");
		writeFakeMinSync(join(root, "fake-minsync.mjs"), minSyncLog);
		const agent = new AutoRAGAgent({
			model: emitModel(),
			searchPaths: [docs],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { binaryPath: join(root, "fake-minsync.mjs"), autoInstall: false },
			lightfind: false,
			jev: baselineJev(),
		});

		await agent.searchDocuments("refund director approval");
		await agent.searchDocuments("refund director approval");
		// Let any detached background work spawn before reading the logs.
		// (ES2022 target: no Promise.withResolvers.)
		await new Promise((resolve) => setTimeout(resolve, 300));

		const readLog = (path: string): string[] =>
			existsSync(path) ? readFileSync(path, "utf8").trim().split("\n").filter(Boolean) : [];
		const minSyncCommands = readLog(minSyncLog).map((line) => (JSON.parse(line) as { args: string[] }).args[0]);
		expect(minSyncCommands.filter((command) => command !== "query")).toEqual([]);
	});

	it("indexes MinSync incrementally on refresh", async () => {
		const minSyncLog = join(root, "minsync.log");
		writeFakeMinSync(join(root, "fake-minsync.mjs"), minSyncLog);
		const second = join(root, "notes");
		mkdirSync(second, { recursive: true });
		writeFileSync(join(second, "memo.txt"), "memo\n");
		const agent = new AutoRAGAgent({
			searchPaths: [docs, second],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { binaryPath: join(root, "fake-minsync.mjs"), autoInstall: false },
			lightfind: false,
		});

		await agent.refresh(false);
		await agent.refresh(false);

		const syncs = readFileSync(minSyncLog, "utf8")
			.trim()
			.split("\n")
			.map((line) => (JSON.parse(line) as { args: string[] }).args)
			.filter((args) => args[0] === "sync");
		expect(syncs).toHaveLength(2);
		// The first refresh builds the index; the second only syncs changes.
		expect(syncs[1]).not.toContain("--full");
	});
	it("collapses duplicate MinSync chunks without dropping distinct candidates", async () => {
		// CDC chunking can surface the same (source, content) pair more than once.
		// Deduplication must drop only the repeat, never the whole candidate set.
		const agent = new AutoRAGAgent({
			model: emitModel(),
			searchPaths: [docs],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			lightfind: false,
		});
		const duplicated = [
			{ id: "1", source: "/docs/a.md", content: "shared boilerplate header", score: 0.9, metadata: {} },
			{ id: "2", source: "/docs/a.md", content: "shared boilerplate header", score: 0.8, metadata: {} },
			{ id: "3", source: "/docs/b.md", content: "unique refund clause", score: 0.7, metadata: {} },
		];
		const internals = agent as unknown as {
			minSyncMethod: unknown;
			prefetchInitialRetrievalContext: (
				query: string,
				searchQueries: readonly string[],
				options: Record<string, unknown>,
			) => Promise<string>;
		};
		internals.minSyncMethod = {
			isReady: () => true,
			isBinaryMissing: () => false,
			retrieve: async () => duplicated,
		};

		const context = await internals.prefetchInitialRetrievalContext("refund", ["refund"], {});

		expect(context).toContain("shared boilerplate header");
		expect(context).toContain("unique refund clause");
		expect(context).toContain("/docs/b.md");
		expect(context.match(/shared boilerplate header/gu)).toHaveLength(1);
	});

	it("keeps a full-length chunk instead of truncating it to a fixed character budget", async () => {
		const agent = new AutoRAGAgent({
			model: emitModel(),
			searchPaths: [docs],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			lightfind: false,
		});
		const longContent = `Refund clause ${"detail ".repeat(120)}`.trim();
		expect(longContent.length).toBeGreaterThan(400);
		const internals = agent as unknown as {
			minSyncMethod: unknown;
			prefetchInitialRetrievalContext: (
				query: string,
				searchQueries: readonly string[],
				options: Record<string, unknown>,
			) => Promise<string>;
		};
		internals.minSyncMethod = {
			isReady: () => true,
			isBinaryMissing: () => false,
			retrieve: async () => [{ id: "1", source: "/docs/long.md", content: longContent, score: 0.9, metadata: {} }],
		};

		const context = await internals.prefetchInitialRetrievalContext("refund", ["refund"], {});

		expect(context).toContain(longContent);
	});

	it("appends lightfind self-IDF file-name hits separately without mixing them into the reranker pool", async () => {
		mkdirSync(join(root, ".autorag", "lightfind"), { recursive: true });
		writeFileSync(join(root, ".autorag", "lightfind", "lightfind.lfdb"), "lfdb");
		const escrowFile = join(docs, "q4-vendor-escrow-addendum.pdf");
		writeFileSync(escrowFile, "escrow");
		const rerankedSources: string[] = [];

		const agent = new AutoRAGAgent({
			model: emitModel(),
			searchPaths: [docs],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			lightfind: {
				binaryPath: "/usr/local/bin/lightfind",
				watch: false,
				run: async (_cmd, args) => {
					if (args[0] === "--version") return { code: 0, stdout: "lightfind 0.2.2\n", stderr: "" };
					if (args[0] === "idf") {
						return {
							code: 0,
							stdout:
								`${JSON.stringify({ path: escrowFile, name: "q4-vendor-escrow-addendum.pdf", type: "file", size: 6, mtime: 100, score: 6.5, matched: ["escrow", "vendor"] })}\n` +
								`${JSON.stringify({ done: true, total: 1, corpus_files: 40, term_df: { escrow: 1, vendor: 1 } })}\n`,
							stderr: "",
						};
					}
					return { code: 2, stdout: "", stderr: "unexpected" };
				},
			},
		});
		const internals = agent as unknown as {
			minSyncMethod: unknown;
			reranker: unknown;
			prefetchInitialRetrievalContext: (
				query: string,
				searchQueries: readonly string[],
				options: Record<string, unknown>,
			) => Promise<string>;
		};
		internals.reranker = {
			describe: () => ({ name: "fake", provider: "fake", model: "fake-rerank", available: true }),
			rerank: async (_query: string, candidates: readonly { readonly source: string }[]) => {
				rerankedSources.push(...candidates.map((c) => c.source));
				return candidates;
			},
		};
		const policyFile = join(docs, "refund-policy.txt");
		const notesFile = join(docs, "meeting-notes.txt");
		writeFileSync(notesFile, "Weekly sync notes.");
		internals.minSyncMethod = {
			isReady: () => true,
			isBinaryMissing: () => false,
			retrieve: async () => [
				{
					id: "1",
					source: policyFile,
					content: "Refund exceptions require director approval.",
					score: 0.9,
					metadata: {},
				},
				{ id: "2", source: notesFile, content: "Weekly sync notes.", score: 0.5, metadata: {} },
			],
		};

		const context = await internals.prefetchInitialRetrievalContext(
			"Who approves the vendor escrow addendum?",
			["Who approves the vendor escrow addendum?"],
			{},
		);

		expect(rerankedSources).toEqual([policyFile, notesFile]);
		expect(rerankedSources).not.toContain(escrowFile);
		expect(context).toContain("Matching file names (lightfind):");
		expect(context).toContain(escrowFile);
		expect(context).toContain("escrow");
	});

	it("injects lightfind self-IDF file-name candidates into extra-routed turns", async () => {
		mkdirSync(join(root, ".autorag", "lightfind"), { recursive: true });
		writeFileSync(join(root, ".autorag", "lightfind", "lightfind.lfdb"), "lfdb");
		const filingFile = join(docs, "AMD_2025_Q2_Earnings_Call.mp3");
		writeFileSync(filingFile, "audio");

		const agent = new AutoRAGAgent({
			model: emitModel(),
			searchPaths: [docs],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			lightfind: {
				binaryPath: "/usr/local/bin/lightfind",
				watch: false,
				run: async (_cmd, args) => {
					if (args[0] === "--version") return { code: 0, stdout: "lightfind 0.2.2\n", stderr: "" };
					if (args[0] === "idf") {
						return {
							code: 0,
							stdout:
								`${JSON.stringify({ path: filingFile, name: "AMD_2025_Q2_Earnings_Call.mp3", type: "file", size: 5, mtime: 100, score: 8.2, matched: ["amd", "earnings"] })}\n` +
								`${JSON.stringify({ done: true, total: 1, corpus_files: 30, term_df: { amd: 1, earnings: 1 } })}\n`,
							stderr: "",
						};
					}
					return { code: 2, stdout: "", stderr: "unexpected" };
				},
			},
		});

		const plainPrompt = agent.buildExtraPrompt("What is 2 + 2?");
		expect(plainPrompt).toContain("no prefetched retrieval and no follow-up turn");
		expect(plainPrompt).not.toContain("Matching file names (lightfind):");

		const capturedPrompts: string[] = [];
		const internals = agent as unknown as {
			minSyncMethod: unknown;
			planQuery: () => Promise<unknown>;
			runActionTurn: (
				session: unknown,
				signal: AbortSignal,
				turn: { readonly id: string; readonly label: string; readonly prompt: string },
				transcript: unknown,
			) => Promise<string | undefined>;
			jev: unknown;
		};
		internals.minSyncMethod = {
			isReady: () => true,
			isBinaryMissing: () => false,
			retrieve: async () => [],
		};
		internals.jev = {
			check: async () => ({ ok: true, backend: "test", model: "test" }),
		};
		internals.planQuery = async () => ({
			route: "extra",
			queries: ["What was AMD's Q2 2025 earnings impact?"],
			datasources: [],
			web: false,
		});
		internals.runActionTurn = async (_session, _signal, turn) => {
			capturedPrompts.push(turn.prompt);
			return "Answered from AMD earnings call.";
		};

		await agent.searchDocuments("What was AMD's Q2 2025 earnings impact?");

		expect(capturedPrompts).toHaveLength(1);
		expect(capturedPrompts[0]).toContain("Matching file names (lightfind):");
		expect(capturedPrompts[0]).toContain(filingFile);
		expect(capturedPrompts[0]).not.toContain("no prefetched retrieval");
	});
});
