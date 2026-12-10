import { randomUUID } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Context } from "@earendil-works/pi-ai";
import { type FauxProviderRegistration, fauxAssistantMessage } from "@earendil-works/pi-ai";
import { registerFauxProvider } from "@earendil-works/pi-ai/compat";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import type { RetrievalOptions } from "../../src/retrieval/types.ts";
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

	it("reports the sources that changed since the index once per baseline search", async () => {
		const agent = new AutoRAGAgent({
			model: emitModel(),
			searchPaths: [docs],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			lightfind: false,
		});
		const internals = agent as unknown as {
			minSyncMethod: unknown;
			routingDiagnostics: { code: string; severity: string; source?: string }[];
			prefetchInitialRetrievalContext: (
				query: string,
				searchQueries: readonly string[],
				options: Record<string, unknown>,
			) => Promise<string>;
		};
		const changed = [
			{ virtualPath: "/docs/plan.md", sourcePath: "/docs/plan.md", outcome: "reread" as const },
			{
				virtualPath: "/docs/scan.pdf",
				sourcePath: "/docs/scan.pdf",
				outcome: "kept" as const,
				reason: "not-rereadable" as const,
			},
		];
		internals.minSyncMethod = {
			isReady: () => true,
			isBinaryMissing: () => false,
			retrieve: async (_query: string, options: RetrievalOptions) => {
				options.onSourceChanged?.({ method: "minsync", changed });
				return [
					{
						id: "1",
						source: "/docs/plan.md",
						content: "Launch date is December 30.",
						score: 0.9,
						metadata: { sourceChange: "reread", lineNumber: 2, lineEnd: 2 },
					},
					{
						id: "2",
						source: "/docs/scan.pdf",
						content: "Scanned launch memo.",
						score: 0.8,
						metadata: { sourceChange: "kept" },
					},
				];
			},
		};

		await internals.prefetchInitialRetrievalContext("launch", ["launch", "launch date"], {});

		const reported = internals.routingDiagnostics.filter((entry) => entry.code === "retrieval-source-changed");
		expect(reported.map((entry) => [entry.severity, entry.source])).toEqual([
			["warning", "semantic_search_local_docs"],
		]);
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
});
