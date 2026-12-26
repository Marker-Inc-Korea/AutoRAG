import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { BackendRequest, BackendResponse, JevBackend } from "jev-use";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { createHttpEmbedder } from "../../src/embedding/http-embedder.ts";
import { RetrievalMemory } from "../../src/memory/memory.ts";
import {
	configureSecretRedaction,
	PII_RULE_IDS,
	redactMessages,
	withSecretRedaction,
} from "../../src/privacy/index.ts";
import { OpenRouterReranker } from "../../src/retrieval/rerank.ts";
import { loadPiiCanaries } from "../helpers/pii-canaries.ts";

const canaries = loadPiiCanaries();
const corpus = canaries.map((canary) => canary.text).join("\n");

let root: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-pii-leak-"));
});

afterEach(() => {
	configureSecretRedaction(undefined);
	rmSync(root, { recursive: true, force: true });
});

function leaked(output: string): string[] {
	return canaries.filter((canary) => output.includes(canary.value)).map((canary) => canary.value);
}

async function embedderBody(): Promise<string> {
	let body = "";
	const embedder = createHttpEmbedder({
		protocol: "openai",
		baseUrl: "https://embed.example.test/v1",
		model: "embed-test",
		provider: "openai",
		fetchImpl: async (_input, init) => {
			body = String(init?.body ?? "");
			return new Response(JSON.stringify({ data: [{ index: 0, embedding: [0.1, 0.2] }] }), {
				status: 200,
				headers: { "content-type": "application/json" },
			});
		},
	});
	await embedder.embed([corpus]);
	return body;
}

async function rerankerBody(): Promise<string> {
	let body = "";
	const reranker = new OpenRouterReranker({
		apiKey: "test-key",
		client: {
			async rerank({ requestBody }) {
				body = JSON.stringify(requestBody);
				return { results: [{ index: 0, relevanceScore: 0.95 }] };
			},
		},
	});
	await reranker.rerank(corpus, [{ id: "doc-1", source: "/docs/a.md", content: corpus, score: 0.5, metadata: {} }]);
	return body;
}

async function decisionRequest(): Promise<string> {
	let seen = "";
	const inner: JevBackend = {
		name: "spy",
		async judge(request: BackendRequest): Promise<BackendResponse> {
			seen = JSON.stringify({ state: request.state, questions: request.questions });
			return { probabilities: [] } as unknown as BackendResponse;
		},
	};
	await withSecretRedaction(inner).judge({ state: corpus, questions: [corpus] } as unknown as BackendRequest);
	return seen;
}

function agentMessages(): string {
	const messages: AgentMessage[] = [
		{ role: "user", content: corpus, timestamp: 1 },
		{ role: "user", content: [{ type: "text", text: corpus }], timestamp: 2 },
	];
	return JSON.stringify(redactMessages(messages));
}

function memoryFile(): string {
	const storagePath = join(root, "memory.json");
	const memory = new RetrievalMemory({ storagePath });
	memory.load();
	memory.recordCuratedResultsSession({
		sessionId: "session-1",
		query: corpus,
		results: [
			{
				number: 1,
				title: corpus,
				summary: corpus,
				content: corpus,
				method: "search",
				source: "/docs/a.md",
				evidenceRefs: [{ method: "search", source: "/docs/a.md", content: corpus, stableEvidenceId: "search:1" }],
			},
		],
	});
	memory.recordJudgedEvidence([
		{
			id: "session-1:search:1",
			sessionId: "session-1",
			conversationId: "conversation-1",
			question: corpus,
			searchQuery: corpus,
			method: "search",
			source: "/docs/a.md",
			stableEvidenceId: "search:1",
			resultNumber: 1,
			title: corpus,
			excerpt: corpus,
			probability: 0.9,
			createdAt: 1,
		},
	]);
	memory.save();
	return readFileSync(storagePath, "utf-8");
}

const boundaries: readonly (readonly [string, () => string | Promise<string>])[] = [
	["embedding request body", embedderBody],
	["rerank request body", rerankerBody],
	["decision model request", decisionRequest],
	["agent messages", agentMessages],
	["persisted memory.json", memoryFile],
];

describe("PII leak check", () => {
	it("has canaries for every PII rule", () => {
		expect([...new Set(canaries.map((canary) => canary.rule))].sort()).toEqual([...PII_RULE_IDS].sort());
	});

	it.each(boundaries)("%s carries no canary when privacy.pii is on", async (_name, produce) => {
		configureSecretRedaction({ pii: true });
		expect(leaked(await produce())).toEqual([]);
	});

	it.each(boundaries)("%s is untouched when privacy.pii is unset", async (_name, produce) => {
		expect(leaked(await produce())).toHaveLength(canaries.length);
	});

	it("leaves PII alone when only secret masking is on", async () => {
		configureSecretRedaction({ redact: true });
		expect(leaked(await embedderBody())).toHaveLength(canaries.length);
	});
});
