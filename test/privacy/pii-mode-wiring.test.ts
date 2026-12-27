import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { JevBackend } from "jev-use";
import { afterEach, describe, expect, it } from "vitest";
import type { AutoRAGLite } from "../../src/core.ts";
import { createHttpEmbedder } from "../../src/embedding/http-embedder.ts";
import {
	configureSecretRedaction,
	redactMessages,
	redactTextForSurface,
	redactValueForSurface,
	withSecretRedaction,
} from "../../src/privacy/index.ts";
import { createOutboundGateway } from "../../src/relay/outbound-gateway.ts";

const SAMPLE = "성명: 홍길동, 주민번호 900101-1234568, 우리은행 1002-123-456789, kim@corp.kr";

afterEach(() => {
	configureSecretRedaction(undefined);
});

describe("three-tier PII wiring across surfaces", () => {
	it("defaults to remote-only: local and mcp keep PII raw while remote masks PII", () => {
		expect(redactTextForSurface(SAMPLE, "local", {})).toBe(SAMPLE);
		expect(redactTextForSurface(SAMPLE, "mcp", {})).toBe(SAMPLE);
		const remote = redactTextForSurface(SAMPLE, "remote", {});
		expect(remote).toBe("성명: [KR_PERSON], 주민번호 [KR_RRN], 우리은행 [BANK_ACCOUNT], [EMAIL]");
	});

	it("masks PII across local, mcp, messages, and jev backend when piiMode is all", async () => {
		configureSecretRedaction({ piiMode: "all" });

		const local = redactTextForSurface(SAMPLE, "local", {});
		expect(local).toBe("성명: [KR_PERSON], 주민번호 [KR_RRN], 우리은행 [BANK_ACCOUNT], [EMAIL]");
		expect(redactValueForSurface({ body: SAMPLE, id: "keep-id" }, "mcp", {})).toEqual({
			body: local,
			id: "keep-id",
		});

		const messages = [{ role: "user", content: SAMPLE, timestamp: 1 }] as unknown as AgentMessage[];
		const maskedMessages = redactMessages(messages);
		expect((maskedMessages[0] as unknown as { content: string }).content).toBe(local);

		let seenState = "";
		const backend: JevBackend = {
			name: "spy",
			judge: async (req) => {
				seenState = String(req.state);
				return { answers: [] };
			},
		};
		await withSecretRedaction(backend).judge({ state: SAMPLE, questions: [] });
		expect(seenState).toBe(local);
	});

	it("routes http-embedder to local vs remote surface based on loopback host", async () => {
		const seen: string[][] = [];
		const fakeFetch = (async (_url: string | URL | Request, init?: RequestInit) => {
			const body = JSON.parse(String(init?.body ?? "{}")) as { input?: string[]; inputs?: string[] };
			seen.push(body.input ?? body.inputs ?? []);
			return Response.json({ data: [{ index: 0, embedding: [0.1, 0.2] }] });
		}) as typeof fetch;

		const localEmbedder = createHttpEmbedder({
			protocol: "openai",
			baseUrl: "http://127.0.0.1:18080/v1",
			model: "local-emb",
			provider: "local",
			env: {},
			fetchImpl: fakeFetch,
		});
		const remoteEmbedder = createHttpEmbedder({
			protocol: "openai",
			baseUrl: "https://api.openai.com/v1",
			model: "text-embedding-3-small",
			provider: "openai",
			env: {},
			fetchImpl: fakeFetch,
		});

		await localEmbedder.embed([SAMPLE]);
		await remoteEmbedder.embed([SAMPLE]);
		expect(seen[0]![0]).toBe(SAMPLE);
		expect(seen[1]![0]).toBe("성명: [KR_PERSON], 주민번호 [KR_RRN], 우리은행 [BANK_ACCOUNT], [EMAIL]");

		configureSecretRedaction({ piiMode: "off" });
		await remoteEmbedder.embed([SAMPLE]);
		expect(seen[2]![0]).toBe(SAMPLE);

		configureSecretRedaction({ piiMode: "all" });
		await localEmbedder.embed([SAMPLE]);
		expect(seen[3]![0]).toBe("성명: [KR_PERSON], 주민번호 [KR_RRN], 우리은행 [BANK_ACCOUNT], [EMAIL]");
	});

	it("switches outbound gateway default mode to full-access when piiMode is off", async () => {
		const lite = {
			config: { searchPaths: [], excludePaths: [], workspacePath: "/tmp" },
			getRefreshStatus: async () => ({
				state: "success",
				inFlight: false,
				stale: false,
				diagnostics: [{ message: SAMPLE }],
			}),
		} as unknown as AutoRAGLite;

		const gateway = createOutboundGateway({
			lite,
			tokens: [{ id: "t", label: "agent", token: "tok" }],
		});

		const remoteModeRes = await gateway({
			method: "GET",
			path: "/api/status",
			headers: { authorization: "Bearer tok" },
		});
		expect(remoteModeRes.headers["x-dazzi-access-mode"]).toBe("pii-redacted");
		expect(remoteModeRes.body).not.toContain("홍길동");

		configureSecretRedaction({ piiMode: "off" });
		const offModeRes = await gateway({
			method: "GET",
			path: "/api/status",
			headers: { authorization: "Bearer tok" },
		});
		expect(offModeRes.headers["x-dazzi-access-mode"]).toBe("full-access");
		expect(offModeRes.body).toContain("홍길동");
	});
});
