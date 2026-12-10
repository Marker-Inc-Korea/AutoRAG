import { describe, expect, it, vi } from "vitest";
import { createTranscriptTranslator, TRANSCRIPT_TRANSLATION_MODEL } from "../../src/parser/transcript-translate.ts";

interface CapturedRequest {
	readonly url: string;
	readonly init: RequestInit | undefined;
}

function captureFetch(response: () => Response): { fetchImpl: typeof fetch; requests: CapturedRequest[] } {
	const requests: CapturedRequest[] = [];
	const fetchImpl = (async (url: string | URL | Request, init?: RequestInit) => {
		requests.push({ url: String(url), init });
		return response();
	}) as unknown as typeof fetch;
	return { fetchImpl, requests };
}

function translationResponse(content: unknown): Response {
	return new Response(JSON.stringify({ choices: [{ message: { content } }] }), {
		status: 200,
		headers: { "Content-Type": "application/json" },
	});
}

describe("createTranscriptTranslator", () => {
	it("posts the qwen-mt request shape and returns the trimmed content", async () => {
		const { fetchImpl, requests } = captureFetch(() => translationResponse("  안녕하세요  "));
		const translate = createTranscriptTranslator({
			baseUrl: "https://example.test/v1/",
			apiKey: "test-key",
			targetLang: "Korean",
			fetchImpl,
		});

		expect(await translate("hello world")).toBe("안녕하세요");
		expect(requests).toHaveLength(1);
		expect(requests[0]!.url).toBe("https://example.test/v1/chat/completions");
		expect(requests[0]!.init?.method).toBe("POST");
		const headers = requests[0]!.init?.headers as Record<string, string>;
		expect(headers.Authorization).toBe("Bearer test-key");
		expect(headers["Content-Type"]).toBe("application/json");
		expect(JSON.parse(String(requests[0]!.init?.body))).toEqual({
			model: TRANSCRIPT_TRANSLATION_MODEL,
			messages: [{ role: "user", content: "hello world" }],
			stream: false,
			translation_options: { source_lang: "auto", target_lang: "Korean" },
		});
		expect(TRANSCRIPT_TRANSLATION_MODEL).toBe("qwen-mt-flash");
	});

	it("redacts secrets in the outbound request body when redaction is enabled", async () => {
		vi.stubEnv("AUTORAG_REDACT_SECRETS", "1");
		try {
			const secret = `AKIA${"ABCD".repeat(4)}`;
			const { fetchImpl, requests } = captureFetch(() => translationResponse("번역됨"));
			const translate = createTranscriptTranslator({
				baseUrl: "https://example.test/v1",
				apiKey: "test-key",
				targetLang: "Korean",
				fetchImpl,
			});

			await translate(`회의에서 ${secret} 키를 공유했다`);

			const body = JSON.parse(String(requests[0]!.init?.body)) as {
				messages: { content: string }[];
			};
			expect(body.messages[0]!.content).not.toContain(secret);
			expect(body.messages[0]!.content).toContain("[REDACTED:aws-access-token]");
		} finally {
			vi.unstubAllEnvs();
		}
	});

	it("normalizes a multi-line translation to a single line", async () => {
		const { fetchImpl } = captureFetch(() => translationResponse("Let's start\n  today's meeting.\n"));
		const translate = createTranscriptTranslator({
			baseUrl: "https://example.test/v1",
			apiKey: "test-key",
			targetLang: "English",
			fetchImpl,
		});
		expect(await translate("오늘 회의를 시작하겠습니다.")).toBe("Let's start today's meeting.");
	});

	it("surfaces the HTTP status and body verbatim on failure", async () => {
		const { fetchImpl } = captureFetch(() => new Response("invalid api key", { status: 401 }));
		const translate = createTranscriptTranslator({
			baseUrl: "https://example.test/v1",
			apiKey: "test-key",
			targetLang: "English",
			fetchImpl,
		});

		await expect(translate("hello")).rejects.toThrow("HTTP 401");
		await expect(translate("hello")).rejects.toThrow("invalid api key");
	});

	it("rejects an empty content string", async () => {
		const { fetchImpl } = captureFetch(() => translationResponse("   "));
		const translate = createTranscriptTranslator({
			baseUrl: "https://example.test/v1",
			apiKey: "test-key",
			targetLang: "English",
			fetchImpl,
		});
		await expect(translate("hello")).rejects.toThrow();
	});

	it("rejects a payload without choices content", async () => {
		const { fetchImpl } = captureFetch(() => new Response(JSON.stringify({ choices: [] }), { status: 200 }));
		const translate = createTranscriptTranslator({
			baseUrl: "https://example.test/v1",
			apiKey: "test-key",
			targetLang: "English",
			fetchImpl,
		});
		await expect(translate("hello")).rejects.toThrow();
	});

	it("combines the caller signal with the request signal", async () => {
		const { fetchImpl, requests } = captureFetch(() => translationResponse("hola"));
		const translate = createTranscriptTranslator({
			baseUrl: "https://example.test/v1",
			apiKey: "test-key",
			targetLang: "Spanish",
			fetchImpl,
		});
		const controller = new AbortController();
		controller.abort();

		await translate("hello", controller.signal);
		expect(requests[0]!.init?.signal?.aborted).toBe(true);
	});

	it("aborts the request when the timeout elapses", async () => {
		const fetchImpl = ((_url: string | URL | Request, init?: RequestInit) =>
			new Promise<Response>((_resolve, reject) => {
				init?.signal?.addEventListener("abort", () => reject(init.signal?.reason));
			})) as unknown as typeof fetch;
		const translate = createTranscriptTranslator({
			baseUrl: "https://example.test/v1",
			apiKey: "test-key",
			targetLang: "English",
			fetchImpl,
			timeoutMs: 20,
		});

		await expect(translate("hello")).rejects.toHaveProperty("name", "TimeoutError");
	});
});
