import { spawnSync } from "node:child_process";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { estimateTextTokens, estimateTextTokensUpperBound } from "../../src/agent/token-count.ts";

const REPO_ROOT = resolve(import.meta.dirname, "..", "..");

describe("lazy tokenizer short-circuit", () => {
	it("estimateTextTokensUpperBound always bounds exact BPE count from above", () => {
		const samples = [
			"",
			"hello world",
			"안녕하세요 반갑습니다 프로젝트 일정과 예산 보고서를 확인해 주세요.",
			"日本語のテスト文字列と中文测试字符串",
			"!@#$%^&*()_+-=[]{};:'\",.<>/?\\|~`0123456789\u0000\ufffd".repeat(50),
			"🚀🔥💡✨".repeat(40),
			"a ".repeat(1_000),
		];
		for (const sample of samples) {
			expect(estimateTextTokensUpperBound(sample)).toBeGreaterThanOrEqual(estimateTextTokens(sample));
		}
	});

	it("skips loading gpt-tokenizer when fast byte upper bound fits within budget and still recovers on overflow", () => {
		const script = `
			import { createContextTokenGuardedTransform, estimateContextMessageTokens } from "./src/agent/context-token-guard.ts";
			import { isTokenizerLoaded, estimateTextTokens, estimateTextTokensUpperBound } from "./src/agent/token-count.ts";
			import { noteContextOverflow } from "./src/cloud/context-overflow.ts";

			const model = {
				id: "lazy-test",
				name: "Lazy test",
				api: "test-api",
				provider: "test-provider",
				baseUrl: "http://localhost",
				reasoning: false,
				input: ["text"],
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
				contextWindow: 200_000,
				maxTokens: 4_096,
			};
			const sys = "You are a helpful assistant. ".repeat(100);
			const transform = createContextTokenGuardedTransform(model, undefined, {
				upperBound: () => estimateTextTokensUpperBound(sys),
				exact: () => estimateTextTokens(sys),
			});
			const messages = [
				{ role: "user", content: "find quarterly budget report", timestamp: 1 },
				{
					role: "toolResult",
					toolCallId: "c1",
					toolName: "custom_dump",
					content: [{ type: "text", text: "x".repeat(40_000) }],
					isError: false,
					timestamp: 2,
				},
			];
			const first = await transform(messages);
			const loadedAfterNormalTurn = isTokenizerLoaded();

			noteContextOverflow(model);
			const retried = await transform(messages);
			const loadedAfterOverflow = isTokenizerLoaded();
			const originalTokens = estimateContextMessageTokens(messages, false);
			const retriedTokens = estimateContextMessageTokens(retried, false);

			console.log(JSON.stringify({
				sameRef: first === messages,
				loadedAfterNormalTurn,
				loadedAfterOverflow,
				retriedTrimmed: retried !== messages && retriedTokens < originalTokens,
			}));
		`;
		const result = spawnSync(process.execPath, ["--experimental-strip-types", "--input-type=module", "-e", script], {
			cwd: REPO_ROOT,
			encoding: "utf8",
		});
		expect(result.status).toBe(0);
		const payload = JSON.parse(result.stdout.trim()) as {
			sameRef: boolean;
			loadedAfterNormalTurn: boolean;
			loadedAfterOverflow: boolean;
			retriedTrimmed: boolean;
		};
		expect(payload).toEqual({
			sameRef: true,
			loadedAfterNormalTurn: false,
			loadedAfterOverflow: true,
			retriedTrimmed: true,
		});
	});
});
