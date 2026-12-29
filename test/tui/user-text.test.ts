import { type ExtensionAPI, initTheme, UserMessageComponent } from "@earendil-works/pi-coding-agent";
import { stripTerminalSequences, visibleWidth } from "@earendil-works/pi-tui";
import { beforeAll, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { formatLatePrefetchBlocks } from "../../src/agent/progressive-prefetch.ts";
import { buildSelfConfigPrompt } from "../../src/agent/self-config.ts";
import { originalUserText, registerUserText, renderQuestion } from "../../src/tui/user-text.ts";
import { plain } from "./panel-harness.ts";

const QUESTIONS = [
	"임대차 계약의 해지 통보 기간은?",
	"Which files mention a deadline?",
	"첫 줄\n\n둘째 문단\n- 항목",
	"Query: what does this prefix mean?\n\nInitial thoughts",
	"## User request\n\nis a heading I typed",
];

const skill = { name: "organize", path: "/skills/organize/SKILL.md", content: "body" } as never;
const agent = Object.create(AutoRAGAgent.prototype) as AutoRAGAgent;
Object.defineProperty(agent, "askUserOffered", { value: false });

describe("originalUserText", () => {
	it.each(QUESTIONS)("recovers %j from every generated prompt", (question) => {
		const single = (options: object, steers: string[] = []) =>
			agent.buildSinglePassPrompt(question, options, "[e1] /docs/a.md", steers);
		expect(originalUserText(single({}))).toBe(question);
		expect(originalUserText(single({ topK: 5 }))).toBe(question);
		expect(originalUserText(single({ topK: 5, scope: "/docs/**" }))).toBe(question);
		expect(originalUserText(single({ scope: "/docs" }, ["집주인 말고 세입자", "다시"]))).toBe(question);
		expect(originalUserText(agent.buildExtraPrompt(question))).toBe(question);
		expect(originalUserText(agent.buildExtraPrompt(question, "Files:\n/a.md"))).toBe(question);
		expect(originalUserText(agent.buildOrganizePrompt(question, skill))).toBe(question);
	});

	it("recovers the request from configuration prompts", () => {
		for (const hostContext of [undefined, { surface: "dazzi" as const }]) {
			const prompt = buildSelfConfigPrompt({
				query: "모델을 바꿔줘\n\n그리고 확인",
				configPath: "/tmp/config.json",
				agentDir: "/tmp/agent",
				skill,
				...(hostContext === undefined ? {} : { hostContext: hostContext as never }),
			});
			expect(originalUserText(prompt)).toBe("모델을 바꿔줘\n\n그리고 확인");
		}
	});

	it("returns an empty text for generated continuations", () => {
		const continuation =
			"Apply the latest correction: search or verify further if it needs that, then reply with the complete final answer";
		expect(originalUserText(continuation)).toBe("");
		expect(
			originalUserText(
				`While the search ran, the user corrected it:\n- 다시\nThe first answer predates these corrections; follow them over it.\n\n${continuation}`,
			),
		).toBe("");
		expect(originalUserText(formatLatePrefetchBlocks([{ sourceLabel: "datasource:kakao", text: "x" }]))).toBe("");
		expect(originalUserText("Your previous turn hit the output token limit before finishing. Write it")).toBe("");
	});

	it("leaves ordinary text alone", () => {
		for (const text of [...QUESTIONS, "Query: find it", "Goal: ship the report", ""]) {
			expect(originalUserText(text)).toBeUndefined();
		}
	});
});

describe("registerUserText", () => {
	beforeAll(() => initTheme("dark"));

	function startTerminal() {
		let start: ((event: unknown, ctx: unknown) => void) | undefined;
		registerUserText({
			on: (_event: string, handler: typeof start) => {
				start = handler;
			},
			registerMarkdownTransformer: () => undefined,
		} as unknown as ExtensionAPI);
		start?.({}, { mode: "tui", hasUI: false });
	}

	it("leaves the user message of pi alone until a terminal session starts", () => {
		expect(new UserMessageComponent("q").render(60)).toHaveLength(3);
		startTerminal();
		startTerminal();
		expect(new UserMessageComponent("q").render(60)).toHaveLength(1);
	});

	function transformer() {
		let registered: ((markdown: string, context: never) => string) | undefined;
		let types: readonly string[] | undefined;
		registerUserText({
			on: () => undefined,
			registerMarkdownTransformer: (fn: never, options?: { messageTypes?: readonly string[] }) => {
				registered = fn;
				types = options?.messageTypes;
			},
		} as unknown as ExtensionAPI);
		return { transform: registered as never, types };
	}

	const rows = (text: string, width: number) =>
		new UserMessageComponent(text, undefined, 1, [transformer().transform])
			.render(width)
			.map((row) => stripTerminalSequences(row));

	it("runs on user messages only", () => {
		expect(transformer().types).toEqual(["user"]);
	});

	it("draws one prompt glyph before the recovered question", () => {
		for (const text of ["한국어 질문입니다", agent.buildSinglePassPrompt("한국어 질문입니다", {}, "base")]) {
			const drawn = rows(text, 60);
			expect(drawn.filter((row) => row.includes("❯"))).toEqual([expect.stringContaining("❯ 한국어 질문입니다")]);
			expect(drawn.every((row) => visibleWidth(row) <= 60)).toBe(true);
		}
	});

	it("adds no blank row of its own above or below a question", () => {
		startTerminal();
		const zones = (drawn: readonly string[]) => drawn.join("").match(/133;[ABC]/gu);
		for (const [text, count] of [
			["질문", 1],
			["첫 줄\n\n둘째 문단", 3],
		] as const) {
			const component = new UserMessageComponent(text, undefined, 1, [transformer().transform]);
			const drawn = component.render(60);
			expect(drawn).toHaveLength(count);
			expect(stripTerminalSequences(drawn[0] ?? "").trim()).not.toBe("");
			expect(stripTerminalSequences(drawn.at(-1) ?? "").trim()).not.toBe("");
			expect(zones(drawn)).toEqual(["133;A", "133;B", "133;C"]);
			expect(component.render(60)).toBe(drawn);
			const pending = renderQuestion(text, 60, plain);
			expect(pending).toHaveLength(count);
			expect(zones(pending)).toBeNull();
		}
	});

	it("draws no bidi override and keeps joined emoji", () => {
		const drawn = rows("a\u202eb 👨‍👩‍👧 한글", 60).join("");
		expect(drawn).toContain("ab 👨‍👩‍👧 한글");
	});

	it("draws nothing for a generated continuation", () => {
		expect(rows("Your previous turn hit the output token limit before finishing.", 60)).toEqual([]);
	});

	it("keeps a pasted code block intact", () => {
		const drawn = rows("```ts\nconst a = 1;\n```", 60).join("\n");
		expect(drawn.match(/❯/g)).toHaveLength(1);
		expect(drawn).toContain("const a = 1;");
	});
});
