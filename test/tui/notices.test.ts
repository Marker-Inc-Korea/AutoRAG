import { type ExtensionAPI, initTheme } from "@earendil-works/pi-coding-agent";
import { type Component, stripTerminalSequences, visibleWidth } from "@earendil-works/pi-tui";
import { beforeAll, describe, expect, it } from "vitest";
import { DecisionModelUnavailableError } from "../../src/agent/decision-model-error.ts";
import { MinSyncRequiredError } from "../../src/minsync/errors.ts";
import {
	ERROR_TYPE,
	INTERRUPTED_ENTRY,
	type NoticeDetails,
	RERANK_FAILED_TYPE,
	UPDATE_TYPE,
} from "../../src/tui/contract.ts";
import { describeFailure, registerNotices } from "../../src/tui/notices.ts";

const KEY = ["sk-or", "v1", "4f9d2a7c1e8b3f6a5d0c9e7b2a4f8d1c6e3b5a9f7d2c4e8b1a6f3d5c9e7b2a4f"].join("-");

beforeAll(() => initTheme("dark"));

const decision = (reason: ConstructorParameters<typeof DecisionModelUnavailableError>[0]["reason"]) =>
	new DecisionModelUnavailableError({ reason, detail: "detail", backend: "openrouter", model: "x/y" });

describe("describeFailure", () => {
	it.each([
		[decision("missing-credential"), "/login"],
		[decision("unauthorized"), "/login"],
		[decision("model-not-found"), "jev.model"],
		[decision("payment-required"), "jev.backend"],
		[decision("unsupported-question"), "autorag models list --decision"],
		[decision("disabled"), "jev"],
		[Object.assign(new Error("nope"), { status: 401 }), "/login"],
		[new Error("403 Forbidden"), "/login"],
		[new Error("No API key found for openrouter"), "/login"],
		[new MinSyncRequiredError("missing"), "/refresh"],
	])("names the command that fixes %s", (error, token) => {
		expect(describeFailure(error, undefined).action).toContain(token);
	});

	it("separates retryable failures from login failures", () => {
		const network = Object.assign(new Error("fetch failed"), {
			cause: Object.assign(new Error("connect"), { code: "ECONNREFUSED" }),
		});
		for (const error of [
			decision("rate-limited"),
			decision("unreachable"),
			decision("invalid-response"),
			new Error("429 Rate limit reached"),
			network,
		]) {
			const details = describeFailure(error, undefined);
			expect(details.action).toBeDefined();
			expect(details.action).not.toContain("/login");
		}
	});

	it("does not take a number inside an ordinary message for a status", () => {
		const details = describeFailure(new Error("Indexed 401 files, then page 403 broke\nsecond line"), "질문");
		expect(details).toMatchObject({ title: "Indexed 401 files, then page 403 broke", question: "질문" });
		expect(details.action).toBeUndefined();
	});

	it("accepts anything that can be thrown", () => {
		for (const thrown of [undefined, null, 7, "text", {}, new Error("")]) {
			expect(describeFailure(thrown, undefined).title.length).toBeGreaterThan(0);
		}
	});

	it("keeps the API key out of every field", () => {
		const details = describeFailure(new Error(`Bad request with api_key=${KEY}`), undefined);
		expect(JSON.stringify(details)).not.toContain(KEY);
		expect(JSON.stringify(details)).toContain("REDACTED");
	});
});

type Renderer = (message: unknown, options: unknown, theme: unknown) => Component | undefined;

const theme = {
	fg: (_t: string, text: string) => text,
	bg: (_t: string, text: string) => text,
	bold: (t: string) => t,
};

function renderers() {
	const map = new Map<string, Renderer>();
	registerNotices({
		on: () => undefined,
		registerMessageRenderer: (type: string, renderer: Renderer) => map.set(type, renderer),
		registerEntryRenderer: (type: string, renderer: Renderer) => map.set(type, renderer),
	} as unknown as ExtensionAPI);
	return (type: string, message: object, expanded = false, width = 60, raw = false): string[] => {
		const component = map.get(type)?.(
			{ customType: type, ...message },
			{ expanded, outputPad: 1, keyText: () => "ctrl+o", keyHint: () => "" },
			theme,
		);
		return (component?.render(width) ?? []).map((row) => (raw ? row : stripTerminalSequences(row)));
	};
}

const details: NoticeDetails = {
	title: "Title",
	reason: "이유입니다",
	action: "/login",
	raw: "raw-payload line\nsecond-raw",
	question: "임대차 계약의 해지 통보 기간은?",
};

describe("registerNotices", () => {
	it("shows the raw text only when expanded", () => {
		const draw = renderers();
		const collapsed = draw(ERROR_TYPE, { content: "x", details }).join("\n");
		expect(collapsed).not.toContain("raw-payload");
		expect(collapsed).toContain("ctrl+o");
		expect(collapsed).toContain("/login");
		const expanded = draw(ERROR_TYPE, { content: "x", details }, true).join("\n");
		expect(expanded).toContain("raw-payload line");
		expect(expanded).toContain("second-raw");
	});

	it("draws the undelivered question once, above the failure", () => {
		const rows = renderers()(ERROR_TYPE, { content: "x", details });
		const questions = rows.flatMap((row, index) => (row.includes("임대차") ? [index] : []));
		expect(questions).toHaveLength(1);
		expect(rows[questions[0] as number]).toContain("❯");
		expect(rows.findIndex((row) => row.includes("✗"))).toBeGreaterThan(questions[0] as number);
	});

	it("renders messages saved without details from their text, redacted", () => {
		const draw = renderers();
		const old = [{ type: "text", text: `${decision("missing-credential").message} api_key=${KEY}` }];
		const collapsed = draw(ERROR_TYPE, { content: old }).join("\n");
		expect(collapsed).toContain("✗");
		expect(collapsed).toContain("/login");
		expect(draw(ERROR_TYPE, { content: old }, true).join("\n")).not.toContain(KEY);
		expect(draw(ERROR_TYPE, { content: "plain", details: { title: 3 } }).join("\n")).toContain("plain");
	});

	it("lets no control sequence or bidi control from the text through", () => {
		const draw = renderers();
		const text = "be\u202efore \x1b[2J\x9b2J\x1b]52;c;AAAA\x07after\r\nnext\u200b row";
		for (const [type, message] of [
			[UPDATE_TYPE, { content: text }],
			[RERANK_FAILED_TYPE, { content: text }],
			[ERROR_TYPE, { content: "x", details: { title: text, reason: text, action: text, raw: text } }],
		] as const) {
			const shown = draw(type, message, true, 110, true).join("\n");
			expect(shown).toContain("after");
			expect(shown).not.toMatch(/[\u202e\u200b\r\x1b\x07\x80-\x9f]|AAAA/u);
		}
	});

	it("draws updates, rerank failures and interruptions within the width", () => {
		const draw = renderers();
		const text = "긴 안내 문장 ".repeat(20);
		for (const width of [30, 60, 110]) {
			for (const [type, message] of [
				[UPDATE_TYPE, { content: [{ type: "text", text: `${text} 9.9.9` }] }],
				[RERANK_FAILED_TYPE, { content: text }],
				[ERROR_TYPE, { content: "x", details: { ...details, reason: text, raw: text } }],
				[INTERRUPTED_ENTRY, { data: { question: text } }],
			] as const) {
				const rows = draw(type, message, true, width);
				expect(rows.length).toBeGreaterThan(0);
				for (const row of rows) expect(visibleWidth(row)).toBeLessThanOrEqual(width);
			}
		}
		expect(draw(UPDATE_TYPE, { content: "9.9.9" }).join("\n")).toContain("9.9.9");
	});

	it("draws the question of an interrupted search once, or only the mark", () => {
		const draw = renderers();
		const withQuestion = draw(INTERRUPTED_ENTRY, { data: { question: "질문 하나" } });
		expect(withQuestion.filter((row) => row.includes("질문 하나"))).toHaveLength(1);
		expect(withQuestion.filter((row) => row.includes("⎿"))).toHaveLength(1);
		for (const data of [undefined, {}, { question: 4 }]) {
			const rows = draw(INTERRUPTED_ENTRY, { data });
			expect(rows).toHaveLength(1);
			expect(rows[0]).toContain("⎿");
		}
	});
});
