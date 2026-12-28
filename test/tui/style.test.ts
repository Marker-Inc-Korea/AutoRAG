import { visibleWidth } from "@earendil-works/pi-tui";
import { describe, expect, it } from "vitest";
import {
	clip,
	FRAME_MAX_WIDTH,
	formatDuration,
	frame,
	joinDot,
	neutralise,
	oneLine,
	type Paint,
	pad,
	SPINNER,
	spinnerFrame,
	spread,
	wrap,
} from "../../src/tui/style.ts";

const paint = {
	fg: (_token: string, text: string) => `\u001b[36m${text}\u001b[39m`,
	bg: (_token: string, text: string) => text,
	bold: (text: string) => text,
} as Paint;

const samples = [
	"plain english text",
	"임대차 계약의 해지 통보 기간",
	"mixed 한글 and english 123",
	"\u001b[31m빨간 red text\u001b[39m",
	"",
];

describe("terminal style", () => {
	it.each([1, 7, 24, 60])("fits every text to exactly %i columns", (width) => {
		for (const sample of samples) expect(visibleWidth(pad(sample, width))).toBe(width);
	});

	it.each([24, 60, 110])("draws frame rows of equal width at %i columns", (width) => {
		const rows = frame({ title: samples[1] ?? "", body: samples, width, paint, hint: samples[2] });
		expect(new Set(rows.map((row) => visibleWidth(row)))).toEqual(new Set([Math.min(width, FRAME_MAX_WIDTH)]));
		expect(rows).toHaveLength(samples.length + 4);
	});

	it.each([0, 1, 10, 23])("stays inside a terminal of %i columns", (width) => {
		for (const row of frame({ title: "title 제목", body: samples, width, paint, hint: "hint" }))
			expect(visibleWidth(row)).toBeLessThanOrEqual(width);
	});

	it("never spreads past the width and drops the right part first", () => {
		for (const width of [4, 12, 20, 60])
			expect(visibleWidth(spread("왼쪽 left", "오른쪽 right", width))).toBeLessThanOrEqual(width);
		expect(visibleWidth(spread("left", "right", 40))).toBe(40);
		expect(spread("left", "right", 10)).toBe("left");
	});

	it("cycles the spinner", () => {
		expect(SPINNER.map((_frame, index) => spinnerFrame(index * 80))).toEqual([...SPINNER]);
		expect(spinnerFrame(SPINNER.length * 80)).toBe(SPINNER[0]);
	});

	it("flattens control characters, clips, wraps and joins", () => {
		expect(oneLine(" a\n\tb\u0007c ")).toBe("a b c");
		expect(visibleWidth(clip("한글한글한글", 5))).toBeLessThanOrEqual(5);
		for (const row of wrap("계약서 내용을 확인하는 중", 9)) expect(visibleWidth(row)).toBeLessThanOrEqual(9);
		const plain = { ...paint, fg: (_token: string, text: string) => text } as Paint;
		expect(joinDot(["a", "", "b"], plain)).toBe("a · b");
	});

	it("removes bidi controls and stray zero-width characters", () => {
		const hidden = "\u061c\u200b\u200c\u200d\u200e\u200f\u202a\u202e\u2060\u2066\u2069\ufeff\u{e0041}";
		expect(neutralise(`a${hidden}b\n계${hidden}약`)).toBe("ab\n계약");
		expect(oneLine(`invoice\u202efdp.exe`)).toBe("invoicefdp.exe");
	});

	it("keeps Korean, joined emoji and scripts that need a joiner", () => {
		for (const text of [
			"한글 계약".normalize("NFD"),
			"👨‍👩‍👧‍👦 👩🏽‍💻 ❤️‍🔥 🏳️‍🌈 1️⃣",
			"\u{1f3f4}\u{e0067}\u{e0062}\u{e0065}\u{e006e}\u{e0067}\u{e007f}",
			"می‌خواهم",
			"क्‍ष",
		])
			expect(neutralise(text)).toBe(text);
	});

	it("formats durations", () => {
		expect([-5, 9_999, 60_000, 125_000].map(formatDuration)).toEqual(["0s", "9s", "1m 0s", "2m 5s"]);
	});
});
