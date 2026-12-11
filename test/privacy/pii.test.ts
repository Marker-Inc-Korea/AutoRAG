import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { type PiiRuleId, redactPiiWithReport, redactSecrets } from "../../src/privacy/redact.ts";

interface PiiCase {
	readonly id: string;
	readonly rule: PiiRuleId;
	readonly input: string;
	readonly expected: string;
}

const cases = JSON.parse(
	readFileSync(new URL("../fixtures/privacy/pii-cases.json", import.meta.url), "utf-8"),
) as PiiCase[];

describe("PII rules: fixture cases", () => {
	it.each(cases)("$id", ({ rule, input, expected }) => {
		expect(redactPiiWithReport(input, [rule]).text).toBe(expected);
	});

	it.each(cases)("$id is stable under every rule and a second pass", ({ input, expected }) => {
		const once = redactPiiWithReport(input).text;
		expect(once).toBe(expected);
		expect(redactPiiWithReport(once).text).toBe(once);
	});
});

describe("PII rules: report and isolation", () => {
	it("counts findings by rule id", () => {
		const { findings } = redactPiiWithReport("850314-1036308, 791102-2983769, 010-2246-6025, a@b.kr");
		expect(findings).toEqual({ "kr-rrn": 2, "kr-phone": 1, email: 1 });
	});

	it("returns the same string instance when nothing matches", () => {
		const input = "Order 20261204-0042 shipped on 2026-12-04 for 1,234,567 KRW. ".repeat(50);
		expect(redactPiiWithReport(input).text).toBe(input);
	});

	it("validates a foreigner registration number with the shifted check digit", () => {
		expect(redactPiiWithReport("921130-5250114").findings).toEqual({});
		expect(redactPiiWithReport("921130-5250116").findings).toEqual({ "kr-rrn": 1 });
	});

	it.each([
		"기간 1998-2005, 1588-1603년, 1800-1900",
		"2026-12-04 02-12 회의, 제02-345호",
		"좌표 +82.5 / 032-1-2345 / 070-12-3456",
	])("leaves %j unchanged", (text) => {
		expect(redactPiiWithReport(text).text).toBe(text);
	});

	it.each([
		"/Users/alice/Documents/screenshot@2x.png",
		"See assets/icon@3x.webp for details",
		"sprites/logo@1.5x.PNG, hero@2x.jpeg",
	])("leaves the density-suffixed asset name in %j unchanged", (text) => {
		expect(redactPiiWithReport(text).text).toBe(text);
	});

	it("still masks an address whose domain only looks like a density suffix", () => {
		expect(redactPiiWithReport("photo@1x.com, a@2x.png.kr").findings).toEqual({ email: 2 });
	});

	it.each(["+82-010-2246-6025", "+82 010 2246 6025", "+8201022466025", "+82-10-2246-6025"])(
		"masks the +82 mobile number %j as one finding",
		(text) => {
			expect(redactPiiWithReport(text)).toEqual({ text: "[REDACTED:kr-phone]", findings: { "kr-phone": 1 } });
		},
	);

	it("is not part of secret redaction", () => {
		const input = "850314-1036308 010-2246-6025 kim.minsu@example.com";
		expect(redactSecrets(input)).toBe(input);
	});
});

describe("PII rules: latency", () => {
	it("scans a 1 MB document in well under 50 ms (median)", () => {
		const doc =
			"The quick brown fox jumps over the lazy dog. 한국어 문장입니다. 2026-12-04 주문 1234567 금액 1,234,567원 v2.17.2\n".repeat(
				10_000,
			);
		redactPiiWithReport(doc);
		const runs: number[] = [];
		for (let i = 0; i < 5; i++) {
			const t = performance.now();
			redactPiiWithReport(doc);
			runs.push(performance.now() - t);
		}
		runs.sort((a, b) => a - b);
		expect(runs[2]).toBeLessThan(50);
	});

	it("does not blow up on adversarial repetition", () => {
		const t = performance.now();
		redactPiiWithReport("1".repeat(200_000));
		redactPiiWithReport("010-".repeat(50_000));
		redactPiiWithReport(`${"a".repeat(200_000)}@`);
		redactPiiWithReport(`a@${"b.".repeat(100_000)}`);
		expect(performance.now() - t).toBeLessThan(500);
	});
});
