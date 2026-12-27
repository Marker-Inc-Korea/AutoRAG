import { describe, expect, it } from "vitest";
import { redactJson, redactJsonAsync, redactText } from "../../src/relay/pii-redactor.ts";
import { luhnValid } from "../../src/relay/pii-rules.ts";

describe("pii redactor", () => {
	it("redacts Korean identifiers", () => {
		const input =
			"주민번호 900101-1234567, 외국인등록번호 900101-5234561, 전화 010-1234-5678 / 02-123-4567, 사업자 220-81-62517, 운전면허번호 11-22-123456-78, 여권번호 M123A4567, 서울특별시 강남구 테헤란로 123 5층";
		const { text, counts } = redactText(input, { languages: ["ko"] });
		expect(text).toBe(
			"주민번호 [KR_RRN], 외국인등록번호 [KR_FRN], 전화 [KR_PHONE] / [KR_PHONE], 사업자 [KR_BRN], 운전면허번호 [KR_DRIVER_LICENSE], 여권번호 [KR_PASSPORT], [KR_ADDRESS]",
		);
		expect(counts).toMatchObject({
			KR_RRN: 1,
			KR_FRN: 1,
			KR_PHONE: 2,
			KR_BRN: 1,
			KR_DRIVER_LICENSE: 1,
			KR_PASSPORT: 1,
			KR_ADDRESS: 1,
		});
		expect(redactText("가짜 사업자 123-45-67890", { languages: ["ko"] }).text).toBe("가짜 사업자 123-45-67890");
		expect(redactText("경기도 성남시 분당구 정자동 12-3번지").text).toBe("[KR_ADDRESS]");
	});

	it("redacts English identifiers", () => {
		const { text } = redactText(
			"SSN 123-45-6789, call (415) 555-2671 or +44 20 7946 0958, at 221 Baker Street, Apt 4.",
			{
				languages: ["en"],
			},
		);
		expect(text).toBe("SSN [US_SSN], call [PHONE] or [PHONE], at [ADDRESS].");
	});

	it("redacts Japanese identifiers", () => {
		const { text, counts } = redactText(
			"電話 090-1234-5678 / 03-1234-5678、〒150-0002、マイナンバー: 1234 5678 9012",
			{
				languages: ["ja"],
			},
		);
		expect(text).toBe("電話 [JP_PHONE] / [JP_PHONE]、[JP_POSTAL]、マイナンバー: [JP_MYNUMBER]");
		expect(counts.JP_PHONE).toBe(2);
		expect(redactText("order 1234 5678 9012", { languages: ["ja"] }).text).toBe("order 1234 5678 9012");
	});

	it("redacts Chinese identifiers", () => {
		const { text } = redactText("身份证 11010519491231002X，手机 138-1234-5678 / +86 13912345678", {
			languages: ["zh"],
		});
		expect(text).toBe("身份证 [CN_ID]，手机 [CN_PHONE] / [CN_PHONE]");
	});

	it("applies universal rules and Luhn-validates cards", () => {
		expect(luhnValid("4111 1111 1111 1111")).toBe(true);
		expect(luhnValid("4111 1111 1111 1112")).toBe(false);
		const { text } = redactText(
			"mail a.b@example.co.kr card 4111-1111-1111-1111 other 4111-1111-1111-1112 ip 192.168.0.12",
			{
				languages: ["en"],
			},
		);
		expect(text).toBe("mail [EMAIL] card [CARD] other 4111-1111-1111-1112 ip [IP_ADDR]");
		expect(redactText("mc 5500-0000-0000-0004 amex 3782 822463 10005 kr 9410-1234-5678-9010").text).toBe(
			"mc [CARD] amex [CARD] kr [CARD]",
		);
		const discordPath =
			"/Users/jeffrey/.autorag/attachments/discord/nomadamas/Discord Desktop Guild 1512354544628011068/뉴진스";
		expect(redactText(discordPath).text).toBe(discordPath);
		expect(redactText("mtime 1795440641320").text).toBe("mtime 1795440641320");
	});

	it("redacts API keys, bearer tokens, IBANs and bank account hints", () => {
		const input = [
			"key sk-abcdefghijklmnop1234",
			"ghp_abcdefghijklmnopqrstuvwxyz0123456789",
			"AKIAABCDEFGHIJKLMNOP",
			"dz_live_abcdef1234567890",
			"Authorization: Bearer abc.def-123_456",
			"IBAN GB82 WEST 1234 5698 7654 32",
			"계좌번호: 110-123-456789",
		].join("\n");
		const { text, counts } = redactText(input);
		expect(text).toBe(
			[
				"key [SECRET]",
				"[SECRET]",
				"[SECRET]",
				"[SECRET]",
				"Authorization: [SECRET]",
				"IBAN [BANK_ACCOUNT]",
				"[BANK_ACCOUNT]",
			].join("\n"),
		);
		expect(counts.SECRET).toBe(5);
	});

	it("only applies the rules of the selected languages", () => {
		expect(redactText("010-1234-5678", { languages: ["en"] }).text).not.toContain("[KR_PHONE]");
		expect(redactText("a@b.com", { languages: ["ja"] }).text).toBe("[EMAIL]");
	});

	it("preserves non-PII content and reports zero counts", () => {
		const input = "회의는 3시에 시작합니다. Revenue grew 23% in 2024 (see page 12-14).";
		const result = redactText(input);
		expect(result.text).toBe(input);
		expect(result.totalRedacted).toBe(0);
		expect(result.counts).toEqual({});
	});

	it("redacts nested JSON strings including MCP results, keeping structure and keys", () => {
		const response = {
			jsonrpc: "2.0",
			id: 7,
			result: {
				isError: false,
				content: [{ type: "text", text: "Contact kim@corp.kr or 010-9999-8888" }],
				structuredContent: {
					hits: [{ source: "/docs/a.md", score: 0.5, note: null, tags: ["900101-1234567", "ok"] }],
				},
			},
		};
		const { value, totalRedacted, counts } = redactJson(response);
		expect(value.result.content[0]?.text).toBe("Contact [EMAIL] or [KR_PHONE]");
		expect(value.result.structuredContent.hits[0]).toEqual({
			source: "/docs/a.md",
			score: 0.5,
			note: null,
			tags: ["[KR_RRN]", "ok"],
		});
		expect(value.id).toBe(7);
		expect(totalRedacted).toBe(3);
		expect(counts).toEqual({ EMAIL: 1, KR_PHONE: 1, KR_RRN: 1 });
		expect(response.result.content[0]?.text).toContain("kim@corp.kr");
	});

	it("runs the optional custom redactor after the rules", async () => {
		const { value, totalRedacted } = await redactJsonAsync(
			{ a: "Name: Hong Gildong, mail x@y.io" },
			{ customRedactor: async (text) => text.replace("Hong Gildong", "[PERSON]") },
		);
		expect(value.a).toBe("Name: [PERSON], mail [EMAIL]");
		expect(totalRedacted).toBe(2);
	});
});
