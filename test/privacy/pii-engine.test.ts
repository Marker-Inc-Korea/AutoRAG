import { randomBytes } from "node:crypto";
import { describe, expect, it } from "vitest";
import {
	analyzePii,
	anonymizePii,
	btcAddressValid,
	cnIdValid,
	createPiiVault,
	deanonymizePii,
	ibanValid,
	isPaymentCardNumber,
	jpMyNumberValidate,
	krBrnValid,
	krCrnValid,
	krDriverLicenseValid,
	krFrnValidate,
	krRrnValidate,
	krVehicleValid,
	luhnValid,
	type PiiRecognizer,
	ukNinoValid,
	usBankRoutingValid,
	usSsnValid,
} from "../../src/privacy/pii/index.ts";

describe("Presidio-ported PII validators", () => {
	it("validates Korean Business Registration Numbers with weighted checksum", () => {
		expect(krBrnValid("220-81-62517")).toBe(true);
		expect(krBrnValid("123-45-67891")).toBe(true);
		expect(krBrnValid("2208162517")).toBe(true);
		expect(krBrnValid("123-45-67890")).toBe(false);
		expect(krBrnValid("123-45-6789")).toBe(false);
		expect(krBrnValid("abc-de-fghij")).toBe(false);
	});

	it("validates Korean RRN with 3-state pre/post-2020 semantics", () => {
		expect(krRrnValidate("900101-1234568")).toBe(true);
		expect(krRrnValidate("900101-1234567")).toBe(null);
		expect(krRrnValidate("050228-3123456")).toBe(null);
		expect(krRrnValidate("901301-1234568")).toBe(false);
		expect(krRrnValidate("900230-1234568")).toBe(false);
		expect(krRrnValidate("900101-5234568")).toBe(false);
		expect(krRrnValidate("900101-12345")).toBe(false);
	});

	it("validates Korean FRN with 3-state pre/post-2020 semantics", () => {
		expect(krFrnValidate("900101-5234561")).toBe(true);
		expect(krFrnValidate("900101-5234567")).toBe(null);
		expect(krFrnValidate("900101-1234568")).toBe(false);
		expect(krFrnValidate("901332-5234561")).toBe(false);
	});

	it("validates Korean Driver License regional codes", () => {
		expect(krDriverLicenseValid("11-22-123456-78")).toBe(true);
		expect(krDriverLicenseValid("28-19-654321-00")).toBe(true);
		expect(krDriverLicenseValid("99-22-123456-78")).toBe(false);
		expect(krDriverLicenseValid("27-22-123456-78")).toBe(false);
		expect(krDriverLicenseValid("11-22-12345-78")).toBe(false);
	});

	it("validates Chinese 18-digit ID via ISO 7064 Mod 11-2", () => {
		expect(cnIdValid("11010519491231002X")).toBe(true);
		expect(cnIdValid("11010519491231002x")).toBe(true);
		expect(cnIdValid("110105194912310020")).toBe(false);
		expect(cnIdValid("11010519491331002X")).toBe(false);
	});

	it("validates IBAN country-specific lengths and mod-97 checksum", () => {
		expect(ibanValid("GB82 WEST 1234 5698 7654 32")).toBe(true);
		expect(ibanValid("DE89 3704 0044 0532 0130 00")).toBe(true);
		expect(ibanValid("GB82 WEST 1234 5698 7654 33")).toBe(false);
		expect(ibanValid("ZZ82 WEST 1234 5698 7654 32")).toBe(false);
		expect(ibanValid("DE89 3704 0044 0532 0130")).toBe(false);
	});

	it("validates Bitcoin Base58Check, Bech32, and Bech32m addresses", () => {
		expect(btcAddressValid("1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa")).toBe(true);
		expect(btcAddressValid("3J98t1WpEZ73CNmQviecrnyiWrnqRhWNLy")).toBe(true);
		expect(btcAddressValid("bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4")).toBe(true);
		expect(btcAddressValid("bc1p5cyxnuxmeuwuvkwfem96lqzszd02n6xdcjrs20cac6yqjjwudpxqkedrcr")).toBe(true);
		expect(btcAddressValid("1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNb")).toBe(false);
		expect(btcAddressValid("bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t5")).toBe(false);
	});

	it("validates Japanese MyNumber with 3-state checksum and US SSN rules", () => {
		expect(jpMyNumberValidate("1234 5678 9018")).toBe(true);
		expect(jpMyNumberValidate("1234 5678 9012")).toBe(null);
		expect(jpMyNumberValidate("1234 5678 90")).toBe(false);
		expect(usSsnValid("123-45-6789")).toBe(true);
		expect(usSsnValid("000-45-6789")).toBe(false);
		expect(usSsnValid("666-45-6789")).toBe(false);
		expect(usSsnValid("900-45-6789")).toBe(false);
		expect(usSsnValid("111-11-1111")).toBe(false);
		expect(luhnValid("4111 1111 1111 1111")).toBe(true);
		expect(isPaymentCardNumber("4111-1111-1111-1111")).toBe(true);
		expect(isPaymentCardNumber("1512354544628011068")).toBe(false);
	});
});

describe("Presidio-ported context-aware analyzer and conflict resolver", () => {
	it("requires context words for weak patterns like driver license, passport, MAC, ETH, and JP MyNumber", () => {
		expect(analyzePii("코드 11-22-123456-78 확인", { languages: ["ko"] })).toEqual([]);
		const dl = analyzePii("운전면허번호: 11-22-123456-78 확인", { languages: ["ko"] });
		expect(dl).toHaveLength(1);
		expect(dl[0]).toMatchObject({ entityType: "KR_DRIVER_LICENSE", contextBoosted: true });
		expect(dl[0]!.score).toBeGreaterThanOrEqual(0.4);

		expect(analyzePii("운전면허번호: 99-22-123456-78", { languages: ["ko"] })).toEqual([]);

		expect(analyzePii("model M123A4567 and M12345678", { languages: ["ko"] })).toEqual([]);
		const passport = analyzePii("여권번호 M123A4567 발급", { languages: ["ko"] });
		expect(passport).toHaveLength(1);
		expect(passport[0]).toMatchObject({ entityType: "KR_PASSPORT", contextBoosted: true });

		expect(analyzePii("order 1234 5678 9012", { languages: ["ja"] })).toEqual([]);
		const myNum = analyzePii("マイナンバー: 1234 5678 9012", { languages: ["ja"] });
		expect(myNum).toHaveLength(1);
		expect(myNum[0]).toMatchObject({ entityType: "JP_MYNUMBER", contextBoosted: true });

		expect(analyzePii("hash 0x71C7656EC7ab88b098defB751B7401B5f6d8976F")).toEqual([]);
		const eth = analyzePii("ETH wallet 0x71C7656EC7ab88b098defB751B7401B5f6d8976F");
		expect(eth).toHaveLength(1);
		expect(eth[0]).toMatchObject({ entityType: "CRYPTO", contextBoosted: true });

		expect(analyzePii("hex aa:bb:cc:dd:ee:ff")).toEqual([]);
		const mac = analyzePii("MAC address aa:bb:cc:dd:ee:ff");
		expect(mac).toHaveLength(1);
		expect(mac[0]).toMatchObject({ entityType: "MAC_ADDRESS", contextBoosted: true });
	});

	it("boosts Korean RRN and FRN scores with Korean context words and checksums", () => {
		const rrnChecksum = analyzePii("900101-1234568", { languages: ["ko"] });
		expect(rrnChecksum).toHaveLength(1);
		expect(rrnChecksum[0]!.score).toBe(1);

		const rrnBare = analyzePii("900101-1234567", { languages: ["ko"] });
		const rrnCtx = analyzePii("주민등록번호 900101-1234567", { languages: ["ko"] });
		expect(rrnBare).toHaveLength(1);
		expect(rrnCtx).toHaveLength(1);
		expect(rrnCtx[0]!.score).toBeGreaterThan(rrnBare[0]!.score);
		expect(rrnCtx[0]!.contextBoosted).toBe(true);

		const frn = analyzePii("외국인등록번호 900101-5234561", { languages: ["ko"] });
		expect(frn).toHaveLength(1);
		expect(frn[0]).toMatchObject({ entityType: "KR_FRN", score: 1 });
	});

	it("detects valid Korean BRN and rejects invalid BRN checksums", () => {
		const valid = analyzePii("사업자등록번호 220-81-62517", { languages: ["ko"] });
		expect(valid).toHaveLength(1);
		expect(valid[0]).toMatchObject({ entityType: "KR_BRN", score: 1 });

		expect(analyzePii("사업자등록번호 123-45-67890", { languages: ["ko"] })).toEqual([]);
	});

	it("resolves overlapping spans deterministically by score then length", () => {
		const shortWeak: PiiRecognizer = {
			name: "short-weak",
			entityType: "CUSTOM_SHORT",
			scope: "universal",
			patterns: [{ name: "short", regex: /EMP-\d{4}/g, score: 0.6 }],
		};
		const longStrong: PiiRecognizer = {
			name: "long-strong",
			entityType: "CUSTOM_LONG",
			scope: "universal",
			patterns: [{ name: "long", regex: /EMP-\d{4}-SECRET/g, score: 0.9 }],
		};
		const spans = analyzePii("id EMP-1234-SECRET end", {
			customRecognizers: [shortWeak, longStrong],
			entities: ["CUSTOM_SHORT", "CUSTOM_LONG"],
		});
		expect(spans).toHaveLength(1);
		expect(spans[0]).toMatchObject({ entityType: "CUSTOM_LONG", start: 3, end: 18, score: 0.9 });
	});

	it("supports entity allowlist, denylist, and score threshold filters", () => {
		const text = "kim@corp.kr and 192.168.0.1";
		expect(analyzePii(text, { entities: ["EMAIL"] }).map((s) => s.entityType)).toEqual(["EMAIL"]);
		expect(analyzePii(text, { excludeEntities: ["IP_ADDR"] }).map((s) => s.entityType)).toEqual(["EMAIL"]);
		expect(analyzePii(text, { scoreThreshold: 0.8 }).map((s) => s.entityType)).toEqual(["EMAIL"]);
	});

	it("classifies Korean 010 numbers as KR_PHONE even when English phone context boosts both scores to 1.0", () => {
		const spans = analyzePii("Phone: 010-1234-5678 and JP phone: 090-1234-5678");
		expect(spans.map((s) => s.entityType)).toEqual(["KR_PHONE", "JP_PHONE"]);
	});
});

describe("Presidio-ported anonymizer operators, encryption, and reversible vault", () => {
	it("supports replace, redact, mask, hash, keep, and custom operators", () => {
		const input = "Call 010-1234-5678 or mail kim@corp.kr";

		const masked = anonymizePii(input, {
			operators: {
				KR_PHONE: { type: "mask", maskingChar: "*", keepSuffix: 4 },
				EMAIL: { type: "redact" },
			},
		});
		expect(masked.text).toBe("Call *********5678 or mail ");
		expect(masked.totalRedacted).toBe(2);

		const hashed1 = anonymizePii(input, {
			entities: ["EMAIL"],
			operator: { type: "hash", algorithm: "sha256", salt: "s1" },
		});
		const hashed2 = anonymizePii(input, {
			entities: ["EMAIL"],
			operator: { type: "hash", algorithm: "sha256", salt: "s1" },
		});
		expect(hashed1.text).toBe(hashed2.text);
		expect(hashed1.text).not.toContain("kim@corp.kr");

		const kept = anonymizePii(input, { operator: { type: "keep" } });
		expect(kept.text).toBe(input);
		expect(kept.totalRedacted).toBe(2);

		const custom = anonymizePii("mail a@b.co", {
			operator: { type: "custom", fn: (span, original) => `<${span.entityType}:${original.length}>` },
		});
		expect(custom.text).toBe("mail <EMAIL:6>");
	});

	it("does not re-scan replacement text in single-pass reverse replacement", () => {
		const result = anonymizePii("mail alice@example.com", {
			operator: { type: "replace", newValue: "redacted@safe.invalid" },
		});
		expect(result.text).toBe("mail redacted@safe.invalid");
		expect(result.totalRedacted).toBe(1);
	});

	it("round-trips AES-256-GCM encrypt and deanonymizePii and rejects tampered ciphertext", () => {
		const key = randomBytes(32);
		const original = "연락처: kim@corp.kr / 010-9876-5432 / BTC 1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa";
		const encrypted = anonymizePii(original, { operator: { type: "encrypt", key } });
		expect(encrypted.text).not.toContain("kim@corp.kr");
		expect(encrypted.text).not.toContain("010-9876-5432");
		expect(encrypted.text).not.toContain("1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa");
		expect(encrypted.totalRedacted).toBe(3);

		expect(deanonymizePii(encrypted.text, key)).toBe(original);
		expect(() => deanonymizePii(encrypted.text, randomBytes(32))).toThrow();
	});

	it("maintains consistent indexed tokens and losslessly restores text and JSON via PiiVault", () => {
		const vault = createPiiVault();
		const first = vault.anonymize("보낸이 kim@corp.kr, 받는이 lee@corp.kr, 참조 kim@corp.kr");
		expect(first.text).toBe("보낸이 [EMAIL_1], 받는이 [EMAIL_2], 참조 [EMAIL_1]");
		expect(first.totalRedacted).toBe(3);
		expect(vault.size).toBe(2);

		const second = vault.anonymizeJson({
			summary: "kim@corp.kr 에게 010-1111-2222 로 연락하세요",
			meta: { count: 2, ok: true },
		});
		expect(second.value.summary).toBe("[EMAIL_1] 에게 [KR_PHONE_1] 로 연락하세요");
		expect(second.value.meta).toEqual({ count: 2, ok: true });

		const llmReply = "[EMAIL_1] 과 [EMAIL_2] 에게 [KR_PHONE_1] 안내 완료했습니다.";
		expect(vault.deanonymize(llmReply)).toBe("kim@corp.kr 과 lee@corp.kr 에게 010-1111-2222 안내 완료했습니다.");
		expect(vault.deanonymizeJson({ reply: llmReply, n: 1 })).toEqual({
			reply: "kim@corp.kr 과 lee@corp.kr 에게 010-1111-2222 안내 완료했습니다.",
			n: 1,
		});
	});
});

describe("ko-pii ported Korean and English upgrades", () => {
	it("validates Korean CRN, Korean vehicle plates, US ABA routing, and UK NINO", () => {
		expect(krCrnValid("130111-0006246")).toBe(true);
		expect(krCrnValid("130111-0006240")).toBe(false);
		expect(krVehicleValid("123허4567")).toBe(true);
		expect(krVehicleValid("45가6789")).toBe(true);
		expect(krVehicleValid("45가0000")).toBe(false);
		expect(krVehicleValid("45힣6789")).toBe(false);
		expect(usBankRoutingValid("021000021")).toBe(true);
		expect(usBankRoutingValid("021000022")).toBe(false);
		expect(ukNinoValid("QQ 12 34 56 C")).toBe(true);
		expect(ukNinoValid("BG 12 34 56 C")).toBe(false);
	});

	it("detects Korean bank accounts with bank-name anchors, parenthesized/070 phones, non-hyphen RRNs, CRN, vehicle, medical, court case, and abbreviated addresses", () => {
		const accountResult = anonymizePii(
			"우리은행 1002-123-456789 / 카카오뱅크 3333-01-1234567 / 신한 110-222-333444으로 입금 / 3333-05-9876543 카카오뱅크",
			{ languages: ["ko"] },
		);
		expect(accountResult.counts.BANK_ACCOUNT).toBe(4);
		expect(accountResult.text).not.toContain("1002-123-456789");
		expect(accountResult.text).not.toContain("3333-01-1234567");
		expect(accountResult.text).not.toContain("110-222-333444");
		expect(accountResult.text).not.toContain("3333-05-9876543");

		expect(anonymizePii("회사 (02) 555-1234 / (031) 789-4561 / 070-4321-8765").text).toBe(
			"회사 [KR_PHONE] / [KR_PHONE] / [KR_PHONE]",
		);
		expect(anonymizePii("주민번호 9001011234568 / 외국인등록번호 9001015234561", { languages: ["ko"] }).text).toBe(
			"주민번호 [KR_RRN] / 외국인등록번호 [KR_FRN]",
		);
		expect(anonymizePii("법인등록번호 130111-0006246 / 가짜 130111-0006240", { languages: ["ko"] }).text).toBe(
			"법인등록번호 [KR_CRN] / 가짜 130111-0006240",
		);
		expect(anonymizePii("차량 123허4567 / 매출 12가3456원 / 재고 123가4567건", { languages: ["ko"] }).text).toBe(
			"차량 [KR_VEHICLE] / 매출 12가3456원 / 재고 123가4567건",
		);
		expect(anonymizePii("건강보험증번호 1-2345678901, 사건번호 2024가합12345", { languages: ["ko"] }).text).toBe(
			"건강보험증번호 [KR_MEDICAL_INSURANCE], 사건번호 [KR_COURT_CASE]",
		);
		expect(anonymizePii("주소: 서울 강남구 역삼동 123-45", { languages: ["ko"] }).text).toBe("주소: [KR_ADDRESS]");
		expect(anonymizePii("경기 성남시 분당구 판교역로 235 에이치스퀘어 7층", { languages: ["ko"] }).text).toBe(
			"[KR_ADDRESS]",
		);
	});

	it("detects Korean person names via fields, honorifics, titles, and self-intros without flagging role nouns", () => {
		const text =
			"성명: 홍길동, 계약자: 이철수, 김다은님 확인 바랍니다. 박서준 과장과 김지훈 변호사, 저는 정수진입니다.";
		const res = anonymizePii(text, { languages: ["ko"] });
		expect(res.counts.KR_PERSON).toBe(6);
		expect(res.text).toBe(
			"성명: [KR_PERSON], 계약자: [KR_PERSON], [KR_PERSON]님 확인 바랍니다. [KR_PERSON] 과장과 [KR_PERSON] 변호사, 저는 [KR_PERSON]입니다.",
		);
		expect(analyzePii("관계자님 담당자님 관리자님 팀장님 고객님", { languages: ["ko"] })).toEqual([]);
		expect(analyzePii("보호자 연락처 담당자 이메일 신청인 주소 계약자 서명", { languages: ["ko"] })).toEqual([]);
	});

	it("normalizes fullwidth, zero-width, and combining-mark obfuscated PII and remaps original offsets", () => {
		const text =
			"전각 ０１０－１２３４－５６７８, 제로폭 9001\u200b01-1234568, 결합 9001\u030101-5234561, 영문 １２３－４５－６７８９, alice\u200b@example.com";
		const res = anonymizePii(text);
		expect(res.text).toBe("전각 [KR_PHONE], 제로폭 [KR_RRN], 결합 [KR_FRN], 영문 [US_SSN], [EMAIL]");
	});

	it("detects IPv6, UK NINO, US ABA routing, and extended US street suffixes without KR_PHONE false positives on routing numbers", () => {
		const res = anonymizePii(
			"IPv6 2001:0db8:85a3:0000:0000:8a2e:0370:7334, UK NINO QQ 12 34 56 C, ABA routing 021000021, 742 Evergreen Terrace, Suite 12B",
		);
		expect(res.counts).toMatchObject({
			IP_ADDR: 1,
			UK_NINO: 1,
			US_BANK_ROUTING: 1,
			ADDRESS: 1,
		});
		expect(analyzePii("bad ABA 021000022 and code BG 12 34 56 C")).toEqual([]);
		expect(anonymizePii("Sent from 215.114.180.213. Version 1.2.3.4.5 unchanged.").text).toBe(
			"Sent from [IP_ADDR]. Version 1.2.3.4.5 unchanged.",
		);
	});
});
