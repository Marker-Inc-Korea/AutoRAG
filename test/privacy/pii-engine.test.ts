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
	krDriverLicenseValid,
	krFrnValidate,
	krRrnValidate,
	luhnValid,
	type PiiRecognizer,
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
