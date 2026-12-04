import { describe, expect, it } from "vitest";
import { appleDateToEpochMs, decodeAttributedBody } from "../../../../src/datasource/skills/imessage/typedstream.ts";

/** Build an Apple NSArchiver typedstream payload matching macOS Foundation.NSArchiver output. */
function makeTypedstream(text: string, mutable = false): Buffer {
	const utf8 = Buffer.from(text, "utf8");
	let lenBuf: Buffer;
	if (utf8.length < 0x80) {
		lenBuf = Buffer.from([utf8.length]);
	} else if (utf8.length <= 0xffff) {
		lenBuf = Buffer.alloc(3);
		lenBuf[0] = 0x81;
		lenBuf.writeUInt16LE(utf8.length, 1);
	} else {
		lenBuf = Buffer.alloc(5);
		lenBuf[0] = 0x82;
		lenBuf.writeUInt32LE(utf8.length, 1);
	}
	const prefix = mutable
		? Buffer.from(
				"040b73747265616d747970656481e803840140848484194e534d757461626c6541747472696275746564537472696e67008484124e5341747472696275746564537472696e67008484084e534f626a6563740085928484840f4e534d757461626c65537472696e67018484084e53537472696e67019584012b",
				"hex",
			)
		: Buffer.from(
				"040b73747265616d747970656481e803840140848484124e5341747472696275746564537472696e67008484084e534f626a656374008592848484084e53537472696e67019484012b",
				"hex",
			);
	const suffix = Buffer.from("8684026949010e928484840c4e5344696374696f6e6172790094840169008686", "hex");
	return Buffer.concat([prefix, lenBuf, utf8, suffix]);
}

describe("iMessage typedstream attributedBody decoder", () => {
	it("decodes genuine macOS NSArchiver payloads for ASCII, Korean, and emoji", () => {
		// Captured verbatim from macOS Foundation.NSArchiver.archivedData(withRootObject: NSAttributedString(...))
		const asciiBlob = Buffer.from(
			"040b73747265616d747970656481e803840140848484124e5341747472696275746564537472696e67008484084e534f626a656374008592848484084e53537472696e67019484012b0e48656c6c6f20694d6573736167658684026949010e928484840c4e5344696374696f6e6172790094840169008686",
			"hex",
		);
		const koreanBlob = Buffer.from(
			"040b73747265616d747970656481e803840140848484124e5341747472696275746564537472696e67008484084e534f626a656374008592848484084e53537472696e67019484012b31ec9588eb8595ed9598ec84b8ec9a9420ed858cec8aa4ed8ab820eba994ec8b9ceca780ec9e85eb8b88eb8ba420f09f8e8986840269490113928484840c4e5344696374696f6e6172790094840169008686",
			"hex",
		);
		const mutableBlob = Buffer.from(
			"040b73747265616d747970656481e803840140848484194e534d757461626c6541747472696275746564537472696e67008484124e5341747472696275746564537472696e67008484084e534f626a6563740085928484840f4e534d757461626c65537472696e67018484084e53537472696e67019584012b0c4d757461626c6520746573748684026949010c928484840c4e5344696374696f6e617279009584016901928498981d5f5f6b494d4d657373616765506172744174747269627574654e616d658692848484084e534e756d626572008484074e5356616c7565009584012a848401719f00868686",
			"hex",
		);

		expect(decodeAttributedBody(asciiBlob)).toBe("Hello iMessage");
		expect(decodeAttributedBody(koreanBlob)).toBe("안녕하세요 테스트 메시지입니다 🎉");
		expect(decodeAttributedBody(mutableBlob)).toBe("Mutable test");
	});

	it("decodes boundary lengths: 127 (1-byte), 128 and 660 (0x81 uint16LE), and 70000 (0x82 uint32LE)", () => {
		const s127 = "a".repeat(127);
		const s128 = "b".repeat(128);
		const sKoreanLong = "가나다라마바사 ".repeat(30);
		const s70k = "z".repeat(70_000);

		expect(decodeAttributedBody(makeTypedstream(s127))).toBe(s127);
		expect(decodeAttributedBody(makeTypedstream(s128))).toBe(s128);
		expect(decodeAttributedBody(makeTypedstream(sKoreanLong, true))).toBe(sKoreanLong);
		expect(decodeAttributedBody(makeTypedstream(s70k))).toBe(s70k);
	});

	it("strips Apple inline attachment placeholders (U+FFFC) cleanly", () => {
		const onlyPlaceholder = makeTypedstream("\uFFFC");
		const mixed = makeTypedstream("\uFFFC See attached invoice PDF");
		expect(decodeAttributedBody(onlyPlaceholder)).toBeUndefined();
		expect(decodeAttributedBody(mixed)).toBe("See attached invoice PDF");
	});

	it("returns undefined without throwing on null, empty, or truncated blobs", () => {
		expect(decodeAttributedBody(null)).toBeUndefined();
		expect(decodeAttributedBody(undefined)).toBeUndefined();
		expect(decodeAttributedBody(new Uint8Array())).toBeUndefined();
		expect(decodeAttributedBody(Buffer.from("not a typedstream"))).toBeUndefined();
		// Truncated length claims 200 bytes but ends immediately
		const truncated = Buffer.concat([
			Buffer.from("040b73747265616d74797065644e53537472696e67019484012b81c800", "hex"),
			Buffer.from("short"),
		]);
		expect(decodeAttributedBody(truncated)).toBeUndefined();
	});
});

describe("appleDateToEpochMs", () => {
	it("converts macOS 10.13+ nanosecond timestamps since 2001-01-01 UTC", () => {
		// 2026-10-15T12:00:00.000Z
		const expectedMs = Date.UTC(2026, 9, 15, 12, 0, 0);
		const appleNs = BigInt(expectedMs / 1000 - 978_307_200) * 1_000_000_000n;
		expect(appleDateToEpochMs(Number(appleNs))).toBe(expectedMs);
		expect(appleDateToEpochMs(appleNs)).toBe(expectedMs);
	});

	it("converts legacy macOS second timestamps since 2001-01-01 UTC", () => {
		const expectedMs = Date.UTC(2016, 5, 1, 0, 0, 0);
		const appleSec = expectedMs / 1000 - 978_307_200;
		expect(appleDateToEpochMs(appleSec)).toBe(expectedMs);
	});

	it("returns undefined for zero, null, or undefined dates", () => {
		expect(appleDateToEpochMs(0)).toBeUndefined();
		expect(appleDateToEpochMs(0n)).toBeUndefined();
		expect(appleDateToEpochMs(null)).toBeUndefined();
		expect(appleDateToEpochMs(undefined)).toBeUndefined();
	});
});
