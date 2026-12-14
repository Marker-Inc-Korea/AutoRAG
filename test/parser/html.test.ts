import { afterEach, describe, expect, it } from "vitest";
import { createDefaultParserRegistry } from "../../src/parser/defaults.ts";
import { ParseError } from "../../src/parser/errors.ts";
import { HtmlParser } from "../../src/parser/html.ts";
import { ISOLATED_PARSER_NAMES, IsolatedParseRunner } from "../../src/parser/isolated.ts";
import { createEncodedHtmlFixture, createHtmlFixture, createXhtmlFixture } from "../fixtures/document-formats.ts";

async function parse(virtualPath: string, content: string | Uint8Array) {
	const bytes = typeof content === "string" ? Buffer.from(content, "utf8") : content;
	return new HtmlParser().parse({ virtualPath, bytes });
}

async function rejection(promise: Promise<unknown>): Promise<unknown> {
	try {
		await promise;
	} catch (error) {
		return error;
	}
	throw new Error("expected a rejection");
}

function utf8WithStrayByte(before: string, after: string, meta = ""): Buffer {
	return Buffer.concat([
		Buffer.from(`<html><head>${meta}</head><body><p>${before}`),
		Buffer.from([0x92]),
		Buffer.from(`${after}</p></body></html>\n`),
	]);
}

const iso2022jp = Buffer.concat([
	Buffer.from('<html><head><meta charset="iso-2022-jp"></head><body><p>'),
	Buffer.from([0x1b, 0x24, 0x42, 0x46, 0x7c, 0x4b, 0x5c, 0x1b, 0x28, 0x42]),
	Buffer.from("</p></body></html>\n"),
]);

const longKorean = "열람실은 평일 오전 아홉 시에 엽니다. ".repeat(10).trim();

function utf8WithEscape(meta: string, sequence = "\x1b[0m"): Buffer {
	return Buffer.from(`<html><head>${meta}</head><body><p>로그 ${sequence} 끝</p></body></html>\n`, "utf8");
}

const undecodable = Buffer.concat([Buffer.from("<p>\x1b$B test "), Buffer.from([0xff]), Buffer.from("</p>")]);

const runners: IsolatedParseRunner[] = [];

afterEach(async () => {
	await Promise.all(runners.splice(0).map((runner) => runner.close()));
});

describe("HtmlParser routing", () => {
	it("owns .html, .htm and .xhtml in the default registry and parses in the isolated worker", () => {
		const registry = createDefaultParserRegistry();
		for (const path of ["/docs/a.html", "/docs/a.htm", "/docs/a.xhtml", "/docs/A.HTML"]) {
			expect(registry.getForVirtualPath(path)?.name, path).toBe("html");
		}
		expect(ISOLATED_PARSER_NAMES.has("html")).toBe(true);
	});
});

describe("HtmlParser text", () => {
	it("keeps headings, the list, the table and the link, and drops script and style content", async () => {
		const parsed = await parse("/docs/안내.html", createHtmlFixture("공지 marker"));

		expect(parsed.markdown).toBe(
			[
				"시립도서관",
				"",
				"# 도서관 이용 안내",
				"",
				"공지 marker",
				"",
				"열람실은 평일 **오전 9시**에 엽니다. 자세한 내용은 [운영 시간표](https://example.com/hours)를 확인하세요.",
				"",
				"## 대출 규칙",
				"",
				" -   일반 도서는 5권까지 빌릴 수 있습니다.",
				"-   참고 도서는 관내에서만 열람합니다.",
				"",
				"| 구분 | 대출 기간 |",
				"| --- | --- |",
				"| 일반 도서 | 14일 |",
				"| 정기 간행물 | 7일 |",
			].join("\n"),
		);
		expect(parsed.markdown).not.toMatch(/STYLE_ONLY|SCRIPT_ONLY|MODULE_ONLY|color/);
		expect(parsed.metadata).toEqual({ parser: "html" });
	});

	it("keeps CDATA text in an XHTML document and skips it in HTML, as browsers do", async () => {
		const page = "<html><body><p>열람 <![CDATA[도서관 a < b 안내]]> 끝</p></body></html>";

		expect((await parse("/docs/안내.xhtml", page)).markdown).toBe("열람 도서관 a < b 안내 끝");
		expect((await parse("/docs/안내.html", page)).markdown).toBe("열람 끝");
	});

	it.each([
		["a comment", "<html><body><p><!-- 예: <![CDATA[ -->본문 <![CDATA[끝]]></p></body></html>"],
		["a processing instruction", "<html><body><?note <![CDATA[ ?><p>본문 <![CDATA[끝]]></p></body></html>"],
		[
			"a processing instruction holding `>` and a tag",
			"<html><body><?note <![CDATA[ > <script> ?><p>본문 <![CDATA[끝]]></p></body></html>",
		],
		[
			"the DOCTYPE internal subset",
			'<!DOCTYPE html [<!ENTITY sample "<![CDATA["><!-- \' ] -->]><html><body><p>본문 <![CDATA[끝]]></p></body></html>',
		],
	])("ignores a CDATA marker inside %s of an XHTML document", async (_label, page) => {
		expect((await parse("/docs/a.xhtml", page)).markdown).toBe("본문 끝");
	});

	it("drops the XML declaration an XHTML document opens with", async () => {
		const parsed = await parse("/docs/행사.xhtml", createXhtmlFixture("행사 marker"));

		expect(parsed.markdown).toBe(
			[
				"연간 행사",
				"",
				"## 독서의 달 행사",
				"",
				"행사 marker",
				"",
				" 1.  작가와의 만남",
				" 2.  북 큐레이션 전시",
			].join("\n"),
		);
	});

	it("writes text verbatim, without markdown escapes, so an exact grep finds it", async () => {
		const parsed = await parse("/docs/config.html", "<p>Set config_file_name, arr[0] and C:\\Users\\me.</p>");

		expect(parsed.markdown).toBe("Set config_file_name, arr[0] and C:\\Users\\me.");
	});

	it("keeps only the alt text of a data: image", async () => {
		const image = `data:image/png;base64,${"A".repeat(2 * 1024 * 1024)}`;
		const parsed = await parse("/docs/map.html", `<p>약도: <img alt="정문 위치" src="${image}"></p>`);

		expect(parsed.markdown).toBe("약도: 정문 위치");
	});

	it("keeps only the link text of a data: link", async () => {
		const parsed = await parse(
			"/docs/files.html",
			'<p>신청서: <a href="  DATA:text/plain;base64,SGVsbG8=">내려받기</a>, <a href="https://example.com/form">온라인</a></p>',
		);

		expect(parsed.markdown).toBe("신청서: 내려받기, [온라인](https://example.com/form)");
	});

	it("keeps line breaks, nested list indentation and fenced code through the whitespace cleanup", async () => {
		const parsed = await parse(
			"/docs/guide.html",
			[
				"<p>첫 줄<br>둘째 줄</p>",
				"<ul>",
				"  <li>항목",
				"    <ul>",
				"      <li>하위 항목</li>",
				"    </ul>",
				"  </li>",
				"</ul>",
				'<pre><code class="language-js">const a = 1;\n  if (a) {\n    run();\n  }</code></pre>',
			].join("\n"),
		);

		expect(parsed.markdown).toBe(
			[
				"첫 줄",
				"둘째 줄",
				"",
				" -   항목",
				"     -   하위 항목",
				"",
				"```js",
				"const a = 1;",
				"  if (a) {",
				"    run();",
				"  }",
				"```",
			].join("\n"),
		);
	});
});

describe("HtmlParser charset", () => {
	it.each([
		[
			"windows-1252 with <meta charset>",
			createEncodedHtmlFixture("Café crème brûlée “quoted” Größe", "win1252", '<meta charset="windows-1252">'),
			"Café crème brûlée “quoted” Größe",
		],
		[
			"Shift_JIS with <meta charset>",
			createEncodedHtmlFixture("図書館のお知らせ", "shift_jis", '<meta charset="Shift_JIS">'),
			"図書館のお知らせ",
		],
		["UTF-16LE with a byte-order mark", createEncodedHtmlFixture("휴관 안내", "utf-16le"), "휴관 안내"],
		[
			"EUC-KR with an http-equiv charset",
			createEncodedHtmlFixture(
				"시설 점검으로 휴관합니다",
				"euc-kr",
				'<meta http-equiv="Content-Type" content="text/html; charset=euc-kr">',
			),
			"시설 점검으로 휴관합니다",
		],
		[
			"EUC-KR without a charset",
			createEncodedHtmlFixture("시설 점검으로 휴관합니다", "euc-kr"),
			"시설 점검으로 휴관합니다",
		],
		[
			"UTF-8 that wrongly declares euc-kr",
			createEncodedHtmlFixture("잘못 표시된 페이지", "utf8", '<meta charset="euc-kr">'),
			"잘못 표시된 페이지",
		],
		["UTF-8 with one stray byte", utf8WithStrayByte("열람실 안내 ", "입니다"), "열람실 안내 \uFFFD입니다"],
		[
			"UTF-8 with one stray byte under <meta charset=utf-8>",
			utf8WithStrayByte("열람실 안내 ", "입니다", '<meta charset="utf-8">'),
			"열람실 안내 \uFFFD입니다",
		],
		[
			"English UTF-8 with one stray byte",
			utf8WithStrayByte("Price — 5 € café ", " today"),
			"Price — 5 € café \uFFFD today",
		],
		[
			"EUC-KR mislabelled as utf-8",
			createEncodedHtmlFixture("시설 점검으로 휴관합니다", "euc-kr", '<meta charset="utf-8">'),
			"시설 점검으로 휴관합니다",
		],
		["ISO-2022-JP under its <meta charset>", iso2022jp, "日本"],
		["UTF-8 with an ANSI escape under a euc-kr label", utf8WithEscape('<meta charset="euc-kr">'), "로그 \x1b[0m 끝"],
		[
			"UTF-8 with an ANSI escape under an iso-2022-jp label",
			utf8WithEscape('<meta charset="iso-2022-jp">'),
			"로그 \x1b[0m 끝",
		],
		[
			"UTF-8 with a line-drawing escape under an iso-2022-jp label",
			utf8WithEscape('<meta charset="iso-2022-jp">', "\x1b(0"),
			"로그 \x1b(0 끝",
		],
		[
			"UTF-8 with an unknown ESC $ escape under an iso-2022-jp label",
			utf8WithEscape('<meta charset="iso-2022-jp">', "\x1b$X"),
			"로그 \x1b$X 끝",
		],
		[
			"UTF-8 with an ANSI escape under an iso-8859-1 label",
			utf8WithEscape('<meta charset="iso-8859-1">'),
			"로그 \x1b[0m 끝",
		],
		[
			"UTF-8 Korean with one stray byte under a windows-1252 label",
			utf8WithStrayByte(`${longKorean} `, "끝", '<meta charset="windows-1252">'),
			`${longKorean} \uFFFD끝`,
		],
		[
			"UTF-8 Korean with one stray byte under a shift_jis label",
			utf8WithStrayByte(`${longKorean} `, "끝", '<meta charset="shift_jis">'),
			`${longKorean} \uFFFD끝`,
		],
		[
			"windows-1252 under its own label",
			createEncodedHtmlFixture("Größe café", "win1252", '<meta charset="windows-1252">'),
			"Größe café",
		],
		[
			"Shift_JIS without a charset",
			createEncodedHtmlFixture("図書館は本日から年末年始の休館に入ります。開館は一月四日の予定です。", "shift_jis"),
			"図書館は本日から年末年始の休館に入ります。開館は一月四日の予定です。",
		],
		[
			"EUC-JP without a charset",
			createEncodedHtmlFixture("図書館は本日から年末年始の休館に入ります。開館は一月四日の予定です。", "euc-jp"),
			"図書館は本日から年末年始の休館に入ります。開館は一月四日の予定です。",
		],
		[
			"GBK without a charset",
			createEncodedHtmlFixture("图书馆将于本周六进行系统维护，届时暂停借阅服务，敬请谅解。", "gbk"),
			"图书馆将于本周六进行系统维护，届时暂停借阅服务，敬请谅解。",
		],
		[
			"Big5 without a charset",
			createEncodedHtmlFixture("圖書館將於本週六進行系統維護，屆時暫停借閱服務，敬請見諒。", "big5"),
			"圖書館將於本週六進行系統維護，屆時暫停借閱服務，敬請見諒。",
		],
		[
			"KOI8-R without a charset",
			createEncodedHtmlFixture("Библиотека закрыта на техническое обслуживание до понедельника.", "koi8-r"),
			"Библиотека закрыта на техническое обслуживание до понедельника.",
		],
		[
			"windows-1251 without a charset",
			createEncodedHtmlFixture("Библиотека закрыта на техническое обслуживание до понедельника.", "win1251"),
			"Библиотека закрыта на техническое обслуживание до понедельника.",
		],
		[
			"a short EUC-KR page without a charset that chardet calls windows-1252",
			createEncodedHtmlFixture("한글 공지", "euc-kr"),
			"한글 공지",
		],
		[
			"windows-1252 without a charset whose bytes also read as CP949",
			createEncodedHtmlFixture("Don’t miss the library’s talks: it’s free, and we’re open late.", "win1252"),
			"Don’t miss the library’s talks: it’s free, and we’re open late.",
		],
		[
			"EUC-KR under a windows-1252 label, as a browser shows it",
			createEncodedHtmlFixture("한글", "euc-kr", '<meta charset="iso-8859-1">'),
			"ÇÑ±Û",
		],
	])("decodes %s", async (_label, bytes, text) => {
		expect((await parse("/docs/page.html", bytes)).markdown).toBe(text);
	});
});

describe("HtmlParser failures", () => {
	it("fails with the decoder's own message, in-process and in the parse worker", async () => {
		const direct = await rejection(parse("/docs/jp.html", undecodable));
		const runner = new IsolatedParseRunner({ parserOptions: {}, fileTimeoutMs: 30_000 });
		runners.push(runner);
		const isolated = await rejection(runner.parse("html", { virtualPath: "/docs/jp.html", bytes: undecodable }));

		expect(direct).toBeInstanceOf(ParseError);
		expect((direct as ParseError).message).toBe(
			`Parser "html" failed for /docs/jp.html: ${((direct as ParseError).cause as Error).message}`,
		);
		expect(((direct as ParseError).cause as Error).message).toMatch(/ISO-2022-JP/);
		expect(isolated).toBeInstanceOf(ParseError);
		expect((isolated as ParseError).message).toBe((direct as ParseError).message);
	});

	it("parses the same page in the worker as in-process", async () => {
		const runner = new IsolatedParseRunner({ parserOptions: {}, fileTimeoutMs: 30_000 });
		runners.push(runner);
		const bytes = createEncodedHtmlFixture("작업자 marker", "euc-kr");

		await expect(runner.parse("html", { virtualPath: "/docs/공지.htm", bytes })).resolves.toEqual(
			await parse("/docs/공지.htm", bytes),
		);
	});
});
