import { describe, expect, it } from "vitest";
import { htmlToBasicMarkdown } from "../../src/web/fetch/html-renderer.ts";
import { parseHtmlFragment } from "../../src/web/fetch/turndown/html.ts";
import { TurndownService } from "../../src/web/fetch/turndown/index.ts";

function bookmarkExport(count: number): string {
	const lines = [
		"<!DOCTYPE NETSCAPE-Bookmark-file-1>",
		'<META HTTP-EQUIV="Content-Type" CONTENT="text/html; charset=UTF-8">',
		"<TITLE>Bookmarks</TITLE>",
		"<H1>Bookmarks</H1>",
		"<DL><p>",
		'    <DT><H3 ADD_DATE="1700000000">Bookmarks bar</H3>',
		"    <DL><p>",
	];
	for (let index = 0; index < count; index++) {
		lines.push(`        <DT><A HREF="https://example.com/${index}" ADD_DATE="1700000000">Bookmark ${index}</A>`);
	}
	lines.push("    </DL><p>", "</DL><p>");
	return lines.join("\n");
}

describe("htmlToBasicMarkdown reads script and style content as raw text", () => {
	it("keeps the page after a script that contains `<`", () => {
		const md = htmlToBasicMarkdown(
			'<script>!function(e){for(var t=0;t<e.length;t++)console.log(e[t])}(["a"]);</script><h1>Title</h1><p>All body text</p>',
		);
		expect(md).toBe("# Title\n\nAll body text");
	});

	it("does not let an end tag inside a script string close the page's elements", () => {
		expect(htmlToBasicMarkdown('<div><script>var s = "</div>"; leaked()</script><p>real</p></div>')).toBe("real");
		expect(htmlToBasicMarkdown('<div><p>before</p><script>document.write("</div>")</script><p>after</p></div>')).toBe(
			"before\n\nafter",
		);
	});

	it("ends raw text at the element's own end tag in any case", () => {
		expect(htmlToBasicMarkdown('<SCRIPT type="text/javascript">x = "<b>bold</b>";</SCRIPT ><p>upper</p>')).toBe(
			"upper",
		);
		expect(htmlToBasicMarkdown("<style>p > a { color: red }</style><p>styled</p>")).toBe("styled");
	});
});

describe("htmlToBasicMarkdown closes the elements HTML leaves implied", () => {
	it("renders unclosed list items as sibling lines", () => {
		expect(htmlToBasicMarkdown("<ul><li>one<li>two<li>three</ul>")).toBe("-   one\n-   two\n-   three");
		expect(htmlToBasicMarkdown("<ul><li>a<ul><li>a1<li>a2</ul><li>b</ul>")).toBe(
			"-   a\n    -   a1\n    -   a2\n-   b",
		);
	});

	it("renders a table with unclosed cells and rows without duplicated cells", () => {
		expect(htmlToBasicMarkdown("<table><tr><th>a<th>b<tr><td>1<td>2<tr><td>3<td>4</table>")).toBe(
			"| a | b |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |",
		);
	});

	it("closes an open paragraph at a block start tag, as browsers do", () => {
		expect(htmlToBasicMarkdown("<p>intro<blockquote><p>quoted</p></blockquote>")).toBe("intro\n\n> quoted");
		expect(htmlToBasicMarkdown("<p>intro<div>block<p>para</div>tail")).toBe("intro\n\nblock\n\npara\n\ntail");
	});

	it("closes an open table section, row and cell at the next section", () => {
		expect(htmlToBasicMarkdown("<table><thead><tr><th>h1<th>h2<tbody><tr><td>a<td>b</table>")).toBe(
			"| h1 | h2 |\n| --- | --- |\n| a | b |",
		);
	});

	it("reads a 5,000-entry bookmark export as flat entries", () => {
		const lines = htmlToBasicMarkdown(bookmarkExport(5000)).split("\n");

		expect(lines.filter((line) => line.startsWith("[Bookmark "))).toHaveLength(5000);
		expect(lines).toContain("[Bookmark 4999](https://example.com/4999)");
	});

	it("does not overflow the stack on 10,000 unclosed list items", () => {
		const lines = htmlToBasicMarkdown(`<ul>${"<li>item".repeat(10_000)}</ul>`).split("\n");

		expect(lines).toHaveLength(10_000);
		expect(new Set(lines)).toEqual(new Set(["-   item"]));
	});
});

describe("htmlToBasicMarkdown caps how deep elements nest", () => {
	it("keeps all the text of 10,000 unclosed <b>", () => {
		expect(htmlToBasicMarkdown(`<p>${"<b>x".repeat(10_000)}</p>`).match(/x/g)).toHaveLength(10_000);
	});

	it("converts 50,000 nested <div>", () => {
		expect(htmlToBasicMarkdown(`${"<div>".repeat(50_000)}deep text${"</div>".repeat(50_000)}`)).toBe("deep text");
	});

	it("keeps the structure of a table, a list and a link that start past the cap", () => {
		expect(
			htmlToBasicMarkdown(
				`${"<div>".repeat(600)}<table><tr><th>h1</th><th>h2</th></tr><tr><td>a</td><td>b</td></tr></table><ul><li>one</li><li>two</li></ul><p><a href="https://example.com">link</a> text</p>`,
			),
		).toBe("| h1 | h2 |\n| --- | --- |\n| a | b |\n\n-   one\n-   two\n\n[link](https://example.com) text");
	});

	it("keeps text that lands past the cap inside a table cell", () => {
		const md = htmlToBasicMarkdown(
			`${"<div>".repeat(253)}<table><tr><th>h1</th><th>h2</th></tr><tr><td>cell${"<span>".repeat(256)}<b>LOSTTEXT</b></td><td>b</td></tr></table>`,
		);

		expect(md).toContain("| h1 | h2 |");
		expect(md).toContain("LOSTTEXT");
	});

	it("keeps script content out of the text past the cap", () => {
		expect(htmlToBasicMarkdown(`${"<div>".repeat(600)}<script>hidden()</script><p>after</p>`)).toBe("after");
	});

	it("renders a nested list below the cap as before", () => {
		expect(
			htmlToBasicMarkdown("<ul><li>a<ul><li>a1<ul><li>a1x</li></ul></li><li>a2</li></ul></li><li>b</li></ul>"),
		).toBe("-   a\n    -   a1\n        -   a1x\n    -   a2\n-   b");
	});
});

describe("htmlToBasicMarkdown stays linear on long whitespace runs", () => {
	it("converts a <pre> holding 300,000 spaces", { timeout: 10_000 }, () => {
		expect(htmlToBasicMarkdown(`<pre>x${" ".repeat(300_000)}y</pre>`)).toBe(`x${" ".repeat(300_000)}y`);
	});

	it("converts an opening tag holding 300,000 spaces", { timeout: 10_000 }, () => {
		expect(htmlToBasicMarkdown(`<p${" ".repeat(300_000)}class="x">text</p>`)).toBe("text");
	});

	it("converts 200,000 `<a` with no `>` after them", { timeout: 10_000 }, () => {
		expect(htmlToBasicMarkdown("<a".repeat(200_000))).toBe("<a".repeat(200_000));
	});

	it("keeps the text tokens of a tag scan that finds no `>`", () => {
		expect(htmlToBasicMarkdown("<a<a<a")).toBe("<a<a<a");
		expect(htmlToBasicMarkdown("<a<# x")).toBe("<a<\\# x");
		expect(htmlToBasicMarkdown("<a '<b>q")).toBe("<a '**q**");
		expect(htmlToBasicMarkdown('<">"<">"<p>end')).toBe('<">"<">"\n\nend');
	});

	it("trims trailing blanks, emphasis whitespace and list newlines as the regexes did", () => {
		expect(htmlToBasicMarkdown("<pre>x \t\r\n y \n\t \n</pre>")).toBe("x \t\r\n y");
		expect(htmlToBasicMarkdown("<p><b> bold </b>and <em>\n em \n</em>!</p>")).toBe("**bold** and _em_ !");
		expect(htmlToBasicMarkdown("<ul><li>a<p>p1</p></li><li>b</li></ul>")).toBe("-   a\n    \n    p1\n    \n-   b");
		expect(htmlToBasicMarkdown('<p><a href="x" title="t">link</a> <img src="i.png" alt="pic"/></p>')).toBe(
			'[link](x "t") ![pic](i.png)',
		);
	});
});

describe("htmlToBasicMarkdown skips processing instructions as bogus comments", () => {
	it("drops an XML declaration and Word's mid-body namespace declarations", () => {
		expect(htmlToBasicMarkdown('<?xml version="1.0" encoding="UTF-8"?><html><body><p>body</p></body></html>')).toBe(
			"body",
		);
		expect(
			htmlToBasicMarkdown(
				'<p>Word<?xml:namespace prefix = o ns = "urn:schemas-microsoft-com:office:office" /><o:p>text</o:p></p>',
			),
		).toBe("Wordtext");
	});

	it("ends one at its first `>`, as browsers do, even inside quotes", () => {
		expect(htmlToBasicMarkdown('<p>php <?php echo "a > b"; ?> end</p>')).toBe('php b"; ?> end');
	});
});

describe("htmlToBasicMarkdown keeps table text and rows", () => {
	it("keeps a table caption above the table", () => {
		expect(
			htmlToBasicMarkdown(
				"<table><caption>Fees 2026</caption><tr><th>Item</th><th>Fee</th></tr><tr><td>A</td><td>1</td></tr></table>",
			),
		).toBe("Fees 2026\n\n| Item | Fee |\n| --- | --- |\n| A | 1 |");
	});

	it("renders a headerless table of one-line cells as rows under an empty header", () => {
		expect(
			htmlToBasicMarkdown(
				"<p>Prices</p><table><caption>Fruit</caption><tr><td>apple</td><td>1,000</td></tr><tr><td>pear</td></tr></table><p>end</p>",
			),
		).toBe("Prices\n\nFruit\n\n| | |\n| --- | --- |\n| apple | 1,000 |\n| pear |\n\nend");
	});

	it("flattens a headerless table with a nested table, a multi-line cell, text outside cells or one column", () => {
		expect(
			htmlToBasicMarkdown(
				"<table><tr><td><table><tr><td>a</td><td>b</td></tr></table></td><td>out</td></tr></table>",
			),
		).toBe("a\n\nb\n\nout");
		expect(htmlToBasicMarkdown("<table><tr><td><p>one</p><p>two</p></td><td>c</td></tr></table>")).toBe(
			"one\n\ntwo\n\nc",
		);
		expect(htmlToBasicMarkdown("<table><tr><td>a</td>stray<td>b</td></tr></table>")).toBe("a\n\nstray\n\nb");
		expect(htmlToBasicMarkdown("<table><tr><td>only</td></tr><tr><td>column</td></tr></table>")).toBe(
			"only\n\ncolumn",
		);
	});

	it("flattens a headerless table inside another table or with a carriage return in a cell", () => {
		expect(
			htmlToBasicMarkdown(
				"<table><tr><th>구간</th><th>운임</th></tr><tr><td><table><tr><td>서울</td><td>09:00</td></tr></table></td><td>9000</td></tr></table>",
			),
		).toBe("| 구간 | 운임 |\n| --- | --- |\n| 서울\n\n09:00 | 9000 |");
		expect(
			htmlToBasicMarkdown("<table><tr><td>a</td><td><table><tr><td>x</td><td>y</td></tr></table></td></tr></table>"),
		).toBe("a\n\nx\n\ny");
		expect(
			htmlToBasicMarkdown(
				'<table><tr><td>서울</td><td><a href="/fare" title="평일&#13;주말 제외">9000</a></td></tr></table>',
			),
		).toBe('서울\n\n[9000](/fare "평일\r주말 제외")');
	});

	it("writes a heading table inside another table without its caption, as before", () => {
		expect(
			htmlToBasicMarkdown(
				"<table><tr><th>품목</th><th>수량</th><th>가격</th></tr><tr><td>세트</td><td>1</td><td><table><caption>내역</caption><tr><th>제품</th><th>금액</th></tr><tr><td>볼펜</td><td>500</td></tr></table></td></tr><tr><td>노트</td><td>2</td><td>3500</td></tr></table>",
			),
		).toBe(
			"| 품목 | 수량 | 가격 |\n| --- | --- | --- |\n| 세트 | 1 | | 제품 | 금액 |\n| --- | --- |\n| 볼펜 | 500 | |\n| 노트 | 2 | 3500 |",
		);
	});

	it("closes a caption left open before the rows", () => {
		expect(htmlToBasicMarkdown("<table><caption>운임<tr><td>서울<td>3500</table>")).toBe(
			"운임\n\n| | |\n| --- | --- |\n| 서울 | 3500 |",
		);
	});

	it("flattens a headerless table whose cells hold block syntax or no text", () => {
		expect(
			htmlToBasicMarkdown(
				"<table><tr><td><blockquote>반품 불가</blockquote></td><td><h3>예외</h3></td></tr></table>",
			),
		).toBe("> 반품 불가\n\n### 예외");
		expect(htmlToBasicMarkdown("<table><tr><td>&nbsp;</td><td></td></tr></table><p>본문</p>")).toBe("본문");
	});

	it("checks a cell holding 130,000 empty tables", { timeout: 10_000 }, () => {
		expect(
			htmlToBasicMarkdown(`<table><tr><td>재고${"<table></table>".repeat(130_000)}</td><td>120</td></tr></table>`),
		).toBe("재고\n\n120");
	});

	it("writes each value once when a caption or a cell holds rows", () => {
		expect(htmlToBasicMarkdown("<table><caption>운임<button>보기<tr><td>서울<td>3500</table>")).toBe(
			"운임보기\n\n서울\n\n3500",
		);
		expect(htmlToBasicMarkdown("<table><caption>운임<button>보기<tr><th>서울<th>3500</table>")).toBe(
			"| 서울 | 3500 |\n| --- | --- |",
		);
		expect(
			htmlToBasicMarkdown(
				"<table><tr><td>서울</td><td><template><tr><td>item</td></tr></template></td></tr></table>",
			),
		).toBe("서울\n\nitem");
	});

	it("flattens a headerless table whose cells show no text", () => {
		const empty = `${"<td></td>".repeat(9)}</tr>${`<tr>${"<td></td>".repeat(10)}</tr>`.repeat(5)}</table>`;
		expect(htmlToBasicMarkdown(`<table><tr><td>&emsp;</td>${empty}`)).toBe("&emsp;");
		expect(htmlToBasicMarkdown(`<table><tr><td>&#8203;</td>${empty}`)).toBe("\u200b");
		expect(htmlToBasicMarkdown(`<table><tr><td><a name="top"></a></td>${empty}`)).toBe("[]()");
	});

	it("flattens a headerless table whose cells show only a blank link or formatting", () => {
		const empty = `${"<td></td>".repeat(9)}</tr>${`<tr>${"<td></td>".repeat(10)}</tr>`.repeat(5)}</table>`;
		expect(htmlToBasicMarkdown(`<table><tr><td><a name="top">&nbsp;</a></td>${empty}`)).toBe("[\u00a0]()");
		expect(htmlToBasicMarkdown(`<table><tr><td><b>&emsp;</b></td>${empty}`)).toBe("**&emsp;**");
		expect(htmlToBasicMarkdown(`<table><tr><td><a href="/wiki/A_(B)"></a></td>${empty}`)).toBe("[](/wiki/A_\\(B\\))");
	});

	it("checks a long inline code cell in linear time", { timeout: 10_000 }, () => {
		const code = "[](".repeat(100_000);
		expect(htmlToBasicMarkdown(`<table><tr><td><code>${code}</code></td><td>1</td></tr></table>`)).toBe(
			`| | |\n| --- | --- |\n| \`${code}\` | 1 |`,
		);
	});

	it("does not let a caption on its own line open a code fence", () => {
		expect(
			htmlToBasicMarkdown(
				"<table><caption><h3>기간</h3></caption><caption><del>~6월</del></caption><tr><th>품목<th>가격</table><h2>할인</h2>",
			),
		).toBe("### 기간\n\n\\~~~6월~~\n\n| 품목 | 가격 |\n| --- | --- |\n\n## 할인");
		expect(
			htmlToBasicMarkdown(
				"<table><caption>비용</caption><caption>할인</caption><caption><h3>주의</h3></caption><caption>끝</caption><tr><th>a<th>b</table>",
			),
		).toBe("비용 할인\n\n### 주의\n\n끝\n\n| a | b |\n| --- | --- |");
	});

	it("keeps a block caption in its own paragraph", () => {
		expect(
			htmlToBasicMarkdown(
				"<table><caption>금액</caption><caption><pre><code>주말 제외</code></pre></caption><tr><th>품목<th>가격</table><h2>할인</h2>",
			),
		).toBe("금액\n\n```\n주말 제외\n```\n\n| 품목 | 가격 |\n| --- | --- |\n\n## 할인");
	});

	it("keeps every caption of a table", () => {
		expect(
			htmlToBasicMarkdown(
				'<table><caption>배송비</caption><caption align="bottom">제주 제외</caption><tr><td>서울</td><td>3500</td></tr></table>',
			),
		).toBe("배송비 제주 제외\n\n| | |\n| --- | --- |\n| 서울 | 3500 |");
	});

	it("flattens a headerless table with a pipe in a cell or a merged cell", () => {
		expect(htmlToBasicMarkdown("<table><tr><td>A | B</td><td>9000</td></tr></table>")).toBe("A | B\n\n9000");
		expect(htmlToBasicMarkdown("<table><tr><td><code>a|b</code></td><td>c</td></tr></table>")).toBe("`a|b`\n\nc");
		expect(
			htmlToBasicMarkdown(
				'<table><tr><td>City</td><td>Time</td></tr><tr><td rowspan="2">Seoul</td><td>09:00</td></tr><tr><td>10:00</td></tr></table>',
			),
		).toBe("City\n\nTime\n\nSeoul\n\n09:00\n\n10:00");
		expect(
			htmlToBasicMarkdown('<table><tr><td colspan="2">Total</td></tr><tr><td>a</td><td>b</td></tr></table>'),
		).toBe("Total\n\na\n\nb");
		expect(htmlToBasicMarkdown('<table><tr><td colspan="1">a</td><td>b</td></tr></table>')).toBe(
			"| | |\n| --- | --- |\n| a | b |",
		);
	});

	it("converts 30 nested tables with heading rows", { timeout: 10_000 }, () => {
		const html = `${"<table><tr><th>h</th></tr><tr><td>".repeat(30)}deepest${"</td></tr></table>".repeat(30)}`;
		expect(htmlToBasicMarkdown(html)).toContain("deepest");
	});
});

describe("htmlToBasicMarkdown decodes HTML 4 named character references", () => {
	it("decodes quotes, symbols and case-sensitive letters", () => {
		expect(
			htmlToBasicMarkdown("<p>&lsquo;a&rsquo; &ldquo;b&rdquo; &middot; &rArr; &rarr; &Aacute;&aacute; &euro;5</p>"),
		).toBe("‘a’ “b” · ⇒ → Áá €5");
	});

	it("leaves the en, em and thin space names as written", () => {
		expect(htmlToBasicMarkdown("<p>09:00<span>&emsp;</span>17:00</p>")).toBe("09:00&emsp;17:00");
		expect(htmlToBasicMarkdown("<p>&ensp;&gt;100 mg 1<b>&thinsp;</b>000</p>")).toBe("&ensp;>100 mg 1**&thinsp;**000");
	});

	it("leaves new names without a semicolon and Object property names as written", () => {
		expect(htmlToBasicMarkdown("<p>?id=1&lang=ko&image=2 &rarr &constructor; &toString; &copy 2026</p>")).toBe(
			"?id=1&lang=ko&image=2 &rarr &constructor; &toString; © 2026",
		);
	});
});

describe("htmlToBasicMarkdown stays linear on long lists and line separators", () => {
	it("numbers a list again after its items are reordered between conversions", () => {
		const root = parseHtmlFragment("<ol><li>start</li><li>finish</li></ol>");
		expect(new TurndownService().turndown(root)).toBe("1.  start\n2.  finish");
		Array.prototype.reverse.call(root.childNodes[0]?.childNodes);
		expect(new TurndownService().turndown(root)).toBe("1.  finish\n2.  start");
	});

	it("numbers a list again when its children are converted after a reorder", () => {
		const service = new TurndownService();
		const root = parseHtmlFragment("<ol><li>start</li><li>finish</li></ol>");
		const list = root.childNodes[0];
		if (!list) throw new Error("no list");
		expect(service.turndown(root)).toBe("1.  start\n2.  finish");
		Array.prototype.reverse.call(list.childNodes);
		expect(service.convertChildren(list)).toBe("1.  finish\n2.  start");
	});

	it("numbers a 400,000-item ordered list", { timeout: 10_000 }, () => {
		const lines = htmlToBasicMarkdown(`<ol>${"<li>item".repeat(400_000)}</ol>`).split("\n");
		expect(lines).toHaveLength(400_000);
		expect(lines.at(-1)).toBe("400000.  item");
	});

	it("escapes text holding 200,000 line separators", { timeout: 10_000 }, () => {
		expect(htmlToBasicMarkdown(`<p>${"\u2028".repeat(200_000)}# heading</p>`)).toBe("\\# heading");
	});
});
