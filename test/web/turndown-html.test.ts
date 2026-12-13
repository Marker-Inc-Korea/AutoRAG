import { describe, expect, it } from "vitest";
import { htmlToBasicMarkdown } from "../../src/web/fetch/html-renderer.ts";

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
