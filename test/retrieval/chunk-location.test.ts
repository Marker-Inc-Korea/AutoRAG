import { describe, expect, it } from "vitest";
import { type ParsedPages, pageRange } from "../../src/parser/pages.ts";
import {
	buildChunkLocationIndex,
	describeLocation,
	locateChunk,
	locateChunkInIndex,
	locationSuffix,
	resultContextSuffix,
} from "../../src/retrieval/chunk-location.ts";
import { refSectionLabel } from "../helpers/section-scan-reference.ts";

function refLocateChunk(document: string, chunk: string, pages?: ParsedPages): ReturnType<typeof locateChunk> {
	const wanted = chunk
		.split("\n")
		.map((line) => line.trim())
		.filter((line) => line.length > 0);
	if (wanted.length === 0) return undefined;
	const lines = document.split("\n").map((line) => line.trim());
	let found: { start: number; end: number } | undefined;
	for (let start = 0; start < lines.length; start++) {
		if (lines[start] !== wanted[0]) continue;
		let end = start;
		let matched = 1;
		for (let next = start + 1; matched < wanted.length && next < lines.length; next++) {
			if (lines[next] === "") continue;
			if (lines[next] !== wanted[matched]) break;
			matched++;
			end = next;
		}
		if (matched !== wanted.length) continue;
		if (found !== undefined) return undefined;
		found = { start, end };
	}
	if (found === undefined) return undefined;
	let section: string | undefined;
	for (let index = found.start; index >= 0 && section === undefined; index--) {
		section = refSectionLabel(lines[index] ?? "");
	}
	const lineStart = found.start + 1;
	const lineEnd = found.end + 1;
	const range = pages?.mode === "layout" ? pageRange(pages, lineStart, lineEnd) : undefined;
	return {
		lineStart,
		lineEnd,
		...(range ?? {}),
		...(section !== undefined ? { section } : {}),
	};
}

const STATUTE = [
	"# 이용약관",
	"",
	"제1조(목적)",
	"이 약관은 서비스 이용에 관한 사항을 정한다.",
	"",
	"제5조(회원의 의무)",
	"① 회원은 관계 법령을 준수하여야 한다.",
	"② 회원은 타인의 계정을 도용하여서는 아니 된다.",
	"③ 회원은 서비스의 운영을 방해하여서는 아니 된다.",
	"",
	"제6조(계약의 해지)",
	"① 회원은 언제든지 해지를 요청할 수 있다.",
	"",
].join("\n");

describe("locateChunk", () => {
	it("returns the 1-based line range and the enclosing article of a chunk", () => {
		const chunk = "① 회원은 관계 법령을 준수하여야 한다.\n② 회원은 타인의 계정을 도용하여서는 아니 된다.";
		expect(locateChunk(STATUTE, chunk)).toEqual({ lineStart: 7, lineEnd: 8, section: "제5조(회원의 의무)" });
	});

	it("names the article when the chunk itself starts at the article line", () => {
		const chunk = "제5조(회원의 의무)\n① 회원은 관계 법령을 준수하여야 한다.";
		expect(locateChunk(STATUTE, chunk)).toEqual({ lineStart: 6, lineEnd: 7, section: "제5조(회원의 의무)" });
	});

	it("falls back to the nearest markdown heading when there is no article line", () => {
		const doc = "# Deploy\n\nintro\n\n## Rollback\nrun the script\nthen verify\n";
		expect(locateChunk(doc, "run the script\nthen verify")).toEqual({
			lineStart: 6,
			lineEnd: 7,
			section: "Rollback",
		});
	});

	it("ignores blank lines and indentation differences between the chunk and the document", () => {
		const chunk =
			"  ② 회원은 타인의 계정을 도용하여서는 아니 된다.  \n\n③ 회원은 서비스의 운영을 방해하여서는 아니 된다.";
		expect(locateChunk(STATUTE, chunk)).toMatchObject({ lineStart: 8, lineEnd: 9 });
	});

	it("omits the section when nothing precedes the chunk", () => {
		expect(locateChunk("alpha\nbeta\n", "beta")).toEqual({ lineStart: 2, lineEnd: 2 });
	});

	it("returns nothing when the chunk is not in the document", () => {
		expect(locateChunk(STATUTE, "제9조(없는 조항)")).toBeUndefined();
	});

	it("returns nothing when the chunk text occurs twice, so a wrong line is never reported", () => {
		expect(locateChunk("same line\nother\nsame line\n", "same line")).toBeUndefined();
	});

	it("returns nothing for an empty chunk", () => {
		expect(locateChunk(STATUTE, " \n\n")).toBeUndefined();
	});

	it("locates interior rows of a split GFM table chunk that repeats its two-line header", () => {
		const doc = [
			"## 제10장 지원 한도 총괄표",
			"",
			"| 연도 | 사업 | 항목 | 지원 한도 |",
			"| --- | --- | --- | --- |",
			"| 2025년 | 광역형 | 장비비 | 320만 원 |",
			"| 2026년 | 광역형 | 교육비 | 85만 원 |",
			"| 2026년 | 광역형 | 장비비 | 480만 원 |",
			"| 2026년 | 광역형 | 인증비 | 95만 원 |",
			"",
			"부칙: 공고일로부터 적용한다.",
		].join("\n");
		const pages: ParsedPages = {
			mode: "layout",
			pageCount: 2,
			spans: [
				{ page: 1, lineStart: 1, lineEnd: 6 },
				{ page: 2, lineStart: 7, lineEnd: 10 },
			],
		};
		const interiorChunk = [
			"| 연도 | 사업 | 항목 | 지원 한도 |",
			"| --- | --- | --- | --- |",
			"| 2026년 | 광역형 | 장비비 | 480만 원 |",
			"| 2026년 | 광역형 | 인증비 | 95만 원 |",
		].join("\n");
		expect(locateChunk(doc, interiorChunk, pages)).toEqual({
			lineStart: 7,
			lineEnd: 8,
			pageStart: 2,
			pageEnd: 2,
			section: "제10장 지원 한도 총괄표",
		});

		const tailChunkWithPostscript = `${interiorChunk}\n\n부칙: 공고일로부터 적용한다.`;
		expect(locateChunk(doc, tailChunkWithPostscript, pages)).toEqual({
			lineStart: 7,
			lineEnd: 10,
			pageStart: 2,
			pageEnd: 2,
			section: "제10장 지원 한도 총괄표",
		});
	});

	it("locates split GFM table chunks whose repeated header contains escaped pipes", () => {
		const doc = [
			"## 지원 한도",
			"",
			"| Item \\| Alias | Limit |",
			"| --- | --- |",
			"| Row 1 | 100 |",
			"| A \\| B | 200 |",
			"| Row 3 | 300 |",
		].join("\n");
		const chunk = ["| Item \\| Alias | Limit |", "| --- | --- |", "| Row 3 | 300 |"].join("\n");
		expect(locateChunk(doc, chunk)).toEqual({
			lineStart: 7,
			lineEnd: 7,
			section: "지원 한도",
		});
	});

	it("locates verbatim and split table chunks immediately preceded by a heading or prose line containing pipes", () => {
		const doc = ["# Pricing | retail", "| Item | Price |", "| --- | --- |", "| Bolt | 10 |", "| Nut | 20 |"].join(
			"\n",
		);
		expect(locateChunk(doc, "| Item | Price |\n| --- | --- |\n| Bolt | 10 |")).toEqual({
			lineStart: 2,
			lineEnd: 4,
			section: "Pricing | retail",
		});
		expect(locateChunk(doc, "| Item | Price |\n| --- | --- |\n| Nut | 20 |")).toEqual({
			lineStart: 5,
			lineEnd: 5,
			section: "Pricing | retail",
		});

		const proseDoc = ["Note: retail | wholesale", "| Item | Price |", "| --- | --- |", "| Bolt | 10 |"].join("\n");
		expect(locateChunk(proseDoc, "| Item | Price |\n| --- | --- |\n| Bolt | 10 |")).toEqual({
			lineStart: 2,
			lineEnd: 4,
		});
	});

	it("declines a verbatim first-table match when a later table has the same interior rows", () => {
		const header = "| A |\n| --- |";
		const chunk = `${header}\n| x |`;
		expect(locateChunk(`## A\n${chunk}\n\n## B\n${header}\n| y |\n| x |`, chunk)).toBeUndefined();
	});

	it("refuses a repeated GFM header when the rows belong to a different header or occur twice", () => {
		const doc = [
			"| 구분 | 금액 |",
			"| --- | --- |",
			"| 교육비 | 30만 원 |",
			"| 장비비 | 100만 원 |",
			"| 홍보비 | 50만 원 |",
			"| 장비비 | 100만 원 |",
		].join("\n");
		expect(locateChunk(doc, "| 다른열 | 금액 |\n| --- | --- |\n| 홍보비 | 50만 원 |")).toBeUndefined();
		expect(locateChunk(doc, "| 구분 | 금액 |\n| --- | --- |\n| 장비비 | 100만 원 |")).toBeUndefined();
	});
});

describe("describeLocation", () => {
	it("renders a range, a single line, and the section the same way every time", () => {
		expect(describeLocation({ lineStart: 7, lineEnd: 8, section: "제5조(회원의 의무)" })).toBe(
			'lines 7-8, section "제5조(회원의 의무)"',
		);
		expect(describeLocation({ lineStart: 7, lineEnd: 7 })).toBe("line 7");
		expect(describeLocation({ lineStart: 7 })).toBe("line 7");
		expect(describeLocation({ section: "Rollback" })).toBe('section "Rollback"');
	});

	it("renders nothing when no location is known", () => {
		expect(describeLocation({})).toBeUndefined();
	});
});

describe("locationSuffix", () => {
	it("annotates a result the backend measured and leaves others untouched", () => {
		expect(locationSuffix({ lineNumber: 7, lineEnd: 8, section: "제5조(회원의 의무)" })).toBe(
			' (lines 7-8, section "제5조(회원의 의무)")',
		);
		expect(locationSuffix({ method: "bm25" })).toBe("");
		expect(locationSuffix({ lineNumber: "7", section: "" })).toBe("");
	});
});

describe("resultContextSuffix", () => {
	it("formats timestamps to minute precision according to locale without dropping the measured location", () => {
		const metadata = {
			lineNumber: 3,
			lineEnd: 3,
			chatName: "Project Falcon",
			senderNickname: "Ada",
			startedAt: "2026-08-30T19:12:45+09:00",
			subject: "Quote review",
		};

		expect(resultContextSuffix(metadata, { locale: "ko-KR", timeZone: "Asia/Seoul" })).toBe(
			' (line 3; chat: "Project Falcon", from: "Ada", at: "2026년 8월 30일 오후 7:12", subject: "Quote review")',
		);
		expect(resultContextSuffix(metadata, { locale: "en-US", timeZone: "UTC" })).toBe(
			' (line 3; chat: "Project Falcon", from: "Ada", at: "Aug 30, 2026, 10:12 AM", subject: "Quote review")',
		);
		expect(resultContextSuffix(metadata, { locale: "ja-JP", timeZone: "Asia/Tokyo" })).toBe(
			' (line 3; chat: "Project Falcon", from: "Ada", at: "2026年8月30日 19:12", subject: "Quote review")',
		);
	});

	it("formats string and numeric epoch timestamps (seconds and milliseconds) to minute precision", () => {
		const epochSeconds = 1_722_345_678;
		const options = { locale: "en-US", timeZone: "UTC" };
		const expected = ' (chat: "releases", from: "Ada Lovelace", at: "Jul 30, 2024, 1:21 PM")';

		expect(
			resultContextSuffix(
				{ channelName: "releases", userName: "Ada Lovelace", timestamp: `${epochSeconds}.123` },
				options,
			),
		).toBe(expected);
		expect(
			resultContextSuffix({ channelName: "releases", userName: "Ada Lovelace", timestamp: epochSeconds }, options),
		).toBe(expected);
		expect(
			resultContextSuffix(
				{ channelName: "releases", userName: "Ada Lovelace", timestamp: epochSeconds * 1_000 + 456 },
				options,
			),
		).toBe(expected);
	});

	it("keeps date-only values as locale-formatted dates without shifting across time zones", () => {
		expect(resultContextSuffix({ date: "2026-08-30" }, { locale: "ko-KR", timeZone: "America/Los_Angeles" })).toBe(
			' (at: "2026년 8월 30일")',
		);
		expect(resultContextSuffix({ date: "2026-08-30" }, { locale: "en-US", timeZone: "America/Los_Angeles" })).toBe(
			' (at: "Aug 30, 2026")',
		);
	});

	it("surfaces mail sender, date, and subject while ignoring unrelated metadata", () => {
		const suffix = resultContextSuffix(
			{
				from: "legal@example.com",
				date: "2026-08-30T10:00:59Z",
				subject: "Contract renewal",
				internalScoreFeature: 0.42,
			},
			{ locale: "en-US", timeZone: "UTC" },
		);

		expect(suffix).toContain('from: "legal@example.com"');
		expect(suffix).toContain('at: "Aug 30, 2026, 10:00 AM"');
		expect(suffix).not.toContain(":59");
		expect(suffix).toContain('subject: "Contract renewal"');
		expect(suffix).not.toContain("internalScoreFeature");
	});

	it("caps source context and ignores unknown or non-string values", () => {
		const suffix = resultContextSuffix({
			chatName: "x".repeat(200),
			senderName: "y".repeat(200),
			subject: "z".repeat(200),
			secret: "not allowed",
			publishedAt: { nested: true },
		});

		expect(suffix.length).toBeLessThanOrEqual(123);
		expect(suffix).not.toContain("not allowed");
		expect(resultContextSuffix({ method: "bm25", score: 0.9 })).toBe("");
	});

	it("renders sourceMtimeMs as modified when no message timestamp is present", () => {
		const mtimeMs = Date.UTC(2025, 10, 15, 10, 30);
		expect(resultContextSuffix({ lineNumber: 4, sourceMtimeMs: mtimeMs }, { locale: "en-US", timeZone: "UTC" })).toBe(
			' (line 4; modified: "Nov 15, 2025, 10:30 AM")',
		);
		expect(
			resultContextSuffix(
				{ timestamp: Date.UTC(2025, 10, 1, 9, 0), sourceMtimeMs: mtimeMs },
				{ locale: "en-US", timeZone: "UTC" },
			),
		).toBe(' (at: "Nov 1, 2025, 9:00 AM")');
	});
});

const PAGED_DOC = ["alpha one", "alpha two", "", "bravo one", "bravo two", "", "charlie one", "", "delta one", ""].join(
	"\n",
);
const LAYOUT: ParsedPages = {
	mode: "layout",
	pageCount: 4,
	spans: [
		{ page: 1, lineStart: 1, lineEnd: 2 },
		{ page: 2, lineStart: 4, lineEnd: 5 },
		{ page: 4, lineStart: 9, lineEnd: 9 },
	],
};

describe("locateChunk pages", () => {
	it("reports the page a chunk sits on, next to its line range", () => {
		expect(locateChunk(PAGED_DOC, "bravo one", LAYOUT)).toEqual({
			lineStart: 4,
			lineEnd: 4,
			pageStart: 2,
			pageEnd: 2,
		});
	});

	it("reports both pages for a chunk that spans a page break", () => {
		expect(locateChunk(PAGED_DOC, "alpha two\nbravo one", LAYOUT)).toMatchObject({
			lineStart: 2,
			lineEnd: 4,
			pageStart: 1,
			pageEnd: 2,
		});
	});

	it("keeps the real page number when an earlier page is missing from kordoc's pages", () => {
		expect(locateChunk(PAGED_DOC, "delta one", LAYOUT)).toMatchObject({ pageStart: 4, pageEnd: 4 });
	});

	it("reports no page for a chunk on a line no placed page covers (the continued-table page)", () => {
		const location = locateChunk(PAGED_DOC, "charlie one", LAYOUT);
		expect(location).toEqual({ lineStart: 7, lineEnd: 7 });
	});

	it("reports no page when only one end of the chunk lands on a placed page", () => {
		const location = locateChunk(PAGED_DOC, "bravo two\ncharlie one", LAYOUT);
		expect(location).toEqual({ lineStart: 5, lineEnd: 7 });
	});

	it("never reports an exact page for section-mode pages", () => {
		expect(locateChunk(PAGED_DOC, "bravo one", { ...LAYOUT, mode: "section" })).toEqual({ lineStart: 4, lineEnd: 4 });
	});

	it("reports no page, and no line, for a chunk that matches in more than one place", () => {
		expect(
			locateChunk("same\n\nsame\n", "same", { mode: "layout", spans: [{ page: 1, lineStart: 1, lineEnd: 3 }] }),
		).toBeUndefined();
	});

	it("leaves a document without pages exactly as before", () => {
		expect(locateChunk(PAGED_DOC, "bravo one")).toEqual({ lineStart: 4, lineEnd: 4 });
	});
});

describe("page rendering", () => {
	it("renders one page, a page range, and the page after the lines", () => {
		expect(describeLocation({ lineStart: 4, lineEnd: 5, pageStart: 2, pageEnd: 2, section: "S" })).toBe(
			'lines 4-5, page 2, section "S"',
		);
		expect(describeLocation({ lineStart: 2, lineEnd: 4, pageStart: 1, pageEnd: 2 })).toBe("lines 2-4, pages 1-2");
		expect(describeLocation({ pageStart: 3 })).toBe("page 3");
	});

	it("annotates a retrieval result with the measured page", () => {
		expect(locationSuffix({ lineNumber: 4, lineEnd: 5, pageStart: 2, pageEnd: 3 })).toBe(" (lines 4-5, pages 2-3)");
		expect(locationSuffix({ pageStart: "2" })).toBe("");
	});
});

function makeRng(seed: number): () => number {
	let state = seed >>> 0;
	return () => {
		state = (state * 1_664_525 + 1_013_904_223) >>> 0;
		return state / 0x1_0000_0000;
	};
}

function buildCorpusDoc(seed: number): string {
	const rng = makeRng(seed);
	const lines: string[] = [];
	const total = 40 + Math.floor(rng() * 40);
	for (let i = 0; i < total; i++) {
		const roll = rng();
		if (roll < 0.12) lines.push(`## 섹션 ${i}`);
		else if (roll < 0.2) lines.push(`제${(i % 9) + 1}조(의무 ${i})`);
		else if (roll < 0.32) lines.push("");
		else if (roll < 0.4) lines.push(`  중복 본문 ${i % 5}  `);
		else lines.push(`  본문 ${i}: 금액 ${i * 7} 원  `);
	}
	return lines.join("\n");
}

describe("chunk location index matches the pre-index scan", () => {
	it("returns identical locations for every chunk start and length across a generated corpus", () => {
		for (let seed = 1; seed <= 40; seed++) {
			const doc = buildCorpusDoc(seed);
			const index = buildChunkLocationIndex(doc);
			const rawLines = doc.split("\n");
			for (let start = 0; start < rawLines.length; start++) {
				for (const length of [1, 2, 3]) {
					const chunk = rawLines.slice(start, start + length).join("\n");
					expect(locateChunkInIndex(index, chunk)).toEqual(refLocateChunk(doc, chunk));
				}
			}
		}
	});

	it("matches the scan when layout pages are attached", () => {
		const doc = buildCorpusDoc(7);
		const lineCount = doc.split("\n").length;
		const spans = [] as { page: number; lineStart: number; lineEnd: number }[];
		for (let page = 1, at = 1; at <= lineCount; page++, at += 7) {
			spans.push({ page, lineStart: at, lineEnd: Math.min(lineCount, at + 6) });
		}
		const pages: ParsedPages = { mode: "layout", pageCount: spans.length, spans };
		const index = buildChunkLocationIndex(doc);
		const rawLines = doc.split("\n");
		for (let start = 0; start < rawLines.length; start++) {
			const chunk = rawLines.slice(start, start + 2).join("\n");
			expect(locateChunkInIndex(index, chunk, pages)).toEqual(refLocateChunk(doc, chunk, pages));
		}
	});

	it("keeps the public locateChunk equal to the scan for absent, empty, and ambiguous chunks", () => {
		const doc = buildCorpusDoc(11);
		for (const chunk of ["없는 본문 999999", " \n\n", "중복 본문 2", "## 섹션 0"]) {
			expect(locateChunk(doc, chunk)).toEqual(refLocateChunk(doc, chunk));
		}
	});
});

describe("chunk location index edge positions", () => {
	const doc = ["머리말", "", "# 제목 A", "본문 a", "", "## 제목 B", "본문 b", "제3조(범위)", "본문 c"].join("\n");

	it("labels a chunk between headings with the nearer preceding heading", () => {
		expect(locateChunk(doc, "본문 b")).toEqual({ lineStart: 7, lineEnd: 7, section: "제목 B" });
	});

	it("labels a chunk on the heading line with that heading", () => {
		expect(locateChunk(doc, "## 제목 B")).toEqual({ lineStart: 6, lineEnd: 6, section: "제목 B" });
	});

	it("omits the section for a chunk before any heading", () => {
		expect(locateChunk(doc, "머리말")).toEqual({ lineStart: 1, lineEnd: 1 });
	});

	it("prefers the article line over an earlier markdown heading", () => {
		expect(locateChunk(doc, "본문 c")).toEqual({ lineStart: 9, lineEnd: 9, section: "제3조(범위)" });
	});

	it("returns nothing for a chunk that is not in the document", () => {
		expect(locateChunk(doc, "본문 z")).toBeUndefined();
	});
});

it("locates a split row only under the nearest adjacent table header", () => {
	const first = "| A |\n| --- |";
	const second = "| B |\n| --- |";
	const index = buildChunkLocationIndex([first, "| x |", second, "| y |", "| z |"].join("\n"));
	expect(locateChunkInIndex(index, `${second}\n| z |`)).toEqual({ lineStart: 7, lineEnd: 7 });
	expect(locateChunkInIndex(index, `${first}\n| z |`)).toBeUndefined();
});
