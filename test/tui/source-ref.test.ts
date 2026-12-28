import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it } from "vitest";
import type { DatasourceCatalogEntry } from "../../src/retrieval/selection.ts";
import { describeLocations, describeSource, excerptText } from "../../src/tui/source-ref.ts";

const datasource = (datasourceId: string, name = datasourceId): DatasourceCatalogEntry => ({
	datasourceId,
	name,
	type: "chat",
	description: "",
	tags: [],
	capabilities: [],
	status: "active",
	sourceScopes: [`/${datasourceId}/work`],
});
const catalog = [datasource("slack"), datasource("team-notes", "회의록")];
const temporary: string[] = [];

afterEach(() => {
	for (const path of temporary.splice(0)) rmSync(path, { recursive: true, force: true });
});

function folder(): string {
	const path = mkdtempSync(join(tmpdir(), "autorag-source-ref-"));
	temporary.push(path);
	return path;
}

describe("describeSource", () => {
	it("treats a configured datasource path as a datasource without a URL", () => {
		const ref = describeSource("/slack/work/chunks/482", catalog, [], "/work");
		expect(ref.kind).toBe("datasource");
		expect(ref.url).toBeUndefined();
		expect(ref.detail).toContain("482");
	});

	it("shows the configured name of a datasource", () => {
		expect(describeSource("/team-notes/a/chunks/1", catalog, [], "/work").title).toBe("회의록");
	});

	it("treats past chats as a chat without a URL, even with no datasource configured", () => {
		const ref = describeSource("/past_chats/sessions/dazzi:1", [], [], "/work");
		expect(ref.kind).toBe("chat");
		expect(ref.url).toBeUndefined();
	});

	it("never links a session search reference", () => {
		const ref = describeSource("grep:codex:1:L20", catalog, [], "/work");
		expect(ref.kind).toBe("datasource");
		expect(ref.url).toBeUndefined();
	});

	it("round-trips Korean and spaced file names through the URL", () => {
		const path = resolve("/data/계약 서류/[최종] 100% #1.pdf");
		const ref = describeSource(path, catalog, [], "/work");
		expect(ref.kind).toBe("file");
		expect(ref.title).toBe("[최종] 100% #1.pdf");
		expect(fileURLToPath(ref.url ?? "")).toBe(path);
	});

	it("keeps the bytes of a decomposed file name in the URL and composes the title", () => {
		const path = resolve("/data", "이력서.pdf".normalize("NFD"));
		const ref = describeSource(path, catalog, [], "/work");
		expect(fileURLToPath(ref.url ?? "")).toBe(path);
		expect(ref.title).toBe("이력서.pdf".normalize("NFC"));
	});

	it("resolves a relative file in the folder that holds it", () => {
		const first = folder();
		const second = folder();
		mkdirSync(join(second, "계약"));
		writeFileSync(join(second, "계약", "lease.md"), "x");
		const folders = [
			{ path: first, available: true },
			{ path: second, available: true },
		];
		const ref = describeSource("계약/lease.md", catalog, folders, "/work");
		expect(fileURLToPath(ref.url ?? "")).toBe(join(second, "계약", "lease.md"));
		expect(ref.detail).toBe("계약");
	});

	it("falls back to the working directory for a relative file no folder holds", () => {
		const ref = describeSource("gone.md", catalog, [], resolve("/work"));
		expect(fileURLToPath(ref.url ?? "")).toBe(resolve("/work/gone.md"));
	});

	it("keeps web URLs and drops malformed ones", () => {
		expect(describeSource("https://example.com/a?b=1", catalog, [], "/work")).toMatchObject({
			kind: "web",
			url: "https://example.com/a?b=1",
		});
		expect(describeSource("https://", catalog, [], "/work").url).toBeUndefined();
	});

	it("keeps control characters out of titles and details", () => {
		const ref = describeSource("/data/a\u001b[31m\nb.txt", catalog, [], "/work");
		expect(ref.title).not.toMatch(/[\u0000-\u001f]/u);
	});
});

describe("describeLocations", () => {
	it("reports lines, pages, seconds and section", () => {
		expect(describeLocations([{ lineStart: 12, lineEnd: 18, section: "계약 · 해지", excerpt: "" }])).toMatch(
			/^계약 · 해지 · .*12-18$/u,
		);
		expect(describeLocations([{ lineStart: 7, lineEnd: 7, excerpt: "" }])).toMatch(/\b7$/u);
		expect(describeLocations([{ pageStart: 2, pageEnd: 4, excerpt: "" }])).toMatch(/2-4$/u);
		expect(describeLocations([{ startSec: 65, endSec: 90, excerpt: "" }])).toMatch(/1:05-1:30$/u);
	});

	it("lists each distinct range once and counts the rest", () => {
		const line = (lineStart: number) => ({ lineStart, lineEnd: lineStart + 1, excerpt: "" });
		expect(describeLocations([line(1), line(1), line(5)])).toMatch(/1-2, 5-6$/u);
		expect(describeLocations([line(1), line(10), line(20), line(30), line(40)])).toMatch(/1-2, 10-11, 20-21, \+2$/u);
	});

	it("is empty when nothing is known", () => {
		expect(describeLocations([])).toBe("");
		expect(describeLocations([{ excerpt: "text" }])).toBe("");
	});
});

describe("excerptText", () => {
	it("leaves out the index path that starts a passage", () => {
		const source = "/work/docs/계약/용역 계약.md";
		const staged = "files/docs/계약/용역 계약.md.md\n# 제목\n\n본문".normalize("NFD");
		expect(excerptText(staged, source)).toBe("제목\n본문");
		expect(excerptText(staged.replace(/\s+/gu, " "), source)).toBe("제목 본문");
		expect(excerptText("files/docs/계약/용역 계약.md.md", source)).toBe("");
	});

	it("keeps other text", () => {
		expect(excerptText("files/other.md.md is a path", "/work/docs/a.md")).toBe("files/other.md.md is a path");
	});

	it("keeps line breaks and drops leading heading marks", () => {
		expect(excerptText("## 용역 계약서\r\n\n금액:  32,000\n#tag C# 1", "/kakao/1")).toBe(
			"용역 계약서\n금액: 32,000\n#tag C# 1",
		);
	});

	it("draws no control or bidi character", () => {
		expect(excerptText("a\u202eb\u001b[31m\nc\u200bd", "/kakao/1")).not.toMatch(/[\u001b\u202e\u200b]/u);
		expect(describeSource("/data/invoice\u202efdp.exe", catalog, [], "/work").title).toBe("invoicefdp.exe");
	});
});
