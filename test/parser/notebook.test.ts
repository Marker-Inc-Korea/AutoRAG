import { describe, expect, it } from "vitest";
import { createDefaultParserRegistry } from "../../src/parser/defaults.ts";
import { NotebookParser, parseNotebookJson, renderNotebookCell } from "../../src/parser/notebook.ts";

const TABLE = "### 두 평가 비교\n| 지표 | 개발 | 봉인 |\n|---|---:|---:|\n| Macro F1 | 0.710 | 0.745 |";
const PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";

function fileNotebook(): unknown {
	return {
		nbformat: 4,
		nbformat_minor: 5,
		metadata: {},
		cells: [
			{ cell_type: "markdown", metadata: {}, source: ["# 실험\n", "\n", "목적"] },
			{ cell_type: "code", metadata: {}, source: [], outputs: [], execution_count: null },
			{ cell_type: "markdown", metadata: {}, source: TABLE.split(/(?<=\n)/u) },
			{
				cell_type: "code",
				metadata: {},
				execution_count: 1,
				source: ["print('RUN-OK')\n", "plot()"],
				outputs: [
					{ output_type: "stream", name: "stdout", text: ["RUN-", "OK\n"] },
					{
						output_type: "display_data",
						metadata: {},
						data: { "image/png": PNG, "text/plain": ["<Figure size 640x480>"] },
					},
					{ output_type: "execute_result", metadata: {}, execution_count: 1, data: { "text/plain": "42" } },
					{ output_type: "error", ename: "ValueError", evalue: "bad input", traceback: ["\u001b[0;31mTrace"] },
				],
			},
			{ cell_type: "raw", metadata: {}, source: "raw text" },
		],
	};
}

function contentsApiNotebook(): unknown {
	const notebook = structuredClone(fileNotebook()) as { cells: Record<string, unknown>[] };
	for (const cell of notebook.cells) {
		if (Array.isArray(cell.source)) cell.source = (cell.source as string[]).join("");
		for (const output of (cell.outputs as Record<string, unknown>[] | undefined) ?? []) {
			if (Array.isArray(output.text)) output.text = (output.text as string[]).join("");
			const data = output.data as Record<string, unknown> | undefined;
			if (data !== undefined && Array.isArray(data["text/plain"])) {
				data["text/plain"] = (data["text/plain"] as string[]).join("");
			}
		}
	}
	return notebook;
}

describe("parseNotebookJson", () => {
	it("joins string-array sources and outputs and counts empty cells from 1", () => {
		const cells = parseNotebookJson(fileNotebook());
		expect(cells.map((cell) => [cell.index, cell.cellType])).toEqual([
			[1, "markdown"],
			[2, "code"],
			[3, "markdown"],
			[4, "code"],
			[5, "raw"],
		]);
		expect(cells[0]?.source).toBe("# 실험\n\n목적");
		expect(cells[1]).toMatchObject({ source: "", outputText: "" });
		expect(cells[2]?.source).toBe(TABLE);
		expect(cells[3]?.source).toBe("print('RUN-OK')\nplot()");
	});

	it("keeps text outputs and errors and drops base64 images", () => {
		const outputText = parseNotebookJson(fileNotebook())[3]?.outputText ?? "";
		expect(outputText.split("\n")).toEqual(["RUN-OK", "<Figure size 640x480>", "42", "ValueError: bad input"]);
		expect(outputText).not.toContain(PNG);
	});

	it("reads a local file notebook and a Contents API notebook identically", () => {
		expect(parseNotebookJson(contentsApiNotebook())).toEqual(parseNotebookJson(fileNotebook()));
	});

	it("rejects malformed notebooks instead of returning no cells", () => {
		expect(() => parseNotebookJson(null)).toThrow();
		expect(() => parseNotebookJson({ nbformat: 4 })).toThrow();
		expect(() => parseNotebookJson({ nbformat: 3, worksheets: [] })).toThrow();
		expect(() => parseNotebookJson({ nbformat: 4, cells: [{ cell_type: "widget", source: "" }] })).toThrow();
	});

	it("renders code cells with their saved output and leaves empty cells empty", () => {
		const cells = parseNotebookJson(fileNotebook());
		expect(renderNotebookCell(cells[1] as (typeof cells)[number])).toBe("");
		const code = renderNotebookCell(cells[3] as (typeof cells)[number]);
		expect(code.indexOf("print('RUN-OK')")).toBeLessThan(code.indexOf("ValueError: bad input"));
	});
});

describe("NotebookParser", () => {
	it("is the default parser for .ipynb", () => {
		expect(createDefaultParserRegistry().getForVirtualPath("comparison/실험기록.IPYNB")?.name).toBe("notebook");
	});

	it("maps each non-empty cell to a section span numbered by its cell index", async () => {
		const bytes = new TextEncoder().encode(JSON.stringify(fileNotebook()));
		const output = await new NotebookParser().parse({ virtualPath: "nb/실험기록.ipynb", bytes });
		expect(output.metadata).toMatchObject({ parser: "notebook", cellCount: 5 });
		expect(output.pages?.mode).toBe("section");
		expect(output.pages?.pageCount).toBe(5);
		expect(output.pages?.spans.map((span) => span.page)).toEqual([1, 3, 4, 5]);
		const lines = output.markdown.split("\n");
		const tableSpan = output.pages?.spans.find((span) => span.page === 3);
		const tableLines = lines.slice((tableSpan?.lineStart ?? 1) - 1, tableSpan?.lineEnd);
		expect(tableLines[0]).toBe("<!-- cell 3 markdown -->");
		expect(tableLines).toContain("| Macro F1 | 0.710 | 0.745 |");
	});

	it("wraps invalid JSON in a ParseError naming the file", async () => {
		const bytes = new TextEncoder().encode("{not json");
		await expect(new NotebookParser().parse({ virtualPath: "nb/broken.ipynb", bytes })).rejects.toMatchObject({
			name: "ParseError",
			virtualPath: "nb/broken.ipynb",
		});
	});
});
