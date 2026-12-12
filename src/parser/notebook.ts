import { ParseError } from "./errors.ts";
import { joinPages } from "./pages.ts";
import { decodeText, normalizeMarkdown } from "./text.ts";
import { type ParseInput, type ParseOutput, Parser } from "./types.ts";

export type NotebookCellType = "markdown" | "code" | "raw";

export interface NotebookCell {
	readonly index: number;
	readonly cellType: NotebookCellType;
	readonly source: string;
	readonly outputText: string;
}

const CELL_TYPES: ReadonlySet<string> = new Set<NotebookCellType>(["markdown", "code", "raw"]);
const MIN_NBFORMAT = 4;

export function parseNotebookJson(notebook: unknown): NotebookCell[] {
	const record = asRecord(notebook);
	if (record === undefined) throw new Error("notebook is not a JSON object");
	const nbformat = record.nbformat;
	if (typeof nbformat === "number" && nbformat < MIN_NBFORMAT) {
		throw new Error(`unsupported nbformat ${nbformat}; nbformat ${MIN_NBFORMAT} or newer is required`);
	}
	if (!Array.isArray(record.cells)) throw new Error("notebook has no cells array");
	return record.cells.map((cell, position) => parseCell(cell, position + 1));
}

export function renderNotebookCell(cell: NotebookCell): string {
	const source = cell.source.trim();
	if (cell.cellType !== "code") return source;
	const output = cell.outputText.trim();
	return [source.length > 0 ? fenced(source, "") : "", output.length > 0 ? fenced(output, "text") : ""]
		.filter((part) => part.length > 0)
		.join("\n\n");
}

export function notebookCellMarker(cell: NotebookCell): string {
	return `<!-- cell ${cell.index} ${cell.cellType} -->`;
}

export class NotebookParser extends Parser {
	readonly name = "notebook";
	readonly extensions = [".ipynb"] as const;

	async parse(input: ParseInput): Promise<ParseOutput> {
		let cells: NotebookCell[];
		try {
			cells = parseNotebookJson(JSON.parse(decodeText(input.bytes)));
		} catch (cause) {
			throw new ParseError(this.name, input.virtualPath, cause);
		}
		const pages = cells.flatMap((cell) => {
			const body = renderNotebookCell(cell);
			return body.length === 0 ? [] : [{ page: cell.index, markdown: `${notebookCellMarker(cell)}\n${body}` }];
		});
		const joined = joinPages(pages, "section", cells.length);
		return {
			markdown: normalizeMarkdown(joined.markdown),
			metadata: { parser: this.name, cellCount: cells.length },
			...(joined.pages === undefined ? {} : { pages: joined.pages }),
		};
	}
}

function parseCell(raw: unknown, index: number): NotebookCell {
	const cell = asRecord(raw);
	if (cell === undefined) throw new Error(`cell ${index} is not a JSON object`);
	const cellType = cell.cell_type;
	if (typeof cellType !== "string" || !CELL_TYPES.has(cellType)) {
		throw new Error(`cell ${index} has unsupported cell_type ${JSON.stringify(cellType)}`);
	}
	return {
		index,
		cellType: cellType as NotebookCellType,
		source: multiline(cell.source),
		outputText: cellType === "code" ? outputsText(cell.outputs) : "",
	};
}

function outputsText(outputs: unknown): string {
	if (!Array.isArray(outputs)) return "";
	return outputs
		.map(outputText)
		.map((text) => text.replace(/\s+$/u, ""))
		.filter((text) => text.length > 0)
		.join("\n");
}

function outputText(raw: unknown): string {
	const output = asRecord(raw);
	switch (output?.output_type) {
		case "stream":
			return multiline(output.text);
		case "execute_result":
		case "display_data":
			return multiline(asRecord(output.data)?.["text/plain"]);
		case "error":
			return [output.ename, output.evalue].filter((part) => typeof part === "string" && part.length > 0).join(": ");
		default:
			return "";
	}
}

function multiline(value: unknown): string {
	if (typeof value === "string") return value;
	if (Array.isArray(value)) return value.filter((line): line is string => typeof line === "string").join("");
	return "";
}

function fenced(text: string, language: string): string {
	const longestRun = Math.max(2, ...[...text.matchAll(/`+/gu)].map((match) => match[0].length));
	const fence = "`".repeat(longestRun + 1);
	return `${fence}${language}\n${text}\n${fence}`;
}

function asRecord(value: unknown): Record<string, unknown> | undefined {
	return typeof value === "object" && value !== null && !Array.isArray(value)
		? (value as Record<string, unknown>)
		: undefined;
}
