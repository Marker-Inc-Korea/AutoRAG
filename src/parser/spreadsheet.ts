import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, extname, join } from "node:path";
import type * as XLSXTypes from "xlsx";
import { ParseError } from "./errors.ts";

type XlsxModule = typeof import("xlsx");
let xlsxPromise: Promise<XlsxModule> | undefined;

function loadXlsx(): Promise<XlsxModule> {
	xlsxPromise ??= import("xlsx");
	return xlsxPromise;
}

function installedXlsxVersion(): string {
	try {
		const entry = createRequire(import.meta.url).resolve("xlsx");
		for (const candidate of [join(dirname(entry), "package.json"), join(dirname(dirname(entry)), "package.json")]) {
			try {
				const manifest = JSON.parse(readFileSync(candidate, "utf8")) as { name?: unknown; version?: unknown };
				if (manifest.name === "xlsx" && typeof manifest.version === "string") return manifest.version;
			} catch {}
		}
	} catch {}
	return "unknown";
}

const XLSX_VERSION = installedXlsxVersion();

import { type CellKind, classifyText, renderSheet, type SheetCell, type SheetGrid } from "./spreadsheet-render.ts";
import { normalizeMarkdown } from "./text.ts";
import { type ParseDiagnostic, type ParseInput, type ParseOutput, Parser } from "./types.ts";

export const SPREADSHEET_EXTENSIONS = [".xlsx", ".xlsm", ".xlsb", ".xls", ".ods"] as const;

const DEFAULT_MAX_ROWS_PER_SHEET = 100_000;
const ZIP_SIGNATURE = [0x50, 0x4b] as const;
const OLE_SIGNATURE = [0xd0, 0xcf, 0x11, 0xe0, 0xa1, 0xb1, 0x1a, 0xe1] as const;

export interface SpreadsheetParserOptions {
	readonly maxRowsPerSheet?: number;
}

export class SpreadsheetParser extends Parser {
	readonly name = "spreadsheet";
	readonly extensions = SPREADSHEET_EXTENSIONS;
	readonly version = `5+sheetjs-${XLSX_VERSION}`;
	readonly #maxRowsPerSheet: number;

	constructor(options: SpreadsheetParserOptions = {}) {
		super();
		this.#maxRowsPerSheet = options.maxRowsPerSheet ?? DEFAULT_MAX_ROWS_PER_SHEET;
	}

	async parse(input: ParseInput): Promise<ParseOutput> {
		const format = extname(input.virtualPath).slice(1).toLowerCase();
		const XLSX = await loadXlsx();
		let workbook: XLSXTypes.WorkBook;
		try {
			assertWorkbookSignature(format, input.bytes);
			workbook = XLSX.read(input.bytes, {
				type: "array",
				dense: true,
				cellFormula: true,
				cellNF: true,
				cellDates: false,
				cellHTML: false,
				sheetRows: this.#maxRowsPerSheet,
				raw: true,
			});
		} catch (cause) {
			throw new ParseError(this.name, input.virtualPath, cause);
		}
		const date1904 = workbook.Workbook?.WBProps?.date1904 === true;
		const diagnostics: ParseDiagnostic[] = [];
		const renderedSheets: string[] = [];
		for (let index = 0; index < workbook.SheetNames.length; index++) {
			const name = workbook.SheetNames[index] as string;
			const sheet = workbook.Sheets[name];
			const fullRef = sheet?.["!fullref"];
			if (fullRef !== undefined) {
				const full = XLSX.utils.decode_range(fullRef);
				const total = full.e.r - full.s.r + 1;
				if (total > this.#maxRowsPerSheet) {
					diagnostics.push({
						code: "parser-warning",
						severity: "warning",
						message: `sheet "${name}": indexed the first ${this.#maxRowsPerSheet} of ${total} rows`,
					});
				}
			}
			const grid = toGrid(name, sheet, workbook.Workbook?.Sheets?.[index]?.Hidden, date1904, XLSX.SSF);
			delete workbook.Sheets[name];
			renderedSheets.push(renderSheet(grid));
		}
		return {
			markdown: normalizeMarkdown(renderedSheets.join("\n\n")),
			metadata: { parser: this.name, format },
			...(diagnostics.length > 0 ? { diagnostics } : {}),
		};
	}
}

function assertWorkbookSignature(format: string, bytes: Uint8Array): void {
	if (startsWith(bytes, ZIP_SIGNATURE) || startsWith(bytes, OLE_SIGNATURE)) return;
	const head = new TextDecoder()
		.decode(bytes.subarray(0, 64))
		.replace(/^\uFEFF/, "")
		.trimStart();
	if (!head.startsWith("<")) {
		throw new Error(`not a ${format} workbook: neither a ZIP or OLE2 file nor HTML/XML markup`);
	}
}

function startsWith(bytes: Uint8Array, prefix: readonly number[]): boolean {
	return prefix.every((byte, index) => bytes[index] === byte);
}

function toGrid(
	name: string,
	sheet: XLSXTypes.WorkSheet | undefined,
	hidden: number | undefined,
	date1904: boolean,
	ssf: XlsxModule["SSF"],
): SheetGrid {
	const data = (sheet?.["!data"] ?? []) as readonly (readonly (XLSXTypes.CellObject | undefined)[] | undefined)[];
	return {
		name,
		hidden: hidden !== undefined && hidden !== 0,
		rows: data.map((row) => row?.map((cell) => (cell === undefined ? undefined : toCell(cell, date1904, ssf)))),
		merges: (sheet?.["!merges"] ?? []).map((merge) => ({
			top: merge.s.r,
			left: merge.s.c,
			bottom: merge.e.r,
			right: merge.e.c,
		})),
	};
}

function toCell(cell: XLSXTypes.CellObject, date1904: boolean, ssf: XlsxModule["SSF"]): SheetCell | undefined {
	const comment = (cell.c ?? [])
		.map((note) => note.t?.trim() ?? "")
		.filter((text) => text !== "")
		.join(" / ");
	const shown = displayed(cell, date1904, ssf);
	if (shown === undefined) return undefined;
	return comment === "" ? shown : { ...shown, comment };
}

function displayed(cell: XLSXTypes.CellObject, date1904: boolean, ssf: XlsxModule["SSF"]): SheetCell | undefined {
	if (cell.v === undefined || cell.v === null) {
		return cell.f === undefined ? undefined : { text: `=${cell.f}`, kind: "formula" };
	}
	switch (cell.t) {
		case "n":
			return typeof cell.v === "number" ? formatNumber(cell.v, cell.z, date1904, ssf) : textCell(String(cell.v));
		case "b":
			return { text: cell.v === true ? "TRUE" : "FALSE", kind: "boolean" };
		case "e":
			return { text: cell.w ?? "#ERROR", kind: "error" };
		case "d":
			return { text: cell.w ?? String(cell.v), kind: "date" };
		case "z":
			return undefined;
		default:
			return textCell(String(cell.v));
	}
}

function textCell(text: string): SheetCell | undefined {
	return text.trim() === "" ? undefined : { text, kind: classifyText(text) };
}

function formatNumber(
	value: number,
	format: XLSXTypes.NumberFormat | undefined,
	date1904: boolean,
	ssf: XlsxModule["SSF"],
): SheetCell {
	const plain = formatGeneral(value);
	const code = typeof format === "string" ? format : format === undefined ? "General" : ssf.get_table()[format];
	if (code === undefined || code === "General" || /\[DBNum\d\]/i.test(code)) return { text: plain, kind: "number" };
	const kind: CellKind = ssf.is_date(code) ? "date" : "number";
	let shown: string;
	try {
		shown = ssf.format(code, value, { date1904 }).trim();
	} catch {
		return { text: plain, kind };
	}
	if (shown === "") return { text: plain, kind };
	const revealRaw = kind === "number" && (hidesMagnitude(code) || hidesCleanDecimals(shown, value, plain, code));
	return { text: revealRaw ? `${shown} (${plain})` : shown, kind };
}

function formatGeneral(value: number): string {
	if (Number.isInteger(value)) return String(value);
	return String(Number(value.toPrecision(15)));
}

function stripFormatLiterals(code: string): string {
	return code
		.replace(/"[^"]*"/g, "")
		.replace(/\\./g, "")
		.replace(/\[[^\]]*\]/g, "");
}

function hidesMagnitude(code: string): boolean {
	return /[0#?],+(?![0#?,])/.test(stripFormatLiterals(code));
}

function hidesCleanDecimals(shown: string, value: number, plain: string, code: string): boolean {
	if (!Number.isFinite(value) || Number.isInteger(value)) return false;
	if (stripFormatLiterals(code).includes("%")) return false;
	const dot = plain.indexOf(".");
	if (dot < 0 || plain.includes("e") || plain.includes("E")) return false;
	const fracLen = plain.length - dot - 1;
	if (fracLen < 1 || fracLen > 4) return false;
	const trimmed = shown.trim();
	const negative = trimmed.startsWith("(") && trimmed.endsWith(")");
	const numericText = trimmed.replace(/[^0-9eE.+-]/g, "");
	if (numericText === "") return false;
	const parsed = Number(numericText);
	if (!Number.isFinite(parsed)) return false;
	const displayedValue = negative ? -Math.abs(parsed) : parsed;
	return Math.abs(displayedValue - value) > 1e-9;
}
