import { extname } from "node:path";
import { IsolatedParseRunner } from "../../../parser/isolated.ts";

export const DRIVE_FOLDER = "application/vnd.google-apps.folder";
export const GOOGLE_DOC = "application/vnd.google-apps.document";
const XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";
const PPTX = "application/vnd.openxmlformats-officedocument.presentationml.presentation";
const DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document";

interface DriveFormat {
	readonly extension: string;
	readonly parser?: string;
	readonly exportMime?: string;
}

const formats: ReadonlyMap<string, DriveFormat> = new Map([
	[GOOGLE_DOC, { extension: ".md", exportMime: "text/markdown" }],
	["application/vnd.google-apps.spreadsheet", { extension: ".xlsx", exportMime: XLSX, parser: "spreadsheet" }],
	["application/vnd.google-apps.presentation", { extension: ".pptx", exportMime: PPTX, parser: "pptx" }],
	["application/pdf", { extension: ".pdf", parser: "kordoc" }],
	[DOCX, { extension: ".docx", parser: "kordoc" }],
	[XLSX, { extension: ".xlsx", parser: "spreadsheet" }],
	[PPTX, { extension: ".pptx", parser: "pptx" }],
	["text/plain", { extension: ".txt" }],
	["text/markdown", { extension: ".md" }],
	["text/csv", { extension: ".csv", parser: "csv" }],
]);

export function driveFormat(mime: string, name: string): DriveFormat | undefined {
	if (mime === "application/octet-stream") {
		const extension = extname(name).toLowerCase();
		return [...formats.values()].find((format) => !format.exportMime && format.extension === extension);
	}
	return formats.get(mime);
}

export function driveFileCollection(mime: unknown): string {
	return !mime || mime === GOOGLE_DOC ? "google-docs" : "drive-files";
}

export function createDriveParser() {
	return new IsolatedParseRunner({ parserOptions: {}, maxHeapMb: 512 });
}

export async function parseDriveBytes(
	format: DriveFormat,
	id: string,
	bytes: Uint8Array,
	signal?: AbortSignal,
	sharedRunner?: IsolatedParseRunner,
) {
	if (!format.parser) return new TextDecoder().decode(bytes);
	const runner = sharedRunner ?? createDriveParser();
	try {
		const result = await runner.parse(format.parser, { bytes, virtualPath: id + format.extension }, signal);
		return result.markdown;
	} finally {
		if (!sharedRunner) await runner.close();
	}
}
