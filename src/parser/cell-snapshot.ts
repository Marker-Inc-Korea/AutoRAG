import { readFile } from "node:fs/promises";
import type { EvidenceRegion } from "../memory/memory.ts";
import { type CellAbstainReason, type LocatedCell, locateCell } from "./cell-locator.ts";
import type { CellProposalDiagnostic, CellProposalRequest, CellProposalResult } from "./cell-proposer.ts";
import type { PagePointBox, PageWords, PageWordsDiagnostic, PageWordsResult } from "./cell-words.ts";
import type { PageRenderer } from "./page-render.ts";

export interface RasterSize {
	readonly widthPx: number;
	readonly heightPx: number;
}

export interface CellSnapshotRequest {
	readonly pdfPath: string;
	readonly virtualPath: string;
	readonly pageNumber: number;
	readonly question: string;
}

export interface CellSnapshotTools {
	readonly readWords: (pdfPath: string, pageNumber: number) => Promise<PageWordsResult>;
	readonly renderer: PageRenderer;
	readonly propose: (request: CellProposalRequest) => Promise<CellProposalResult>;
}

export type CellSnapshotDiagnostic =
	| PageWordsDiagnostic
	| CellProposalDiagnostic
	| CellAbstainReason
	| "page-not-rendered"
	| "geometry-mismatch";

export interface CellSnapshot {
	readonly svg: string;
	readonly region: EvidenceRegion;
	readonly value: string;
	readonly rowLabel: string;
	readonly columnLabel: string;
}

export type CellSnapshotResult =
	| ({ readonly ok: true } & CellSnapshot)
	| { readonly ok: false; readonly diagnostic: CellSnapshotDiagnostic; readonly detail?: string };

const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const MAX_ASPECT_DRIFT = 0.02;
const CROP_MARGIN_PX = { top: 24, side: 14, bottom: 10 };
const CAPTION_HEIGHT_PX = 40;
const THEME = {
	canvas: "#F2EFFF",
	rule: "#DAD6F2",
	band: "#CFCBFF",
	text: "#171625",
	periodText: "#4C47D6",
	verified: "#10B981",
};

export function readPngSize(png: Uint8Array): RasterSize | undefined {
	if (png.length < 24 || PNG_SIGNATURE.some((byte, index) => png[index] !== byte)) return undefined;
	const header = new DataView(png.buffer, png.byteOffset, png.byteLength);
	return { widthPx: header.getUint32(16), heightPx: header.getUint32(20) };
}

export function displayedPageSize(
	page: PageWords,
	raster: RasterSize,
): { widthPt: number; heightPt: number } | undefined {
	const aspect = raster.widthPx / raster.heightPx;
	const upright = { widthPt: page.widthPt, heightPt: page.heightPt };
	const turned = { widthPt: page.heightPt, heightPt: page.widthPt };
	return [upright, turned].find((size) => Math.abs(size.widthPt / size.heightPt / aspect - 1) <= MAX_ASPECT_DRIFT);
}

function scaleBox(box: PagePointBox, scale: number): PagePointBox {
	return { x0: box.x0 * scale, y0: box.y0 * scale, x1: box.x1 * scale, y1: box.y1 * scale };
}

function escapeXml(text: string): string {
	return text.replace(/[&<>"]/g, (char) => `&#${char.charCodeAt(0)};`);
}

function rect(box: PagePointBox, paint: string): string {
	const [x, y, width, height] = [box.x0, box.y0, box.x1 - box.x0, box.y1 - box.y0].map((px) => px.toFixed(1));
	return `<rect x="${x}" y="${y}" width="${width}" height="${height}" ${paint}/>`;
}

export function renderCellSnapshotSvg(input: {
	readonly png: Uint8Array;
	readonly raster: RasterSize;
	readonly located: LocatedCell;
	readonly pxPerPt: number;
	readonly value: string;
	readonly source: string;
	readonly pageNumber: number;
}): string {
	const { raster, located, pxPerPt } = input;
	const table = scaleBox(located.table, pxPerPt);
	const crop = {
		x0: Math.max(0, table.x0 - CROP_MARGIN_PX.side),
		y0: Math.max(0, table.y0 - CROP_MARGIN_PX.top),
		x1: Math.min(raster.widthPx, table.x1 + CROP_MARGIN_PX.side),
		y1: Math.min(raster.heightPx, table.y1 + CROP_MARGIN_PX.bottom),
	};
	const [width, height] = [crop.x1 - crop.x0, crop.y1 - crop.y0].map((px) => px.toFixed(1));
	const fullHeight = (crop.y1 - crop.y0 + CAPTION_HEIGHT_PX).toFixed(1);
	const band = `fill="${THEME.band}" fill-opacity="0.28"`;
	const caption = `${located.columnLabel} · ${located.rowLabel} · ${input.value}`;
	const png = Buffer.from(input.png.buffer, input.png.byteOffset, input.png.byteLength).toString("base64");
	return [
		`<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${fullHeight}" viewBox="0 0 ${width} ${fullHeight}" role="img">`,
		`<title>${escapeXml(caption)}</title>`,
		`<desc>${escapeXml(`Cited table cell on page ${input.pageNumber} of ${input.source}. The view is cropped to the table; this file embeds the image of the whole page.`)}</desc>`,
		`<rect width="${width}" height="${fullHeight}" fill="${THEME.canvas}"/>`,
		`<svg width="${width}" height="${height}" viewBox="${crop.x0.toFixed(1)} ${crop.y0.toFixed(1)} ${width} ${height}">`,
		`<image href="data:image/png;base64,${png}" width="${raster.widthPx}" height="${raster.heightPx}"/>`,
		rect(scaleBox(located.row, pxPerPt), band),
		rect(scaleBox(located.column, pxPerPt), band),
		rect(
			scaleBox(located.cell, pxPerPt),
			`fill="${THEME.verified}" fill-opacity="0.14" stroke="${THEME.verified}" stroke-width="3"`,
		),
		"</svg>",
		`<line x1="0" y1="${height}" x2="${width}" y2="${height}" stroke="${THEME.rule}"/>`,
		`<text x="${CROP_MARGIN_PX.side}" y="${(crop.y1 - crop.y0 + 26).toFixed(1)}" font-family="system-ui, sans-serif" font-size="15" fill="${THEME.text}">`,
		`<tspan fill="${THEME.periodText}">${escapeXml(located.columnLabel)}</tspan> · ${escapeXml(located.rowLabel)} · <tspan font-weight="700">${escapeXml(input.value)}</tspan>`,
		"</text>",
		"</svg>",
		"",
	].join("\n");
}

export async function snapshotCitedCell(
	request: CellSnapshotRequest,
	tools: CellSnapshotTools,
): Promise<CellSnapshotResult> {
	const { pdfPath, virtualPath, pageNumber, question } = request;
	const words = await tools.readWords(pdfPath, pageNumber);
	if (!words.ok) return words;

	let png: Uint8Array | undefined;
	try {
		const bytes = await readFile(pdfPath);
		const pages = await tools.renderer.renderPages({
			virtualPath,
			sourcePath: pdfPath,
			bytes,
			pageNumbers: [pageNumber],
		});
		png = pages.find((page) => page.page === pageNumber)?.data;
	} catch (error) {
		return {
			ok: false,
			diagnostic: "page-not-rendered",
			detail: error instanceof Error ? error.message : String(error),
		};
	}
	if (!png) return { ok: false, diagnostic: "page-not-rendered" };
	const raster = readPngSize(png);
	const displayed = raster && displayedPageSize(words.page, raster);
	if (!raster || !displayed) return { ok: false, diagnostic: "geometry-mismatch" };

	const proposed = await tools.propose({ question, image: { data: png, mimeType: "image/png" } });
	if (!proposed.ok) return proposed;
	const located = locateCell(words.page, proposed.proposal, question);
	if (!located.found) return { ok: false, diagnostic: located.reason };

	const { cell } = located;
	const perMille = (pt: number, fullPt: number) => Math.round((pt / fullPt) * 1000);
	return {
		ok: true,
		svg: renderCellSnapshotSvg({
			png,
			raster,
			located,
			pxPerPt: raster.widthPx / displayed.widthPt,
			value: proposed.proposal.value,
			source: virtualPath,
			pageNumber,
		}),
		region: {
			page: pageNumber,
			kind: "table-cell",
			boxPerMille: [
				perMille(cell.x0, displayed.widthPt),
				perMille(cell.y0, displayed.heightPt),
				perMille(cell.x1, displayed.widthPt),
				perMille(cell.y1, displayed.heightPt),
			],
		},
		value: proposed.proposal.value,
		rowLabel: located.rowLabel,
		columnLabel: located.columnLabel,
	};
}
