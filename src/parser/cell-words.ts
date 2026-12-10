import { execFile } from "node:child_process";
import { promisify } from "node:util";

export interface PagePointBox {
	readonly x0: number;
	readonly y0: number;
	readonly x1: number;
	readonly y1: number;
}

export interface PageWord extends PagePointBox {
	readonly text: string;
}

export interface PageWords {
	readonly widthPt: number;
	readonly heightPt: number;
	readonly words: readonly PageWord[];
}

export type PageWordsDiagnostic = "pdftotext-unavailable" | "pdftotext-failed" | "no-text-layer";

export type PageWordsResult =
	| { readonly ok: true; readonly page: PageWords }
	| { readonly ok: false; readonly diagnostic: PageWordsDiagnostic; readonly detail?: string };

export type BboxCommand = (pdfPath: string, pageNumber: number) => Promise<string>;

const execFileAsync = promisify(execFile);

const ENTITIES: Readonly<Record<string, string>> = { lt: "<", gt: ">", quot: '"', apos: "'", amp: "&" };

const runPdftotextBbox: BboxCommand = async (pdfPath, pageNumber) => {
	const page = String(pageNumber);
	const { stdout } = await execFileAsync("pdftotext", ["-bbox", "-f", page, "-l", page, pdfPath, "-"], {
		maxBuffer: 32 * 1024 * 1024,
	});
	return stdout;
};

function attribute(tag: string, name: string): number {
	return Number(new RegExp(`\\b${name}="([^"]*)"`).exec(tag)?.[1]);
}

export function parseBboxXhtml(xhtml: string): PageWords | undefined {
	const pageTag = /<page\b[^>]*>/.exec(xhtml)?.[0];
	if (!pageTag) return undefined;
	const widthPt = attribute(pageTag, "width");
	const heightPt = attribute(pageTag, "height");
	if (!(widthPt > 0 && heightPt > 0)) return undefined;
	const words: PageWord[] = [];
	for (const match of xhtml.matchAll(/<word\b([^>]*)>([^<]*)<\/word>/g)) {
		const [, tag = "", raw = ""] = match;
		const text = raw.replace(/&(lt|gt|quot|apos|amp);/g, (_, name: string) => ENTITIES[name] ?? "").trim();
		const box = {
			x0: attribute(tag, "xMin"),
			y0: attribute(tag, "yMin"),
			x1: attribute(tag, "xMax"),
			y1: attribute(tag, "yMax"),
		};
		if (text && Object.values(box).every(Number.isFinite)) words.push({ text, ...box });
	}
	return { widthPt, heightPt, words };
}

export async function readPageWords(
	pdfPath: string,
	pageNumber: number,
	run: BboxCommand = runPdftotextBbox,
): Promise<PageWordsResult> {
	let xhtml: string;
	try {
		xhtml = await run(pdfPath, pageNumber);
	} catch (error) {
		const missing = (error as NodeJS.ErrnoException).code === "ENOENT";
		return {
			ok: false,
			diagnostic: missing ? "pdftotext-unavailable" : "pdftotext-failed",
			detail: error instanceof Error ? error.message : String(error),
		};
	}
	const page = parseBboxXhtml(xhtml);
	if (!page) return { ok: false, diagnostic: "pdftotext-failed", detail: "pdftotext -bbox printed no page element" };
	if (page.words.length === 0) return { ok: false, diagnostic: "no-text-layer" };
	return { ok: true, page };
}
