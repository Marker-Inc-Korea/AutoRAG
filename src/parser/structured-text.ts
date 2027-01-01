import { basename, extname } from "node:path";
import { decodeText, normalizeMarkdown } from "./text.ts";
import { type ParseInput, type ParseOutput, Parser } from "./types.ts";

const MAX_STRUCTURED_CHARS = 512_000;
const MAX_JSON_PRETTY_CHARS = 256_000;
const MAX_CELL_OUTPUT_CHARS = 8_000;

export const STRUCTURED_TEXT_EXTENSIONS = [".json", ".jsonl", ".yaml", ".yml", ".xml", ".log", ".vcf"] as const;

function boundText(text: string): string {
	if (text.length <= MAX_STRUCTURED_CHARS) return text;
	const omitted = text.length - MAX_STRUCTURED_CHARS;
	return `${text.slice(0, MAX_STRUCTURED_CHARS)}\n\n[truncated ${omitted} characters]`;
}

function formatJson(raw: string): string {
	if (raw.length <= MAX_JSON_PRETTY_CHARS) {
		try {
			// Use the original numeric token so pretty-printing cannot round IDs or decimals.
			const parsed = JSON.parse(raw, (_key, value, context?: { source?: string }) => {
				if (typeof value !== "number") return value;
				if (!context?.source || !("rawJSON" in JSON) || typeof JSON.rawJSON !== "function") {
					throw new Error("Lossless JSON formatting unavailable");
				}
				return JSON.rawJSON(context.source);
			});
			return JSON.stringify(parsed, null, 2);
		} catch {}
	}
	return boundText(raw);
}

function formatVcf(raw: string): string {
	const unfolded = raw
		.replace(/\r\n/gu, "\n")
		.replace(/\r/gu, "\n")
		.replace(/\n[ \t]/gu, "");
	const cards: string[] = [];
	let current: string[] | undefined;
	let name: string | undefined;

	for (const line of unfolded.split("\n")) {
		const upper = line.trim().toUpperCase();
		if (upper === "BEGIN:VCARD") {
			current = [];
			name = undefined;
			continue;
		}
		if (upper === "END:VCARD") {
			if (current !== undefined && (name !== undefined || current.length > 0)) {
				cards.push(`## ${name ?? "Contact"}\n${current.join("\n")}`);
			}
			current = undefined;
			continue;
		}
		if (current === undefined) continue;
		const colon = line.indexOf(":");
		if (colon <= 0) continue;
		const property = line.slice(0, colon).split(";")[0]?.trim() ?? "";
		const key = property.slice(property.lastIndexOf(".") + 1).toUpperCase();
		const value = line.slice(colon + 1).trim();
		if (value.length === 0) continue;
		if (key === "FN") name = value;
		else if (
			key === "EMAIL" ||
			key === "TEL" ||
			key === "ORG" ||
			key === "TITLE" ||
			key === "ADR" ||
			key === "NOTE"
		) {
			current.push(`- ${key}: ${value.replace(/\\n/giu, " ")}`);
		}
	}

	return cards.length > 0 ? `# Contacts\n\n${cards.join("\n\n")}` : boundText(raw);
}

export class StructuredTextParser extends Parser {
	readonly name = "structured-text";
	override readonly version = "2";
	readonly extensions = STRUCTURED_TEXT_EXTENSIONS;

	async parse(input: ParseInput): Promise<ParseOutput> {
		const raw = decodeText(input.bytes);
		const ext = extname(input.virtualPath).toLowerCase();
		const formatted = ext === ".json" ? formatJson(raw) : ext === ".vcf" ? formatVcf(raw) : boundText(raw);
		return {
			markdown: normalizeMarkdown(formatted),
			metadata: { parser: this.name, format: ext.replace(/^\./u, "") || "text" },
		};
	}
}

function joinSource(source: unknown): string {
	if (typeof source === "string") return source;
	if (Array.isArray(source)) return source.filter((line): line is string => typeof line === "string").join("");
	return "";
}

function extractCellOutputs(outputs: unknown): string {
	if (!Array.isArray(outputs)) return "";
	const chunks: string[] = [];
	for (const output of outputs) {
		if (typeof output !== "object" || output === null) continue;
		const record = output as Record<string, unknown>;
		if (record.output_type === "stream") {
			const text = joinSource(record.text).trim();
			if (text.length > 0) chunks.push(text);
		} else if (record.output_type === "execute_result" || record.output_type === "display_data") {
			const data = record.data as Record<string, unknown> | undefined;
			const plain = joinSource(data?.["text/plain"]).trim();
			if (plain.length > 0) chunks.push(plain);
		} else if (record.output_type === "error") {
			const ename = typeof record.ename === "string" ? record.ename : "Error";
			const evalue = typeof record.evalue === "string" ? record.evalue : "";
			chunks.push(`${ename}: ${evalue}`.trim());
		}
	}
	const combined = chunks.join("\n").trim();
	if (combined.length <= MAX_CELL_OUTPUT_CHARS) return combined;
	return `${combined.slice(0, MAX_CELL_OUTPUT_CHARS)}\n[output truncated]`;
}

export class IpynbParser extends Parser {
	readonly name = "ipynb";
	readonly extensions = [".ipynb"] as const;

	async parse(input: ParseInput): Promise<ParseOutput> {
		const raw = decodeText(input.bytes);
		let notebook: unknown;
		try {
			notebook = JSON.parse(raw);
		} catch {
			return {
				markdown: normalizeMarkdown(boundText(raw)),
				metadata: { parser: this.name, format: "ipynb" },
			};
		}
		if (
			typeof notebook !== "object" ||
			notebook === null ||
			!Array.isArray((notebook as { cells?: unknown }).cells)
		) {
			return {
				markdown: normalizeMarkdown(boundText(raw)),
				metadata: { parser: this.name, format: "ipynb" },
			};
		}
		const cells = (notebook as { cells: unknown[] }).cells;
		const lang =
			typeof (notebook as { metadata?: { kernelspec?: { language?: unknown } } }).metadata?.kernelspec?.language ===
			"string"
				? ((notebook as { metadata: { kernelspec: { language: string } } }).metadata.kernelspec.language ?? "")
				: "python";

		const sections: string[] = [`# ${basename(input.virtualPath)}`];
		let index = 0;
		for (const rawCell of cells) {
			if (typeof rawCell !== "object" || rawCell === null) continue;
			index += 1;
			const cell = rawCell as Record<string, unknown>;
			const text = joinSource(cell.source).trim();
			if (cell.cell_type === "markdown") {
				if (text.length > 0) sections.push(text);
				continue;
			}
			if (cell.cell_type === "code") {
				const parts: string[] = [];
				if (text.length > 0) parts.push(`\`\`\`${lang}\n${text}\n\`\`\``);
				const out = extractCellOutputs(cell.outputs);
				if (out.length > 0) parts.push(`Output (cell ${index}):\n\`\`\`\n${out}\n\`\`\``);
				if (parts.length > 0) sections.push(parts.join("\n\n"));
				continue;
			}
			if (text.length > 0) sections.push(text);
		}
		return {
			markdown: normalizeMarkdown(boundText(sections.join("\n\n"))),
			metadata: { parser: this.name, format: "ipynb", cellCount: index },
		};
	}
}
