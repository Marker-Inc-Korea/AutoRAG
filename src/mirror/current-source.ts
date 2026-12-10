import { readFile, stat } from "node:fs/promises";
import { extname } from "node:path";
import { PLAIN_TEXT_PARSER_NAME, PlainTextParser } from "../parser/plain-text.ts";
import { decodeText, normalizeMarkdown } from "../parser/text.ts";
import { redactSecrets, secretRedactionEnabled } from "../privacy/index.ts";

export type CurrentTextSource =
	| { readonly text: string; readonly mtimeMs: number }
	| { readonly text: undefined; readonly reason: "oversized" | "unreadable"; readonly error?: string };

export function mirrorsSourceText(parserName: string | undefined): boolean {
	return parserName === PLAIN_TEXT_PARSER_NAME;
}

const NS_PER_MS = 1_000_000;
const SOURCE_TEXT_EXTENSIONS = new Set<string>(new PlainTextParser().extensions);

export function isSourceTextPath(sourcePath: string): boolean {
	return SOURCE_TEXT_EXTENSIONS.has(extname(sourcePath).toLowerCase());
}

export async function readCurrentTextSource(sourcePath: string, maxBytes: number): Promise<CurrentTextSource> {
	try {
		const info = await stat(sourcePath, { bigint: true });
		if (info.size > BigInt(maxBytes)) return { text: undefined, reason: "oversized" };
		const normalized = normalizeMarkdown(decodeText(await readFile(sourcePath)));
		return {
			text: secretRedactionEnabled() ? redactSecrets(normalized) : normalized,
			mtimeMs: Math.floor(Number(info.mtimeNs) / NS_PER_MS),
		};
	} catch (error) {
		return { text: undefined, reason: "unreadable", error: error instanceof Error ? error.message : String(error) };
	}
}
