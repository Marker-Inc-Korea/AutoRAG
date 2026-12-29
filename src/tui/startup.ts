import { statSync } from "node:fs";
import { GLYPH, oneLine } from "./style.ts";

function isDirectory(path: string): boolean {
	try {
		return statSync(path).isDirectory();
	} catch {
		return false;
	}
}

export function splitSearchPaths(paths: readonly string[]): {
	readonly available: string[];
	readonly missing: string[];
} {
	const available: string[] = [];
	const missing: string[] = [];
	for (const path of paths) (isDirectory(path) ? available : missing).push(path);
	return { available, missing };
}

export function rewriteExitLine(chunk: string, sessionId: string): string {
	const rows = chunk.split("\n");
	if (rows.length > 3 || rows.at(-1) !== "") return chunk;
	if (rows.at(-2)?.endsWith(` --session ${sessionId}`) !== true) return chunk;
	return [...rows.slice(0, -2), `autorag tui --resume ${sessionId}`, ""].join("\n");
}

export function terminalTitle(sessionName: string | undefined, cwdName: string, running: boolean): string {
	const subject = oneLine(sessionName ?? "") || oneLine(cwdName);
	return `${running ? `${GLYPH.busy} ` : ""}${subject} ${GLYPH.separator} AutoRAG`;
}
