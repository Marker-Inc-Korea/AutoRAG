import { existsSync, statSync } from "node:fs";
import { homedir } from "node:os";

const PATH_START = /\/Users\/|~\/ ?/gu;
const MAX_PATH_CHARS = 400;

export interface CitedPath {
	readonly written: string;
	readonly resolved: string | undefined;
	readonly isFile: boolean;
	readonly missing: boolean;
	readonly malformed: boolean;
}

export function citedPaths(text: string): CitedPath[] {
	const out: CitedPath[] = [];
	for (const match of text.matchAll(PATH_START)) {
		const start = (match.index ?? 0) + match[0].length;
		const lineEnd = text.indexOf("\n", start);
		const tail = text.slice(start, Math.min(lineEnd < 0 ? text.length : lineEnd, start + MAX_PATH_CHARS));
		const base = match[0].startsWith("/Users/") ? "/Users/" : `${homedir()}/`;
		const malformed = match[0] === "~/ ";
		let resolvedTail: string | undefined;
		for (let length = tail.length; length > 0; length -= 1) {
			if (tail.endsWith(" ", length) && tail[length - 1] === " ") continue;
			if (existsSync(base + tail.slice(0, length))) {
				resolvedTail = tail.slice(0, length);
				break;
			}
		}
		if (resolvedTail === undefined) {
			out.push({ written: base + tail.split(/[`\s]/u)[0], resolved: undefined, isFile: false, missing: true, malformed });
			continue;
		}
		const absolute = base + resolvedTail;
		const isFile = statSync(absolute).isFile();
		const next = tail[resolvedTail.length];
		const deeper =
			!isFile &&
			next !== undefined &&
			(resolvedTail.endsWith("/") ? /[\p{L}\p{N}_\-.~]/u.test(next) : /[A-Za-z0-9_\-~]/u.test(next));
		out.push({ written: absolute, resolved: absolute, isFile, missing: deeper, malformed });
	}
	return out;
}

