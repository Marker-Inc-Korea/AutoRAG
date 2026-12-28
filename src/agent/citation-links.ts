import { basename, isAbsolute } from "node:path";
import { pathToFileURL } from "node:url";
import type { ExtensionFactory } from "@earendil-works/pi-coding-agent";
import { answerMarkers } from "./citations.ts";
import { type EvidenceLedger, isRegularFile } from "./evidence-ledger.ts";

const MARKDOWN_SPECIALS = /[\\`*_{}[\]<>()#+\-.!|~]/gu;

export function openableTarget(source: string): string | undefined {
	if (/^https?:\/\//iu.test(source)) {
		try {
			return new URL(source).href;
		} catch {
			return undefined;
		}
	}
	return isAbsolute(source) ? pathToFileURL(source).href : undefined;
}

export function linkCitations(
	markdown: string,
	sourceOf: (id: string) => string | undefined,
	isFile: (path: string) => boolean,
): string {
	let out = "";
	let cursor = 0;
	for (const marker of answerMarkers(markdown, isFile)) {
		if (marker.kind === "number") continue;
		const labels =
			marker.kind === "file"
				? [{ label: basename(marker.path), source: marker.path }]
				: marker.ids.map((id) => ({ label: id, source: sourceOf(id) }));
		let linked = false;
		const parts = labels.map(({ label, source }) => {
			const target = source === undefined ? undefined : openableTarget(source);
			if (target === undefined) return label;
			linked = true;
			return `[${label.replace(MARKDOWN_SPECIALS, "\\$&")}](<${target}>)`;
		});
		if (!linked) continue;
		const raw = markdown.slice(marker.start, marker.end);
		const leading = raw.slice(0, raw.length - raw.trimStart().length);
		out += `${markdown.slice(cursor, marker.start)}${leading}[${parts.join(", ")}]`;
		cursor = marker.end;
	}
	return out + markdown.slice(cursor);
}

export function createCitationLinks(
	ledger: EvidenceLedger,
	options?: { readonly isAllowedLocalFile?: (path: string) => boolean },
): ExtensionFactory {
	return (pi) => {
		const fileCache = new Map<string, boolean>();
		pi.registerMarkdownTransformer((markdown, context) =>
			context.messageType !== "assistant"
				? markdown
				: linkCitations(
						markdown,
						(id) => ledger.lookup(id, { allowLocalFiles: false })[0]?.source,
						(path) => {
							if (!isAbsolute(path)) return false;
							let known = fileCache.get(path);
							if (known === undefined) {
								known = isRegularFile(path) && (options?.isAllowedLocalFile?.(path) ?? true);
								fileCache.set(path, known);
							}
							return known;
						},
					),
		);
	};
}
