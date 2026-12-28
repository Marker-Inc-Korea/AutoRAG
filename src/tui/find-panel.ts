import type { ExtensionContext } from "@earendil-works/pi-coding-agent";
import type { RetrievalResult } from "../retrieval/types.ts";
import type { CitedSourceItem, SourceLocation, TerminalHost } from "./contract.ts";
import { type PanelView, showPanel } from "./panel.ts";
import type { SourceRef } from "./source-ref.ts";
import { failureText, itemList, openSource } from "./sources-panel.ts";
import { joinDot, oneLine, wrap } from "./style.ts";

type FindHost = Pick<TerminalHost, "find" | "openTarget" | "previewSource">;

function location({ content, metadata }: RetrievalResult): SourceLocation {
	const { lineNumber, lineEnd, section } = metadata;
	return {
		excerpt: content,
		...(typeof lineNumber === "number" ? { lineStart: lineNumber } : {}),
		...(typeof lineEnd === "number" ? { lineEnd } : {}),
		...(typeof section === "string" ? { section } : {}),
	};
}

function bySource(results: readonly RetrievalResult[]): CitedSourceItem[] {
	const groups = new Map<string, { readonly source: string; readonly locations: SourceLocation[] }>();
	for (const result of results) {
		const key = result.source.normalize("NFC");
		const group = groups.get(key) ?? { source: result.source, locations: [] };
		group.locations.push(location(result));
		groups.set(key, group);
	}
	return [...groups.values()].map((group, index) => ({ number: index + 1, ...group }));
}

export async function showFindPanel(
	ctx: ExtensionContext,
	host: FindHost,
	refOf: (source: string) => SourceRef,
	query: string,
): Promise<void> {
	const closed = new AbortController();
	let items: readonly CitedSourceItem[] = [];
	let status = "Searching…";
	let problems: readonly string[] = [];
	let selected = 0;
	const load = (redraw: () => void): void => {
		host
			.find(query, closed.signal)
			.then((found) => {
				items = bySource(found.results);
				problems = found.problems;
				status = items.length === 0 ? "Nothing found." : "";
			})
			.catch((error: unknown) => {
				status = "The search failed.";
				problems = [failureText(error)];
			})
			.finally(redraw);
	};
	const view = (width: number): PanelView => {
		const paint = ctx.ui.theme;
		const list = itemList({ items, selected, numbered: false, refOf, width, paint });
		const notes = problems.flatMap((problem) => wrap(oneLine(problem), width)).map((row) => paint.fg("warning", row));
		return {
			title: joinDot(["Find", oneLine(query)], paint),
			body: [
				...(status === "" ? [] : [paint.fg("muted", status)]),
				...list,
				...(notes.length === 0 ? [] : ["", ...notes]),
			],
			focusRow: selected,
			hint: items.length === 0 ? "esc close" : "↑↓ choose · enter open · esc close",
		};
	};
	try {
		await showPanel(
			ctx,
			view,
			{
				up: () => {
					selected = Math.max(0, selected - 1);
				},
				down: () => {
					selected = Math.max(0, Math.min(items.length - 1, selected + 1));
				},
				enter: () => {
					const item = items[selected];
					if (item === undefined) return;
					openSource(item, refOf(item.source), host, ctx).catch((error: unknown) =>
						ctx.ui.notify(failureText(error), "warning"),
					);
				},
			},
			load,
		);
	} finally {
		closed.abort();
	}
}
