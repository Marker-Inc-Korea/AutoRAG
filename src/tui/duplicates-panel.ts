import type { ExtensionContext } from "@earendil-works/pi-coding-agent";
import type { ScanDuplicateDocumentsDetails } from "../agent/dupey-tool.ts";
import type { DupeyScanFamily } from "../dupey/index.ts";
import type { TerminalHost } from "./contract.ts";
import { type PanelView, showPanel } from "./panel.ts";
import type { SourceRef } from "./source-ref.ts";
import { failureText, openSource } from "./sources-panel.ts";
import { clip, GLYPH, joinDot, oneLine } from "./style.ts";

type DuplicatesHost = Pick<TerminalHost, "duplicates" | "openTarget" | "previewSource">;

const RELATIONS: ReadonlyMap<string, string> = new Map([
	["exact", "Identical"],
	["near", "Similar"],
	["contains", "One contains the other"],
]);
const RELATION_ORDER = [...RELATIONS.keys()];

function rank({ relation }: DupeyScanFamily): number {
	const position = RELATION_ORDER.indexOf(relation);
	return position === -1 ? RELATION_ORDER.length : position;
}

function latestOf({ pick }: DupeyScanFamily): string | undefined {
	const ranked: unknown = pick?.ranked;
	const top: unknown = Array.isArray(ranked) ? ranked[0] : undefined;
	return typeof top === "object" && top !== null && "path" in top && typeof top.path === "string"
		? top.path
		: undefined;
}

function unreadCount(details: ScanDuplicateDocumentsDetails): number {
	return details.scans.reduce((count, scan) => count + scan.errors.length, 0);
}

export function showDuplicatesPanel(
	ctx: ExtensionContext,
	host: DuplicatesHost,
	refOf: (source: string) => SourceRef,
): Promise<void> {
	let families: readonly DupeyScanFamily[] = [];
	let status = "Comparing your documents…";
	let unread = 0;
	let selected = 0;
	const files = (): readonly string[] => families.flatMap((family) => family.files);
	const load = (redraw: () => void): void => {
		host
			.duplicates()
			.then((details) => {
				families = (details?.scans.flatMap((scan) => scan.families) ?? []).sort(
					(left, right) => rank(left) - rank(right),
				);
				unread = details === undefined ? 0 : unreadCount(details);
				if (details === undefined) status = "Duplicate checks are turned off in the config.";
				else status = families.length === 0 ? "No duplicates found." : "";
			})
			.catch((error: unknown) => {
				status = failureText(error);
			})
			.finally(redraw);
	};
	const view = (width: number): PanelView => {
		const paint = ctx.ui.theme;
		const body = status === "" ? [] : [clip(status, width)];
		let index = 0;
		let focusRow = 0;
		for (const family of families) {
			if (body.length > 0) body.push("");
			const relation = RELATIONS.get(family.relation) ?? oneLine(family.relation);
			body.push(joinDot([paint.bold(relation), paint.fg("muted", `${family.files.length} files`)], paint));
			const latest = latestOf(family);
			for (const file of family.files) {
				const chosen = index === selected;
				if (chosen) focusRow = body.length;
				const { title, detail = "" } = refOf(file);
				const mark = chosen ? paint.fg("accent", `${GLYPH.prompt} `) : "  ";
				const notes = [paint.fg("muted", detail), file === latest ? paint.fg("success", "latest") : ""];
				body.push(clip(mark + joinDot([title, ...(detail === "" ? notes.slice(1) : notes)], paint), width));
				index += 1;
			}
		}
		if (unread > 0)
			body.push("", paint.fg("warning", `${unread} ${unread === 1 ? "file" : "files"} could not be read.`));
		return {
			title: "Duplicates",
			body,
			focusRow,
			hint: index === 0 ? "esc close" : "↑↓ choose · enter open · esc close · nothing is deleted",
		};
	};
	return showPanel(
		ctx,
		view,
		{
			up: () => {
				selected = Math.max(0, selected - 1);
			},
			down: () => {
				selected = Math.max(0, Math.min(files().length - 1, selected + 1));
			},
			enter: () => {
				const source = files()[selected];
				if (source === undefined) return;
				openSource({ number: 0, source, locations: [] }, refOf(source), host, ctx).catch((error: unknown) =>
					ctx.ui.notify(failureText(error), "warning"),
				);
			},
		},
		load,
	);
}
