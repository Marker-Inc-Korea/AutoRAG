import { visibleWidth } from "@earendil-works/pi-tui";
import { ROUTE_MODE_CYCLE_KEY } from "../agent/route-mode.ts";
import { clip, type Paint, pad, wrap } from "./style.ts";

type HelpRow = readonly [label: string, description: string];

const LABEL_WIDTH = 20;
const INDENT = "  ";
const MIN_DESCRIPTION_WIDTH = 24;

const COMMANDS: readonly HelpRow[] = [
	["/sources [n]", "Open a source of an answer"],
	["/find <words>", "Find passages without the model"],
	["/status", "Model, folders, index"],
	["/refresh", "Update the index"],
	["/duplicates", "Identical and similar documents"],
	["/mode", "Choose the route"],
	["/permissions", "Read-only or full access"],
	["/embedding", "Start or stop the embedding server"],
	["/config", "Open the config file"],
	["/new  /resume", "Start or reopen a chat"],
	["/model  /login", "Choose or connect a model"],
];

export function helpBody(width: number, key: (action: string) => string, paint: Paint): string[] {
	const bound = (action: string): string => key(action).replace(/\bescape\b/gu, "esc");
	const keys: readonly HelpRow[] = [
		[bound("tui.input.submit"), "Ask, or correct a search"],
		[bound("app.message.followUp"), "Queue the next question"],
		[bound("app.interrupt"), "Stop the search"],
		[ROUTE_MODE_CYCLE_KEY, "Next route mode"],
		["shift+tab", "Read-only or full access"],
		[bound("app.tools.expand"), "Expand tool calls"],
		[bound("tui.input.newLine"), "New line"],
	];
	const shown = keys.filter(([label]) => label !== "");
	const column = Math.max(LABEL_WIDTH, ...shown.map(([label]) => visibleWidth(label) + 2));
	const room = width - INDENT.length - column;
	const rows = ([label, description]: HelpRow): string[] => {
		if (room >= MIN_DESCRIPTION_WIDTH)
			return [`${INDENT}${paint.fg("accent", pad(label, column))}${paint.fg("muted", description)}`];
		const described = wrap(description, width - 2 * INDENT.length);
		return [INDENT + paint.fg("accent", label), ...described.map((row) => INDENT + INDENT + paint.fg("muted", row))];
	};
	return [
		...wrap("Ask in plain language. Answers cite the files they used.", width),
		"",
		paint.bold("Commands"),
		...COMMANDS.flatMap(rows),
		"",
		paint.bold("Keys"),
		...shown.flatMap(rows),
	].map((line) => clip(line, width));
}
