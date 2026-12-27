import type { AutocompleteItem, AutocompleteProvider } from "@earendil-works/pi-tui";

export const AUTORAG_COMMANDS: readonly string[] = ["sources", "status", "refresh", "mode", "permissions", "help"];

const COMMAND_ORDER: readonly string[] = [...AUTORAG_COMMANDS, "new", "resume", "model", "login"];
const SKILL_PREFIX = "skill:";
const WORKSPACE_PATH = /(?:^@?"?|[\\/])\.autorag(?:[\\/"]|$)/u;

function commandOrder(name: string): number {
	const position = COMMAND_ORDER.indexOf(name);
	return position === -1 ? COMMAND_ORDER.length : position;
}

function matchOrder(name: string, query: string): number {
	if (name === query) return 0;
	return name.startsWith(query) ? 1 : 2;
}

export function rankCommands(items: readonly AutocompleteItem[], query: string): AutocompleteItem[] {
	const typed = query.toLowerCase();
	return items
		.filter((item) => !item.value.startsWith(SKILL_PREFIX) || typed.startsWith("skill"))
		.sort((left, right) => {
			const byMatch = matchOrder(left.value.toLowerCase(), typed) - matchOrder(right.value.toLowerCase(), typed);
			return byMatch === 0 ? commandOrder(left.value) - commandOrder(right.value) : byMatch;
		});
}

function withoutInlineTag(item: AutocompleteItem): AutocompleteItem {
	return item.description === undefined ? item : { ...item, description: item.description.replace(/^\[t\] ?/u, "") };
}

function typedArgument(beforeCursor: string): string | undefined {
	return /^\/\S+\s+([\s\S]*)$/u.exec(beforeCursor)?.[1]?.trim();
}

export function wrapCompletion(inner: AutocompleteProvider): AutocompleteProvider {
	return {
		...(inner.triggerCharacters === undefined ? {} : { triggerCharacters: inner.triggerCharacters }),
		async getSuggestions(lines, cursorLine, cursorCol, options) {
			const found = await inner.getSuggestions(lines, cursorLine, cursorCol, options);
			if (found === null) return null;
			const beforeCursor = (lines[cursorLine] ?? "").slice(0, cursorCol).trimStart();
			const forced = options.force === true;
			if (!forced && found.prefix === beforeCursor && /^\/[^\s/]*$/u.test(beforeCursor)) {
				const commands = rankCommands(found.items, beforeCursor.slice(1)).map(withoutInlineTag);
				return commands.length === 0 ? null : { ...found, items: commands };
			}
			const argument = forced ? undefined : typedArgument(beforeCursor);
			if (argument !== undefined && found.items.some((item) => item.value === argument)) return null;
			const items = found.items.filter((item) => !WORKSPACE_PATH.test(item.value));
			return items.length === 0 ? null : { ...found, items };
		},
		applyCompletion: (lines, cursorLine, cursorCol, item, prefix) =>
			inner.applyCompletion(lines, cursorLine, cursorCol, item, prefix),
		shouldTriggerFileCompletion: (lines, cursorLine, cursorCol) =>
			inner.shouldTriggerFileCompletion?.(lines, cursorLine, cursorCol) ?? true,
	};
}
