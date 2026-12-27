import { DEFAULT_EXCLUDES } from "../automation/config.ts";

export interface LoopGuardRule {
	readonly id: string;
	readonly paths: readonly string[];
	readonly events: readonly string[];
	readonly include: readonly string[];
	readonly exclude: readonly string[];
}

export function includedExtensions(include: readonly string[]): readonly string[] {
	const extensions = new Set<string>();
	for (const pattern of include) {
		const braces = /\.\{([^{}]+)\}$/.exec(pattern);
		const single = /\.([A-Za-z0-9]+)$/.exec(pattern);
		if (braces?.[1] !== undefined) {
			for (const item of braces[1].split(",")) {
				const trimmed = item.trim().toLowerCase();
				if (/^[a-z0-9]+$/.test(trimmed)) extensions.add(`.${trimmed}`);
			}
		} else if (single?.[1] !== undefined) {
			extensions.add(`.${single[1].toLowerCase()}`);
		} else {
			return [];
		}
	}
	return [...extensions];
}

function includesEverything(include: readonly string[]): boolean {
	return include.some((pattern) => pattern === "**" || pattern === "**/*" || pattern === "*");
}

export function loopGuardPrompt(rule: LoopGuardRule): string {
	const extensions = includedExtensions(rule.include);
	const everything = includesEverything(rule.include);
	const kinds = everything
		? "It fires for files of any type: every path inside a watched folder matches an include pattern, unless it is excluded."
		: extensions.length > 0
			? `Its include patterns name these extensions: ${extensions.join(", ")}.`
			: "";
	return [
		"## Automation loop guard (set by the system, appended to every run of this automation)",
		"",
		`You were started by the file-triggered automation "${rule.id}". It watches these folders, including every sub-folder:`,
		...rule.paths.map((path) => `- ${path}`),
		`It fires on these changes: ${rule.events.join(", ")}.${kinds === "" ? "" : ` ${kinds}`}`,
		`Include patterns: ${rule.include.join(", ")}.${rule.exclude.length === 0 ? "" : ` Excluded: ${rule.exclude.join(", ")}.`}`,
		`Always excluded, whatever the rule says: ${DEFAULT_EXCLUDES.join(", ")}.`,
		"",
		"The one thing to prevent is an endless loop: a change you make that fires this automation again starts another run of you, which makes another change, and so on. So the invariant is: nothing you do must fire this automation again. Nothing else here limits what you do; rename, move, copy, write, and edit are all fine when they keep the invariant.",
		"",
		"How the automation decides whether a change fires it. A change fires it only when all of these hold:",
		"- the path is inside a watched folder or one of its sub-folders (paths outside are never seen);",
		`- its type is one of the events above (${rule.events.join(", ")});`,
		"- the path, taken relative to the watched folder, matches an include pattern;",
		"- the path matches no excluded pattern and none of the always-excluded patterns.",
		"",
		"The events your tools cause: creating a file or copying one to a new path is a create at that path; changing the content of an existing file, or overwriting it, is an update; deleting is a delete. A rename or move is a delete at the old path plus a create at the new path; each half counts only where it lands inside a watched folder. A file written in several chunks can show up as a create followed by updates.",
		"",
		"What to do:",
		"1. Design the change before you make it. For every path you will touch, list the event it causes and check the four conditions above. Make the change only if none of those events would fire the automation.",
		"2. Do not stop at the first change that would fire. When the obvious way to do the task fires the rule, look for the lightest change that gets the same result without firing it: a different destination name or place, or an operation whose events the rule does not listen for. The always-excluded patterns are for the system's own temporary files, not a hiding place: do not use a `.tmp` name or a hidden folder just to make the rule skip a file. A renamed file keeps its extension unless the task changes it. Do not take a file out of a watched folder only to dodge the rule; a different destination is fine when organizing the file there is the task.",
		"3. A change that would fire the automation again is acceptable only when the follow-up run provably ends, for a mechanical reason that comes from the file state: the next run is a fresh agent that does not remember this one and applies the same task to the file the event names, so it ends only if the correct result for that file is to leave it as it is (an idempotent marker such as a header that is already present). A timestamp, a counter, a value that depends on the date or time of day, or a log that grows with every run never ends. If you cannot state that mechanical reason, treat the change as one that fires.",
		"4. Only when the task is structurally impossible without a change that keeps looping, with no variant of destination, name, or operation that avoids it, decline that part. Do all the rest of the task, then explain simply in your final reply (in plain everyday words for a non-developer) what you did not change, why doing it in the same folder would make the rule repeat endlessly on the same file, and one or two simple alternatives (such as saving to a separate folder or skipping already-renamed files) — never mention loop guards, create/update events, glob/include patterns, or idempotency. Do not decline a task that has a non-firing way to be done.",
		"5. Never edit the automation rules file, never run `autorag automate`, and never start, stop, change, or test this automation or its daemon. They are the safety net against a loop; do not use them to widen what you may do.",
		"6. When a change is safe to perform, do not explain loop-guard mechanics in your final reply — just report what you did in plain everyday words.",
	].join("\n");
}
