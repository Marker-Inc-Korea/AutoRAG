import { type AutocompleteProvider, CombinedAutocompleteProvider } from "@earendil-works/pi-tui";
import { describe, expect, it, vi } from "vitest";
import { AUTORAG_COMMANDS, rankCommands, wrapCompletion } from "../../src/tui/completion.ts";

const PI_COMMANDS = ["settings", "model", "tree", "thinking", "session", "login", "new", "resume", "reload", "quit"];
const SKILLS = ["skill:sources-helper", "skill:hwp"];
const names = [...PI_COMMANDS, ...SKILLS, ...[...AUTORAG_COMMANDS].reverse()];

const base = new CombinedAutocompleteProvider(
	names.map((name) => ({
		name,
		description: name,
		...(name === "mode"
			? {
					getArgumentCompletions: (prefix: string) =>
						["auto", "local", "localized"]
							.filter((value) => value.startsWith(prefix.trim()))
							.map((value) => ({ value, label: value })),
				}
			: {}),
	})),
	"/nonexistent",
	null,
);

async function suggest(text: string, provider: AutocompleteProvider = base): Promise<string[] | undefined> {
	const result = await wrapCompletion(provider).getSuggestions([text], 0, text.length, {
		signal: new AbortController().signal,
	});
	return result?.items.map((item) => item.value);
}

const fixed = (values: readonly string[], prefix: string): AutocompleteProvider => ({
	triggerCharacters: ["@"],
	getSuggestions: async () => ({ items: values.map((value) => ({ value, label: value })), prefix }),
	applyCompletion: vi.fn((lines, cursorLine, cursorCol) => ({ lines, cursorLine, cursorCol })),
	shouldTriggerFileCompletion: vi.fn(() => false),
});

describe("completion", () => {
	it("drops the source tag pi puts before extension commands", async () => {
		const tagged: AutocompleteProvider = {
			...fixed([], "/"),
			getSuggestions: async () => ({
				items: [
					{ value: "status", label: "status", description: "[t] state" },
					{ value: "other", label: "other", description: "[u:npm:x] kept" },
				],
				prefix: "/",
			}),
		};
		const found = await wrapCompletion(tagged).getSuggestions(["/"], 0, 1, { signal: new AbortController().signal });
		expect(found?.items.map((item) => item.description)).toEqual(["state", "[u:npm:x] kept"]);
	});

	it("lists AutoRAG commands, then chat and model commands, then the rest for a bare slash", async () => {
		const listed = await suggest("/");
		expect(AUTORAG_COMMANDS.slice(0, 3)).toEqual(["sources", "find", "status"]);
		expect(AUTORAG_COMMANDS).toContain("embedding");
		expect(listed?.slice(0, AUTORAG_COMMANDS.length + 4)).toEqual([
			...AUTORAG_COMMANDS,
			"new",
			"resume",
			"model",
			"login",
		]);
		expect([...(listed ?? [])].sort()).toEqual([...AUTORAG_COMMANDS, ...PI_COMMANDS].sort());
	});

	it("keeps aliases and pi's own project commands out of the list until they are typed", async () => {
		const provider = fixed(["bug", "changelog", "clear", "exit", "quit"], "/");
		expect(await suggest("/", provider)).toEqual(["quit"]);
		expect(await suggest("/c", fixed(["changelog", "clear"], "/c"))).toEqual(["changelog", "clear"]);
	});

	it("describes pi's commands without naming pi", async () => {
		const provider: AutocompleteProvider = {
			...fixed([], "/"),
			getSuggestions: async () => ({
				items: [
					{ value: "quit", label: "quit", description: "Quit pi" },
					{ value: "other", label: "other", description: "KEPT" },
				],
				prefix: "/",
			}),
		};
		const found = await wrapCompletion(provider).getSuggestions(["/"], 0, 1, {
			signal: new AbortController().signal,
		});
		const [quit, other] = found?.items ?? [];
		expect(quit?.description).not.toMatch(/\bpi\b/iu);
		expect(other?.description).toBe("KEPT");
	});

	it("shows skills only when the query starts with skill", async () => {
		expect((await suggest("/s"))?.some((name) => name.startsWith("skill:"))).toBe(false);
		expect(await suggest("/hwp")).toBeUndefined();
		expect(await suggest("/skill:hwp")).toContain("skill:hwp");
		expect([...((await suggest("/skill")) ?? [])].sort()).toEqual([...SKILLS].sort());
	});

	it("puts every command first once it is typed in full", async () => {
		for (const name of [...PI_COMMANDS, ...AUTORAG_COMMANDS]) expect((await suggest(`/${name}`))?.[0]).toBe(name);
	});

	it("prefers names that start with the query", () => {
		const items = ["reset-colors", "session", "status", "sources"].map((value) => ({ value, label: value }));
		expect(rankCommands(items, "s").map((item) => item.value)).toEqual([
			"sources",
			"status",
			"session",
			"reset-colors",
		]);
	});

	it("returns null for an exact argument so one Enter submits", async () => {
		expect(await suggest("/mode loc")).toEqual(["local", "localized"]);
		expect(await suggest("/mode local")).toBeUndefined();
		expect(await suggest("/mode local ")).toBeUndefined();
		expect(await suggest("/mode ")).toEqual(["auto", "local", "localized"]);
	});

	it("removes AutoRAG's own workspace from path suggestions", async () => {
		const paths = ["@.autorag/", "@docs/.autorag/mirror.md", '@"my docs/.autorag/a b.md"', "@docs/lease.md"];
		expect(await suggest("@", fixed(paths, "@"))).toEqual(["@docs/lease.md"]);
		expect(await suggest("@", fixed(["@.autorag/a.md"], "@"))).toBeUndefined();
		expect(await suggest("@", fixed(["@docs/x.autorag/a.md"], "@"))).toEqual(["@docs/x.autorag/a.md"]);
	});

	it("does not reorder or hide paths that start with a slash", async () => {
		const paths = ["/tmp/z", "/tmp/a"];
		expect(await suggest("/tmp/", fixed(paths, "/tmp/"))).toEqual(paths);
	});

	it("delegates completion and file triggers", () => {
		const inner = fixed([], "");
		const wrapped = wrapCompletion(inner);
		const item = { value: "a", label: "a" };
		expect(wrapped.applyCompletion(["x"], 0, 1, item, "x")).toEqual({ lines: ["x"], cursorLine: 0, cursorCol: 1 });
		expect(inner.applyCompletion).toHaveBeenCalledWith(["x"], 0, 1, item, "x");
		expect(wrapped.shouldTriggerFileCompletion?.(["x"], 0, 1)).toBe(false);
		expect(wrapped.triggerCharacters).toEqual(["@"]);
	});
});
