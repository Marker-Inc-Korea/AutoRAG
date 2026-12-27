import { describe, expect, it } from "vitest";
import { helpBody } from "../../src/tui/help-panel.ts";
import { overflowing, plain } from "./panel-harness.ts";

const key = (action: string) => (action === "app.tools.expand" ? "f9" : `key:${action}`);

describe("helpBody", () => {
	it("stays within the width", () => {
		for (const width of [10, 20, 40, 56, 96]) expect(overflowing(helpBody(width, key, plain), width)).toEqual([]);
	});

	it.each([24, 30, 36])("cuts no description at %i columns", (width) => {
		const words = (rows: readonly string[]) => rows.join(" ").split(/\s+/u).filter(Boolean);
		const short = () => "k";
		expect(words(helpBody(width, short, plain))).toEqual(words(helpBody(200, short, plain)));
	});

	it("shows remapped keys", () => {
		const text = helpBody(96, key, plain).join("\n");
		expect(text).toContain("f9");
		expect(text).toContain("key:app.interrupt");
		expect(text).not.toContain("ctrl+o");
	});

	it("leaves out a key that has no binding", () => {
		const bound = helpBody(96, key, plain);
		const unbound = helpBody(96, (action) => (action === "app.tools.expand" ? "" : key(action)), plain);
		expect(unbound).toHaveLength(bound.length - 1);
	});
});
