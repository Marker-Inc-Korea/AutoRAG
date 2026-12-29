import { type Component, Container, Spacer, Text } from "@earendil-works/pi-tui";
import { describe, expect, it, vi } from "vitest";
import { rowBelow } from "../../src/tui/layout.ts";

const rows = (...lines: string[]): Component => ({ render: () => lines, invalidate: () => undefined });

function screen(...below: Component[]) {
	const header = rows("HEADER");
	const root = new Container();
	const top = new Container();
	top.addChild(rows("ABOVE"));
	top.addChild(header);
	const chat = new Container();
	for (const component of below) chat.addChild(component);
	root.addChild(top);
	root.addChild(new Text("", 0, 0));
	root.addChild(chat);
	root.addChild(rows("EDITOR"));
	return { root, header };
}

describe("rowBelow", () => {
	it("finds the first drawn row after a component, across containers", () => {
		const first = screen(rows("QUESTION", "more"), rows("ANSWER"));
		expect(rowBelow(first.root, first.header, 80)).toBe("QUESTION");
		const spaced = screen(new Spacer(1), rows("NOTICE"));
		expect(rowBelow(spaced.root, spaced.header, 80)?.trim()).toBe("");
		const empty = screen(rows());
		expect(rowBelow(empty.root, empty.header, 80)).toBe("EDITOR");
	});

	it("does not draw the rest of the transcript", () => {
		const later = { render: vi.fn(() => ["LATER"]), invalidate: () => undefined };
		const { root, header } = screen(rows("QUESTION"), later);
		rowBelow(root, header, 80);
		expect(later.render).not.toHaveBeenCalled();
	});

	it("returns nothing when the component is not on screen or is last", () => {
		expect(rowBelow(screen().root, rows("OTHER"), 80)).toBeUndefined();
		const root = new Container();
		const last = rows("LAST");
		root.addChild(last);
		expect(rowBelow(root, last, 80)).toBeUndefined();
	});
});
