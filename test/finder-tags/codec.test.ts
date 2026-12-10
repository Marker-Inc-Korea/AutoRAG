import { describe, expect, it } from "vitest";
import {
	buildTagPredicate,
	escapeSpotlightLiteral,
	isValidTagName,
	mergeFinderTags,
	parseFinderTag,
} from "../../src/finder-tags/codec.ts";

describe("Finder tag names", () => {
	it.each(["", " \t", "A\rB", "A\nB", "A\0B", "😀".repeat(256), null])("rejects invalid name %#", (name) => {
		expect(isValidTagName(name)).toBe(false);
	});

	it.each(["😀".repeat(255), " 법무 검토 ", 'a/b\\c"*'])("accepts valid name %#", (name) => {
		expect(isValidTagName(name)).toBe(true);
		expect(parseFinderTag(name)).toEqual({ name, color: null });
	});

	it.each([0, 1, 2, 3, 4, 5, 6, 7])("reads suffix %i", (color) => {
		expect(parseFinderTag(`이사\n${color}`)).toEqual({ name: "이사", color });
	});

	it.each(["A\n8", "A\n12", "A\n1\n", "\n0"])("rejects malformed stored tag %#", (raw) => {
		expect(() => parseFinderTag(raw)).toThrow(TypeError);
	});
});

describe("Spotlight predicates", () => {
	it("escapes each literal metacharacter even when adjacent", () => {
		expect(escapeSpotlightLiteral('a\\"*')).toBe('a\\\\\\"\\*');
		expect(buildTagPredicate(["zz1830*별"])).toBe('(kMDItemUserTags == "zz1830\\*별"c)');
	});

	it("groups any and all terms and compares case-insensitively", () => {
		const names = ["이사", "Move"];
		const any = '(kMDItemUserTags == "이사"c || kMDItemUserTags == "Move"c)';
		expect(buildTagPredicate(names)).toBe(any);
		expect(buildTagPredicate(names, "any")).toBe(any);
		expect(buildTagPredicate(names, "all")).toBe('(kMDItemUserTags == "이사"c && kMDItemUserTags == "Move"c)');
	});

	it("rejects empty or invalid searches", () => {
		expect(() => buildTagPredicate([])).toThrow(TypeError);
		expect(() => buildTagPredicate(["A", "B\n1"])).toThrow(TypeError);
	});
});

describe("Finder tag merge", () => {
	it("appends unique names to an empty attribute", () => {
		expect(mergeFinderTags([], ["Move", "move", "이사"])).toEqual({ tags: ["Move", "이사"], changed: true });
	});

	it("preserves original order, duplicates, spelling and colors", () => {
		const original = Object.freeze(["이사\n6", "Move\n0", "move"]);
		expect(mergeFinderTags(original, ["이사", "MOVE"])).toEqual({ tags: original, changed: false });
		expect(mergeFinderTags(original, ["이사", "New", "new"])).toEqual({ tags: [...original, "New"], changed: true });
	});

	it.each([undefined, null, "x", ["valid", 7], ["bad\n8"]].map((existing) => ({ existing })))(
		"rejects unreadable or corrupt attribute %#",
		({ existing }) => {
			expect(() => mergeFinderTags(existing, ["New"])).toThrow(TypeError);
		},
	);

	it.each([-1, 1.5, 8])("rejects invalid color %i", (color) => {
		expect(() => mergeFinderTags([], ["New"], color as 0)).toThrow(TypeError);
	});

	it("rejects empty or invalid additions", () => {
		expect(() => mergeFinderTags(["Old"], [])).toThrow(TypeError);
		expect(() => mergeFinderTags([], ["New", ""])).toThrow(TypeError);
	});
});
