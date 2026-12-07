import { describe, expect, it } from "vitest";
import { factorCommonRoot } from "../../src/filesystem/common-root.ts";

describe("factorCommonRoot", () => {
	it("factors a shared POSIX directory prefix losslessly across multiple files", () => {
		const paths = [
			"/Users/alice/Documents/2026/q1/alpha.pdf",
			"/Users/alice/Documents/2026/q2/nested/beta.hwp",
			"/Users/alice/Documents/2026/summary.md",
		];
		const factored = factorCommonRoot(paths);
		expect(factored.commonRoot).toBe("/Users/alice/Documents/2026");
		expect(factored.relativePaths.get(paths[0]!)).toBe("q1/alpha.pdf");
		expect(factored.relativePaths.get(paths[1]!)).toBe("q2/nested/beta.hwp");
		expect(factored.relativePaths.get(paths[2]!)).toBe("summary.md");
		for (const full of paths) {
			expect(`${factored.commonRoot}/${factored.relativePaths.get(full)}`).toBe(full);
		}
	});

	it("returns undefined commonRoot for empty input or a single unique file", () => {
		expect(factorCommonRoot([]).commonRoot).toBeUndefined();
		const single = factorCommonRoot(["/Users/alice/Documents/only.pdf", "/Users/alice/Documents/only.pdf"]);
		expect(single.commonRoot).toBeUndefined();
		expect(single.relativePaths.get("/Users/alice/Documents/only.pdf")).toBe("/Users/alice/Documents/only.pdf");
	});

	it("skips factoring when files only share filesystem root or a single top-level directory", () => {
		const shallowRoot = factorCommonRoot(["/var/a.txt", "/etc/b.txt"]);
		expect(shallowRoot.commonRoot).toBeUndefined();
		expect(shallowRoot.relativePaths.get("/var/a.txt")).toBe("/var/a.txt");

		const singleSegment = factorCommonRoot(["/Users/alice/a.txt", "/Users/bob/b.txt"]);
		expect(singleSegment.commonRoot).toBeUndefined();
		expect(singleSegment.relativePaths.get("/Users/alice/a.txt")).toBe("/Users/alice/a.txt");
	});

	it("handles Windows drive-letter paths losslessly and rejects mismatched drives", () => {
		const winPaths = ["C:\\Users\\alice\\docs\\contracts\\a.pdf", "C:\\Users\\alice\\docs\\notes\\b.txt"];
		const factored = factorCommonRoot(winPaths);
		expect(factored.commonRoot).toBe("C:\\Users\\alice\\docs");
		expect(factored.relativePaths.get(winPaths[0]!)).toBe("contracts\\a.pdf");
		expect(factored.relativePaths.get(winPaths[1]!)).toBe("notes\\b.txt");
		for (const full of winPaths) {
			expect(`${factored.commonRoot}\\${factored.relativePaths.get(full)}`).toBe(full);
		}

		const mixedDrives = factorCommonRoot(["C:\\docs\\a.pdf", "D:\\docs\\b.pdf"]);
		expect(mixedDrives.commonRoot).toBeUndefined();
	});
});
