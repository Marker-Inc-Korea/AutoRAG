import { describe, expect, it } from "vitest";
import { createDirectoryExclusionMatcher } from "../../src/filesystem/path-exclusions.ts";
import { isSystemDirectoryName, isSystemDirectoryToSkip } from "../../src/filesystem/system-dirs.ts";

describe("system-dirs", () => {
	it("skips unambiguous OS, app, and game directories by name regardless of casing", () => {
		expect(isSystemDirectoryName("AppData")).toBe(true);
		expect(isSystemDirectoryName("Program Files")).toBe(true);
		expect(isSystemDirectoryName("Program Files (x86)")).toBe(true);
		expect(isSystemDirectoryName("ProgramData")).toBe(true);
		expect(isSystemDirectoryName("$RECYCLE.BIN")).toBe(true);
		expect(isSystemDirectoryName("System Volume Information")).toBe(true);
		expect(isSystemDirectoryName("SteamLibrary")).toBe(true);
		expect(isSystemDirectoryName("XboxGames")).toBe(true);
		expect(isSystemDirectoryName("Windows.old")).toBe(true);
		expect(isSystemDirectoryName("WinSxS")).toBe(true);
	});

	it("skips Windows drive-root system directories but keeps similarly named folders inside user directories", () => {
		expect(isSystemDirectoryToSkip("Windows", "C:\\Windows")).toBe(true);
		expect(isSystemDirectoryToSkip("Recovery", "D:\\Recovery")).toBe(true);
		expect(isSystemDirectoryToSkip("NVIDIA", "C:\\NVIDIA")).toBe(true);
		expect(isSystemDirectoryToSkip("Windows", "D:\\Work\\Windows")).toBe(false);
		expect(isSystemDirectoryToSkip("Recovery", "D:\\Work\\Recovery")).toBe(false);
	});

	it("skips POSIX root system directories and macOS user Library without skipping nested temp or user folders", () => {
		expect(isSystemDirectoryToSkip("System", "/System")).toBe(true);
		expect(isSystemDirectoryToSkip("Library", "/Library")).toBe(true);
		expect(isSystemDirectoryToSkip("Applications", "/Applications")).toBe(true);
		expect(isSystemDirectoryToSkip("var", "/var")).toBe(true);
		expect(isSystemDirectoryToSkip("Library", "/Users/alice/Library")).toBe(true);

		expect(isSystemDirectoryToSkip("Library", "/Users/alice/Documents/Library")).toBe(false);
		expect(isSystemDirectoryToSkip("Applications", "/Users/alice/Documents/Applications")).toBe(false);
		expect(isSystemDirectoryToSkip("tmp-work", "/var/folders/ab/cd/T/tmp-work")).toBe(false);
		expect(
			isSystemDirectoryToSkip("com~apple~CloudDocs", "/Users/alice/Library/Mobile Documents/com~apple~CloudDocs"),
		).toBe(false);
	});
});

describe("createDirectoryExclusionMatcher", () => {
	it("matches exact directories, subdirectories, and directory-wide globs without matching file globs", () => {
		const isExcluded = createDirectoryExclusionMatcher(
			["/root/private", "**/scratch/**", "**/*.draft.txt"],
			"darwin",
		);

		expect(isExcluded("/root/private")).toBe(true);
		expect(isExcluded("/root/private/nested")).toBe(true);
		expect(isExcluded("/root/private-notes")).toBe(false);
		expect(isExcluded("/root/app/scratch")).toBe(true);
		expect(isExcluded("/root/app/scratch/tmp")).toBe(true);
		expect(isExcluded("/root/app/my_scratch")).toBe(false);
		expect(isExcluded("/root/app/docs")).toBe(false);
	});

	it("handles Windows case-insensitive directory exclusions", () => {
		const isExcluded = createDirectoryExclusionMatcher(["D:\\Games", "**/Cache/**"], "win32");

		expect(isExcluded("d:\\games")).toBe(true);
		expect(isExcluded("D:\\GAMES\\Sub")).toBe(true);
		expect(isExcluded("D:\\Work\\cache")).toBe(true);
		expect(isExcluded("D:\\Work\\Documents")).toBe(false);
	});
});
