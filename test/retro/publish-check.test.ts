import { describe, expect, it } from "vitest";
import { findPublishRisks, LOCAL_PATH_LABEL } from "../../src/retro/index.ts";

const labels = (text: string) => findPublishRisks(text).map((finding) => finding.label);

describe("findPublishRisks", () => {
	it("flags local paths, including the MinSync mirror prefix, with their line numbers", () => {
		const text = [
			"# 회고",
			"- 11/30 · files/Downloads/resume.pdf.md",
			"`/Users/me/notes/a.md`",
			"C:\\Users\\me\\a.txt",
		].join("\n");
		expect(findPublishRisks(text)).toEqual([
			{ label: LOCAL_PATH_LABEL, line: 2 },
			{ label: LOCAL_PATH_LABEL, line: 3 },
			{ label: LOCAL_PATH_LABEL, line: 4 },
		]);
	});

	it("flags Korean and universal personal data", () => {
		expect(labels("971201-1234567")).toEqual(["KR_RRN"]);
		expect(labels("010-1234-5678")).toEqual(["KR_PHONE"]);
		expect(labels("me@example.com")).toEqual(["EMAIL"]);
	});

	it("leaves times, dates, versions, and the word files alone", () => {
		expect(labels("14:23 회의, 2026-11-30, v2.18.0, files 폴더 정리")).toEqual([]);
	});
});
