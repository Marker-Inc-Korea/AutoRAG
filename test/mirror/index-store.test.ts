import { describe, expect, it } from "vitest";
import type { MinSyncStageInspectReport } from "../../src/minsync/stage.ts";
import { mirrorIndexFromStage, mirrorStageKey } from "../../src/mirror/index-store.ts";

describe("mirrorIndexFromStage skip reasons", () => {
	it("keeps a needs-ocr skipped item in the index", () => {
		const source = {
			virtualPath: "/docs/scan.pdf",
			sourcePath: "/corpus/docs/scan.pdf",
			parserName: "kordoc",
			sourceMtimeNs: 1,
			sourceSizeBytes: 2,
		};
		const report: MinSyncStageInspectReport = {
			items: [],
			failed: [],
			skipped: [
				{
					key: mirrorStageKey(source.virtualPath),
					version: JSON.stringify(source),
					reason: "needs-ocr",
					fingerprint: "fp",
				},
			],
			known: [],
		};

		const index = mirrorIndexFromStage("/workspace", report);

		expect(index.entries).toEqual({});
		expect(index.skipped?.["/docs/scan.pdf"]).toEqual({
			...source,
			reason: "needs-ocr",
			parserFingerprint: "fp",
		});
	});
});
