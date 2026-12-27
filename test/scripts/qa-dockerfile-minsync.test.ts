import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { MINSYNC_VERSION } from "../../src/minsync/installer.ts";

const DOCKERFILE = new URL("../../scripts/ci/qa.Dockerfile", import.meta.url);

describe("QA image MinSync pin", () => {
	it("installs the MinSync version AutoRAG installs", () => {
		const pinned = /^ARG MINSYNC_VERSION=(\S+)$/mu.exec(readFileSync(DOCKERFILE, "utf8"))?.[1];

		expect(pinned).toBe(MINSYNC_VERSION);
	});
});
