import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const state = vi.hoisted(() => ({ denyFile: "" }));

vi.mock("node:fs", async (importOriginal) => {
	const actual = await importOriginal<typeof import("node:fs")>();
	return {
		...actual,
		openSync: ((path: Parameters<typeof actual.openSync>[0], ...rest: unknown[]) => {
			if (state.denyFile !== "" && typeof path === "string" && path === state.denyFile) {
				const error = new Error("permission denied") as NodeJS.ErrnoException;
				error.code = "EACCES";
				throw error;
			}
			return (actual.openSync as (...args: unknown[]) => number)(path, ...rest);
		}) as typeof actual.openSync,
	};
});

import { captureLocalSourceVersion, SourceVerifier } from "../../src/retrieval/source-provenance.ts";

let root: string;
let file: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-source-access-"));
	file = join(root, "secret.txt");
	writeFileSync(file, "secret");
	state.denyFile = "";
});

afterEach(() => {
	state.denyFile = "";
	rmSync(root, { recursive: true, force: true });
});

describe("local source provenance file access", () => {
	it("reports an OS read permission error as access denied without leaking an excerpt", () => {
		const stored = captureLocalSourceVersion(file);
		state.denyFile = file;

		expect(new SourceVerifier().verify(file, stored)).toMatchObject({
			status: "access-denied",
			reason: "permission-denied",
		});
	});
});
