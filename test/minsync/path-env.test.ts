import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { lookupMinSyncInPath } from "../../src/minsync/binary.ts";

const dirs: string[] = [];
afterEach(() => {
	for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

// Windows names the variable `Path`. Node's own process.env reads it case-insensitively, but a copy of it does not:
// a worker thread's process.env (where the app runs the librarian) has only `Path`, and `env.PATH` is undefined.
describe.skipIf(process.platform === "win32")("finding minsync on a PATH spelled Path", () => {
	it("finds the binary when the environment's only PATH key is Path", () => {
		const dir = mkdtempSync(join(tmpdir(), "autorag-path-case-"));
		dirs.push(dir);
		const binary = join(dir, "minsync");
		writeFileSync(binary, "#!/bin/sh\necho minsync 0.7.9\n");
		chmodSync(binary, 0o755);
		expect(lookupMinSyncInPath({ Path: dir })).toBe(binary);
	});
});
