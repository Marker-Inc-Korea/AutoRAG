import { createHash } from "node:crypto";
import { chmodSync, mkdtempSync, rmSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
	captureLocalSourceVersion,
	isLocalFileSourceVersion,
	isLocalSourceInScope,
	SourceVerifier,
} from "../../src/retrieval/source-provenance.ts";

let root: string;
let file: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-source-provenance-"));
	file = join(root, "fact.txt");
	writeFileSync(file, "alpha fact");
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

function sha256(content: string): string {
	return createHash("sha256").update(content).digest("hex");
}

describe("local source provenance", () => {
	it("captures a file version token and the SHA-256 of its bytes", () => {
		const captured = captureLocalSourceVersion(file);

		expect(captured).toMatchObject({ kind: "local-file", sha256: sha256("alpha fact") });
		expect(captured?.version).toContain(":");
		expect(isLocalFileSourceVersion(captured)).toBe(true);
		expect(isLocalFileSourceVersion({ kind: "local-file", version: "1:1", sha256: "short" })).toBe(false);
	});

	it("captures nothing for URLs and missing files", () => {
		expect(captureLocalSourceVersion("https://example.com/page")).toBeUndefined();
		expect(captureLocalSourceVersion(join(root, "missing.txt"))).toBeUndefined();
		expect(captureLocalSourceVersion(root)).toBeUndefined();
	});

	it("verifies an unchanged source and reports modified content", () => {
		const stored = captureLocalSourceVersion(file);

		expect(new SourceVerifier().verify(file, stored)).toMatchObject({
			status: "unchanged",
			currentSha256: stored?.sha256,
		});

		writeFileSync(file, "changed fact content");
		expect(new SourceVerifier().verify(file, stored)).toMatchObject({
			status: "modified",
			currentSha256: sha256("changed fact content"),
		});
	});

	it("reports a deleted source", () => {
		const stored = captureLocalSourceVersion(file);
		unlinkSync(file);

		expect(new SourceVerifier().verify(file, stored)).toMatchObject({ status: "deleted" });
	});

	it("reports access denied from search scope and exclusions before reading the file", () => {
		const stored = captureLocalSourceVersion(file);
		const outside = new SourceVerifier({ scope: { searchPaths: [join(root, "other")] } });
		const excluded = new SourceVerifier({ scope: { searchPaths: [root], excludePaths: [file] } });

		expect(outside.verify(file, stored)).toMatchObject({ status: "access-denied", reason: "outside-search-scope" });
		expect(excluded.verify(file, stored)).toMatchObject({ status: "access-denied", reason: "excluded" });
		expect(outside.reads).toBe(0);
		expect(excluded.reads).toBe(0);
	});

	it.skipIf(process.platform === "win32" || process.getuid?.() === 0)(
		"reports an unreadable file as access denied",
		() => {
			const stored = captureLocalSourceVersion(file);
			chmodSync(file, 0o000);
			try {
				expect(new SourceVerifier().verify(file, stored)).toMatchObject({
					status: "access-denied",
					reason: "permission-denied",
				});
			} finally {
				chmodSync(file, 0o644);
			}
		},
	);

	it("marks legacy local records without a recorded version as unverifiable", () => {
		const scoped = new SourceVerifier({ scope: { searchPaths: [root] } });

		expect(scoped.verify(file, undefined)).toMatchObject({ status: "unverifiable" });
		expect(scoped.verify("https://example.com/page", undefined)).toBeUndefined();
		expect(
			new SourceVerifier({ scope: { searchPaths: [join(root, "other")] } }).verify(file, undefined),
		).toBeUndefined();
	});

	it("reads a source cited several times once", () => {
		const stored = captureLocalSourceVersion(file);
		const verifier = new SourceVerifier();

		expect(verifier.verify(file, stored)?.status).toBe("unchanged");
		expect(verifier.verify(file, stored)?.status).toBe("unchanged");
		expect(verifier.reads).toBe(1);
	});

	it("checks whether a local source is inside the configured scope", () => {
		expect(isLocalSourceInScope(file, { searchPaths: [root] })).toBe(true);
		expect(isLocalSourceInScope(file, { searchPaths: [root], excludePaths: [file] })).toBe(false);
		expect(isLocalSourceInScope(file, { searchPaths: [join(root, "other")] })).toBe(false);
		expect(isLocalSourceInScope("https://example.com/page", { searchPaths: [root] })).toBe(false);
	});
});
