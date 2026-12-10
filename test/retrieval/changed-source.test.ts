import { describe, expect, it } from "vitest";
import { changedSourceDiagnostic } from "../../src/retrieval/changed-source.ts";

describe("changedSourceDiagnostic", () => {
	it("is informational when every changed source was settled against the current file", () => {
		const diagnostic = changedSourceDiagnostic("hybrid", [
			{ virtualPath: "/docs/a.md", sourcePath: "/root/docs/a.md", outcome: "reread" },
			{ virtualPath: "/docs/b.md", sourcePath: "/root/docs/b.md", outcome: "removed" },
		]);

		expect(diagnostic.code).toBe("retrieval-source-changed");
		expect(diagnostic.severity).toBe("info");
		expect(diagnostic.source).toBe("hybrid");
	});

	it("warns when a changed source kept its indexed text", () => {
		const diagnostic = changedSourceDiagnostic("hybrid", [
			{ virtualPath: "/docs/a.pdf", sourcePath: "/root/docs/a.pdf", outcome: "kept", reason: "not-rereadable" },
		]);

		expect(diagnostic.severity).toBe("warning");
	});
});
