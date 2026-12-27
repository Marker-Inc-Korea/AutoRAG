import { describe, expect, it } from "vitest";
import { evaluateRuntimeSupport, locateBunBinary } from "../../src/cli/runtime-check.ts";
import { readPackageVersion } from "../../src/cli/version.ts";

describe("runtime-check", () => {
	it("continues on Node 24+", () => {
		expect(evaluateRuntimeSupport({ versions: { node: "24.11.1" } })).toEqual({ action: "continue" });
		expect(evaluateRuntimeSupport({ versions: { node: "25.0.0" } })).toEqual({ action: "continue" });
	});

	it("continues on Bun 1.2+", () => {
		expect(evaluateRuntimeSupport({ versions: { bun: "1.2.0", node: "22.0.0" } })).toEqual({ action: "continue" });
		expect(evaluateRuntimeSupport({ versions: { bun: "1.4.5", node: "20.20.1" } })).toEqual({ action: "continue" });
	});

	it("rejects Bun older than 1.2", () => {
		const decision = evaluateRuntimeSupport({ versions: { bun: "1.1.9" } });
		expect(decision.action).toBe("unsupported");
		if (decision.action === "unsupported") {
			expect(decision.message).toContain("1.1.9");
			expect(decision.message).toContain("Bun >= 1.2");
		}
	});

	it("re-execs to Bun on Node < 24 when bun is on PATH", () => {
		const decision = evaluateRuntimeSupport({
			versions: { node: "20.20.1" },
			env: { PATH: "/usr/local/bin:/usr/bin" },
			platform: "linux",
			homeDir: "/home/tester",
			fileExists: (candidate) => candidate === "/usr/local/bin/bun",
		});
		expect(decision).toEqual({ action: "reexec", bunPath: "/usr/local/bin/bun" });
	});

	it("finds Bun under ~/.bun/bin when not on PATH", () => {
		const found = locateBunBinary({
			env: { PATH: "/usr/bin" },
			platform: "linux",
			homeDir: "/home/tester",
			fileExists: (candidate) => candidate === "/home/tester/.bun/bin/bun",
		});
		expect(found).toBe("/home/tester/.bun/bin/bun");
	});

	it("finds Bun under BUN_INSTALL/bin", () => {
		const found = locateBunBinary({
			env: { PATH: "/usr/bin", BUN_INSTALL: "/opt/bun" },
			platform: "linux",
			homeDir: "/home/tester",
			fileExists: (candidate) => candidate === "/opt/bun/bin/bun",
		});
		expect(found).toBe("/opt/bun/bin/bun");
	});

	it("returns unsupported on Node < 24 when bun is unavailable", () => {
		const decision = evaluateRuntimeSupport({
			versions: { node: "20.20.1" },
			env: { PATH: "/usr/bin" },
			platform: "linux",
			homeDir: "/home/tester",
			fileExists: () => false,
		});
		expect(decision.action).toBe("unsupported");
		if (decision.action === "unsupported") {
			expect(decision.message).toContain("20.20.1");
			expect(decision.message).toContain("Node.js >= 24");
		}
	});

	it("does not loop when AUTORAG_RUNTIME_REEXEC=1 is already set", () => {
		const decision = evaluateRuntimeSupport({
			versions: { node: "20.20.1" },
			env: { PATH: "/usr/local/bin", AUTORAG_RUNTIME_REEXEC: "1" },
			platform: "linux",
			homeDir: "/home/tester",
			fileExists: () => true,
		});
		expect(decision.action).toBe("unsupported");
	});

	it("reads @autorag/librarian package version from package.json", () => {
		expect(readPackageVersion()).toMatch(/^\d+\.\d+\.\d+/u);
	});
});
