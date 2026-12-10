import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { type PrivacyAuditReport, runPrivacy } from "../../src/cli/commands/privacy.ts";
import type { CommandContext } from "../../src/cli/commands/types.ts";

let root: string;
let previousHome: string | undefined;
let out: string[];

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-cli-privacy-"));
	previousHome = process.env.HOME;
	process.env.HOME = join(root, "home");
	out = [];
	const configDir = join(root, "home", ".autorag");
	mkdirSync(configDir, { recursive: true });
	writeFileSync(
		join(configDir, "config.json"),
		JSON.stringify({ searchPaths: ["docs"], workspacePath: root, memoryPath: join(root, "state", "memory.json") }),
	);
	mkdirSync(join(root, "state"), { recursive: true });
	mkdirSync(join(root, ".autorag", "minsync", "bin"), { recursive: true });
	mkdirSync(join(root, "docs"), { recursive: true });
	writeFileSync(join(root, "docs", "source.md"), "010-2246-6025");
});

afterEach(() => {
	if (previousHome === undefined) delete process.env.HOME;
	else process.env.HOME = previousHome;
	rmSync(root, { recursive: true, force: true });
});

function ctx(positionals: string[] = ["audit"]): CommandContext {
	return {
		positionals,
		flags: {},
		json: true,
		debug: false,
		cwd: root,
		stdout: (line) => out.push(line),
		stderr: () => {},
	};
}

describe("autorag privacy audit", () => {
	it("exits 0 and reports nothing when derived state holds no identifiers", async () => {
		writeFileSync(join(root, "state", "memory.json"), JSON.stringify({ note: "[REDACTED:kr-phone]" }));
		expect(await runPrivacy(ctx())).toBe(0);
		const report = JSON.parse(out.join("\n")) as PrivacyAuditReport;
		expect(report.files).toEqual([]);
		expect(report.status).toBe("none-found");
		expect(report.scannedFiles).toBe(1);
	});

	it("exits 1 with per-file counts by rule id and never the values", async () => {
		writeFileSync(join(root, "state", "memory.json"), JSON.stringify({ note: "850314-1036308 010-2246-6025" }));
		const stale = join(root, ".autorag", "minsync", "old.lance");
		writeFileSync(
			stale,
			Buffer.concat([Buffer.from([0, 255, 1]), Buffer.from("x 010-2246-6025 y"), Buffer.from([254])]),
		);
		writeFileSync(join(root, ".autorag", "minsync", "bin", "tool.exe"), "010-2246-6025");
		expect(await runPrivacy(ctx())).toBe(1);
		const text = out.join("\n");
		const report = JSON.parse(text) as PrivacyAuditReport;
		expect(report.totals).toEqual({ "kr-rrn": 1, "kr-phone": 2 });
		expect(report.files.map((file) => file.path).sort()).toEqual([join(root, "state", "memory.json"), stale].sort());
		expect(text).not.toContain("2246");
		expect(text).not.toContain("850314");
	});

	it("finds a short identifier that is the whole of a text file", async () => {
		writeFileSync(join(root, "state", "memory.json"), "010-2246-6025");
		expect(await runPrivacy(ctx())).toBe(1);
		const report = JSON.parse(out.join("\n")) as PrivacyAuditReport;
		expect(report.status).toBe("found");
		expect(report.totals).toEqual({ "kr-phone": 1 });
	});

	it("rejects an unknown subcommand with exit 2", async () => {
		expect(await runPrivacy(ctx(["nope"]))).toBe(2);
	});
});
