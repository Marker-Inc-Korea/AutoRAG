import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { runListen } from "../../src/cli/commands/listen.ts";
import type { CommandContext } from "../../src/cli/commands/types.ts";

const tempDirs: string[] = [];
afterEach(() => {
	while (tempDirs.length > 0) {
		rmSync(tempDirs.pop()!, { recursive: true, force: true });
	}
});

function emptyConfigPath(): string {
	const dir = mkdtempSync(join(tmpdir(), "listen-cli-test-"));
	tempDirs.push(dir);
	const configPath = join(dir, "config.json");
	writeFileSync(configPath, "{}");
	return configPath;
}

function makeCtx(flags: CommandContext["flags"]): { ctx: CommandContext; stderr: string[] } {
	const stderr: string[] = [];
	const ctx: CommandContext = {
		positionals: [],
		flags,
		json: false,
		debug: false,
		cwd: process.cwd(),
		stdout: () => {},
		stderr: (line) => {
			stderr.push(line);
		},
	};
	return { ctx, stderr };
}

describe("listen flag validation (before any config resolution)", () => {
	it("exits 2 when --out is missing", async () => {
		const { ctx, stderr } = makeCtx({ file: "recording.m4a" });
		expect(await runListen(ctx)).toBe(2);
		expect(stderr.join("\n")).toContain("--out");
	});

	it("accepts microphone mode without --file and reaches config resolution", async () => {
		const { ctx, stderr } = makeCtx({ out: "transcript.md", config: emptyConfigPath() });
		expect(await runListen(ctx)).toBe(2);
		expect(stderr.join("\n")).toContain("audioParse");
	});

	it("exits 2 when --file and --mic-device are combined", async () => {
		const { ctx, stderr } = makeCtx({ out: "transcript.md", file: "recording.m4a", "mic-device": "default" });
		expect(await runListen(ctx)).toBe(2);
		expect(stderr.join("\n")).toContain("--mic-device");
	});

	it.each(["4", "61", "abc", "7.5", ""])("exits 2 for out-of-range --segment-sec %j", async (value) => {
		const { ctx, stderr } = makeCtx({ out: "transcript.md", file: "recording.m4a", "segment-sec": value });
		expect(await runListen(ctx)).toBe(2);
		expect(stderr.join("\n")).toContain("--segment-sec");
	});

	it("exits 2 when --segment-sec is a boolean flag", async () => {
		const { ctx } = makeCtx({ out: "transcript.md", file: "recording.m4a", "segment-sec": true });
		expect(await runListen(ctx)).toBe(2);
	});
});
