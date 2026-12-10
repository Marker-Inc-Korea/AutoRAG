import { describe, expect, it } from "vitest";
import { runListen } from "../../src/cli/commands/listen.ts";
import type { CommandContext } from "../../src/cli/commands/types.ts";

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

	it("exits 2 when --file is missing", async () => {
		const { ctx, stderr } = makeCtx({ out: "transcript.md" });
		expect(await runListen(ctx)).toBe(2);
		expect(stderr.join("\n")).toContain("--file");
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
