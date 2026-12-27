import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { runIndex } from "../../src/cli/commands/index.ts";
import type { CommandContext } from "../../src/cli/commands/types.ts";
import * as minSyncBinary from "../../src/minsync/binary.ts";
import { refreshProgressPath, refreshReadinessPath } from "../../src/mirror/paths.ts";
import { writeFakeMinSync } from "../helpers/fake-minsync.ts";

let tmpDir: string;
let previousHome: string | undefined;

beforeEach(() => {
	tmpDir = mkdtempSync(join(tmpdir(), "autorag-cli-index-"));
	previousHome = process.env.HOME;
	process.env.HOME = join(tmpDir, "home");
});

afterEach(() => {
	vi.restoreAllMocks();
	if (previousHome === undefined) delete process.env.HOME;
	else process.env.HOME = previousHome;
	rmSync(tmpDir, { recursive: true, force: true });
});

interface Captured {
	readonly stdout: string[];
	readonly stderr: string[];
	readonly ctx: CommandContext;
}

function makeCtx(opts: {
	positionals?: string[];
	flags?: Record<string, string | boolean | undefined>;
	json?: boolean;
	cwd?: string;
	promptYesNo?: (question: string) => Promise<boolean>;
}): Captured {
	const stdout: string[] = [];
	const stderr: string[] = [];
	const ctx: CommandContext = {
		positionals: opts.positionals ?? [],
		flags: opts.flags ?? {},
		json: opts.json ?? false,
		debug: false,
		cwd: opts.cwd ?? tmpDir,
		stdout: (line: string) => {
			stdout.push(line);
		},
		stderr: (line: string) => {
			stderr.push(line);
		},
		promptYesNo: opts.promptYesNo,
	};
	return { stdout, stderr, ctx };
}

interface WorkspaceFixture {
	readonly workspace: string;
	readonly parsed: string;
	readonly minsync: string;
	readonly bin: string;
	readonly datasources: string;
	readonly memoryFile: string;
	readonly outsideFile: string;
	readonly siblingDir: string;
	readonly siblingFile: string;
}

function seedWorkspace(): WorkspaceFixture {
	const workspace = join(tmpDir, "workspace");
	const autorag = join(workspace, ".autorag");
	mkdirSync(autorag, { recursive: true });

	const parsed = join(autorag, "parsed");
	const minsync = join(autorag, "minsync");
	const bin = join(autorag, "bin");
	const datasources = join(autorag, "datasources");

	for (const dir of [parsed, minsync, bin, datasources]) {
		mkdirSync(dir, { recursive: true });
	}
	// Each reset target contains a file so the directory is non-empty.
	writeFileSync(join(parsed, "index.json"), "{}");
	writeFileSync(join(minsync, "data.bin"), "bytes");
	writeFileSync(join(bin, "runner"), "binary");
	writeFileSync(join(datasources, "source.json"), "{}");

	const memoryFile = join(autorag, "memory.json");
	writeFileSync(
		memoryFile,
		'{"version":5,"curatedResults":[],"evidenceChunks":[],"judgedEvidence":[],"insights":[],"pendingInsightEntries":[],"warnings":[]}',
	);

	// Files outside .autorag that must never be touched by reset.
	const outsideFile = join(workspace, "important.txt");
	writeFileSync(outsideFile, "keep me");
	const siblingDir = join(tmpDir, "sibling-outside");
	mkdirSync(siblingDir, { recursive: true });
	const siblingFile = join(siblingDir, "keep.txt");
	writeFileSync(siblingFile, "sibling keep");

	return { workspace, parsed, minsync, bin, datasources, memoryFile, outsideFile, siblingDir, siblingFile };
}

describe("runIndex", () => {
	it("returns exit 2 for an unknown subcommand", async () => {
		const { ctx, stderr } = makeCtx({ positionals: ["frobnicate"], flags: { yes: true } });
		const code = await runIndex(ctx);
		expect(code).toBe(2);
		expect(stderr.join("\n")).toContain("Usage");
	});

	it("returns exit 2 when no subcommand is given", async () => {
		const { ctx, stderr } = makeCtx({ positionals: [], flags: { yes: true } });
		const code = await runIndex(ctx);
		expect(code).toBe(2);
		expect(stderr.join("\n")).toContain("Usage");
	});

	it("reset --yes removes parsed/minsync and preserves bin/datasources/memory", async () => {
		const fx = seedWorkspace();
		const { ctx, stdout } = makeCtx({
			positionals: ["reset"],
			flags: { yes: true },
			cwd: fx.workspace,
			json: true,
		});

		const code = await runIndex(ctx);
		expect(code).toBe(0);

		expect(existsSync(fx.parsed)).toBe(false);
		expect(existsSync(fx.minsync)).toBe(false);

		expect(existsSync(fx.bin)).toBe(true);
		expect(existsSync(fx.datasources)).toBe(true);
		expect(existsSync(fx.memoryFile)).toBe(true);

		const parsed = JSON.parse(stdout[0]);
		expect(parsed.ok).toBe(true);
		expect(parsed.action).toBe("reset");
		expect(parsed.removed).toEqual(["parsed", "minsync"]);
	});

	it("declined reset returns exit 2 and removes nothing", async () => {
		const fx = seedWorkspace();
		const { ctx, stderr } = makeCtx({
			positionals: ["reset"],
			flags: {},
			cwd: fx.workspace,
			promptYesNo: async () => false,
		});

		const code = await runIndex(ctx);
		expect(code).toBe(2);
		expect(stderr.join("\n")).toContain("declined");

		// Nothing removed.
		expect(existsSync(fx.parsed)).toBe(true);
		expect(existsSync(fx.minsync)).toBe(true);
		expect(existsSync(fx.bin)).toBe(true);
		expect(existsSync(fx.datasources)).toBe(true);
	});

	it("reset without --yes and without promptYesNo returns exit 2 and removes nothing", async () => {
		const fx = seedWorkspace();
		const { ctx } = makeCtx({
			positionals: ["reset"],
			flags: {},
			cwd: fx.workspace,
		});

		const code = await runIndex(ctx);
		expect(code).toBe(2);
		expect(existsSync(fx.parsed)).toBe(true);
		expect(existsSync(fx.minsync)).toBe(true);
	});

	it("path-escape guard: reset never deletes files outside .autorag", async () => {
		const fx = seedWorkspace();
		const { ctx } = makeCtx({
			positionals: ["reset"],
			flags: { yes: true },
			cwd: fx.workspace,
		});

		const code = await runIndex(ctx);
		expect(code).toBe(0);

		// Files outside .autorag (workspace root and a tmp sibling) survive.
		expect(existsSync(fx.outsideFile)).toBe(true);
		expect(existsSync(fx.siblingFile)).toBe(true);
		expect(existsSync(fx.siblingDir)).toBe(true);
	});

	it("refuses to reset when .autorag is a symlink pointing outside the workspace", async () => {
		// Attacker/mis-config: .autorag is a symlink to a dir outside the workspace.
		// rmSync would follow it and delete the target's contents; the guard must refuse.
		const workspace = join(tmpDir, "ws");
		mkdirSync(workspace, { recursive: true });
		const escapeTarget = join(tmpDir, "escape-target");
		mkdirSync(join(escapeTarget, "parsed"), { recursive: true });
		const sentinel = join(escapeTarget, "parsed", "SENTINEL.txt");
		writeFileSync(sentinel, "must survive");
		symlinkSync(escapeTarget, join(workspace, ".autorag"), process.platform === "win32" ? "junction" : "dir");

		const { ctx, stderr } = makeCtx({
			positionals: ["reset"],
			flags: { yes: true },
			cwd: workspace,
		});
		const code = await runIndex(ctx);

		expect(code).toBe(1);
		expect(stderr.join("\n")).toContain("symlink");
		// The symlink target's contents are untouched.
		expect(existsSync(sentinel)).toBe(true);
	});

	it("preserves indexes and refresh state when an invalid rebuild tier is supplied with --yes", async () => {
		const fx = seedWorkspace();
		const readiness = refreshReadinessPath(fx.workspace);
		const progress = refreshProgressPath(fx.workspace);
		writeFileSync(readiness, '{"version":1}');
		writeFileSync(progress, '{"state":"success"}');
		const { ctx, stdout, stderr } = makeCtx({
			positionals: ["rebuild"],
			flags: { yes: true, tier: "bm25", workspace: fx.workspace },
			cwd: fx.workspace,
			json: true,
		});

		expect(await runIndex(ctx)).toBe(1);
		expect(stdout).toEqual([]);
		expect(JSON.parse(stderr[0])).toMatchObject({ ok: false, error: expect.stringContaining("bm25") });
		expect(readFileSync(join(fx.parsed, "index.json"), "utf8")).toBe("{}");
		expect(readFileSync(join(fx.minsync, "data.bin"), "utf8")).toBe("bytes");
		expect(readFileSync(readiness, "utf8")).toBe('{"version":1}');
		expect(readFileSync(progress, "utf8")).toBe('{"state":"success"}');
	});

	it("rebuild --yes removes then re-creates the parsed index via refresh", async () => {
		const fx = seedWorkspace();
		const binary = join(tmpDir, "minsync.mjs");
		writeFakeMinSync(binary);
		vi.spyOn(minSyncBinary, "resolveMinSyncBinary").mockResolvedValue(binary);
		vi.spyOn(minSyncBinary, "lookupMinSyncInPath").mockReturnValue(binary);
		mkdirSync(join(tmpDir, "home", ".autorag"), { recursive: true });
		writeFileSync(
			join(tmpDir, "home", ".autorag", "config.json"),
			JSON.stringify({ lightfind: false, minSync: { autoInstall: false } }),
		);
		// Provide a parseable source file so refresh rebuilds the parsed mirror.
		const docs = join(fx.workspace, "docs");
		mkdirSync(docs, { recursive: true });
		writeFileSync(join(docs, "note.txt"), "Alpha content for rebuild\n");

		const { ctx, stdout } = makeCtx({
			positionals: ["rebuild"],
			flags: { yes: true, "search-paths": docs },
			cwd: fx.workspace,
			json: true,
		});

		const code = await runIndex(ctx);
		expect(code).toBe(0);

		// Reset removed the stale targets; refresh re-created at least the parsed mirror.
		expect(existsSync(fx.parsed)).toBe(true);
		expect(existsSync(join(fx.minsync, "data.bin"))).toBe(false);
		// bin/datasources/memory still intact.
		expect(existsSync(fx.bin)).toBe(true);
		expect(existsSync(fx.datasources)).toBe(true);
		expect(existsSync(fx.memoryFile)).toBe(true);

		const parsed = JSON.parse(stdout[0]);
		expect(parsed.ok).toBe(true);
		expect(parsed.action).toBe("rebuild");
		expect(parsed.removed).toEqual(["parsed", "minsync"]);
		expect(parsed.rebuilt).toBeDefined();
	});
});
describe("runIndex --method scoped reset", () => {
	it("reset --method minsync removes only the minsync index", async () => {
		const fx = seedWorkspace();
		const { ctx, stdout } = makeCtx({
			positionals: ["reset"],
			flags: { yes: true, method: "minsync" },
			cwd: fx.workspace,
			json: true,
		});

		const code = await runIndex(ctx);
		expect(code).toBe(0);

		expect(existsSync(fx.minsync)).toBe(false);
		expect(existsSync(fx.parsed)).toBe(true);

		const parsed = JSON.parse(stdout[0]);
		expect(parsed.removed).toEqual(["minsync"]);
	});

	it("reset --method all removes the parsed mirror and shared MinSync index", async () => {
		const fx = seedWorkspace();
		const { ctx, stdout } = makeCtx({
			positionals: ["reset"],
			flags: { yes: true, method: "all" },
			cwd: fx.workspace,
			json: true,
		});

		const code = await runIndex(ctx);
		expect(code).toBe(0);

		expect(existsSync(fx.parsed)).toBe(false);
		expect(existsSync(fx.minsync)).toBe(false);

		const parsed = JSON.parse(stdout[0]);
		expect(parsed.removed).toEqual(["parsed", "minsync"]);
	});
});
