import { spawnSync } from "node:child_process";
import { copyFileSync, existsSync, lstatSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { delimiter, join, resolve } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { loadMirrorIndex } from "../../src/mirror/index-store.ts";

const CLI_ENTRY = resolve(import.meta.dirname, "../../dist/cli/index.js");
const LIVE = process.env.AUTORAG_LIVE_E2E === "1" && existsSync(CLI_ENTRY);
const temps: string[] = [];

afterEach(() => {
	while (temps.length > 0) {
		const dir = temps.pop();
		if (dir) rmSync(dir, { recursive: true, force: true });
	}
});

function runCli(args: readonly string[], env: NodeJS.ProcessEnv, cwd: string): string {
	const result = spawnSync(process.execPath, [CLI_ENTRY, ...args], {
		cwd,
		env,
		encoding: "utf8",
		timeout: 120_000,
	});
	if (result.status !== 0) {
		throw new Error(`CLI failed (status=${result.status})\nstdout:\n${result.stdout}\nstderr:\n${result.stderr}`);
	}
	return result.stdout;
}

function liveEnv(homeDir: string): NodeJS.ProcessEnv {
	const rawPath = process.env.PATH ?? "";
	const cleanedPath = rawPath
		.split(delimiter)
		.filter((segment) => segment.length > 0 && !segment.includes("autorag-fake-minsync-path-"))
		.join(delimiter);
	const cargoBin = join(homedir(), ".cargo", "bin");
	return {
		...process.env,
		HOME: homeDir,
		USERPROFILE: homeDir,
		AUTORAG_HOME: join(homeDir, ".autorag"),
		AUTORAG_CONFIG: join(homeDir, ".autorag", "config.json"),
		NODE_ENV: "production",
		PATH: `${cleanedPath}${delimiter}${cargoBin}`,
	};
}

describe.skipIf(!LIVE)("live E2E: MinSync mirror hardlink deduplication", () => {
	it("re-hardlinks detached minsync/files copies on refresh with identical retrieval results", () => {
		if (process.platform === "win32") return;
		const root = mkdtempSync(join(tmpdir(), "autorag-e2e-hardlink-"));
		temps.push(root);
		const docs = join(root, "docs");
		const workspace = join(root, "workspace");
		mkdirSync(docs, { recursive: true });
		mkdirSync(workspace, { recursive: true });
		writeFileSync(
			join(docs, "architecture.md"),
			"# Lossless Storage Architecture\n\nHardlink deduplication eliminates duplicate mirror bytes while preserving exact search quality.\n",
		);
		writeFileSync(
			join(docs, "budget.md"),
			"# Q4 Budget Forecast\n\nProjected cloud infrastructure spend reduced by 42 percent.\n",
		);

		const env = liveEnv(root);
		mkdirSync(join(root, ".autorag"), { recursive: true });
		writeFileSync(
			join(root, ".autorag", "config.json"),
			`${JSON.stringify(
				{
					workspacePath: workspace,
					memoryPath: join(root, ".autorag", "memory.json"),
					searchPaths: [docs],
					minSync: {
						enabled: true,
						embedder: { id: "none" },
					},
				},
				null,
				2,
			)}\n`,
		);

		runCli(["lite", "refresh", "--json"], env, root);

		const index = loadMirrorIndex(workspace);
		const entry = Object.values(index.entries).find((item) => item.virtualPath.endsWith("architecture.md"));
		expect(entry).toBeDefined();
		const parsedPath = entry!.outputPath;
		const stagedPath = join(
			workspace,
			".autorag",
			"minsync",
			"files",
			`${entry!.virtualPath.replace(/^\/+/, "")}.md`,
		);
		expect(existsSync(stagedPath)).toBe(true);
		expect(lstatSync(stagedPath).ino).toBe(lstatSync(parsedPath).ino);
		expect(lstatSync(stagedPath).nlink).toBe(2);

		const beforeOut = runCli(["lite", "retrieve", "Lossless Storage Architecture", "--json"], env, root);
		const beforeParsed = JSON.parse(beforeOut) as { results?: { source?: string }[] };
		expect((beforeParsed.results ?? []).some((item) => item.source?.includes("architecture.md"))).toBe(true);

		rmSync(stagedPath);
		copyFileSync(parsedPath, stagedPath);
		expect(lstatSync(stagedPath).ino).not.toBe(lstatSync(parsedPath).ino);
		expect(lstatSync(stagedPath).nlink).toBe(1);

		runCli(["lite", "refresh", "--json"], env, root);

		expect(lstatSync(stagedPath).ino).toBe(lstatSync(parsedPath).ino);
		expect(lstatSync(stagedPath).nlink).toBe(2);

		const afterOut = runCli(["lite", "retrieve", "Lossless Storage Architecture", "--json"], env, root);
		const afterParsed = JSON.parse(afterOut) as { results?: { source?: string }[] };
		expect(afterParsed.results?.map((item) => item.source)).toEqual(beforeParsed.results?.map((item) => item.source));
	});
});
