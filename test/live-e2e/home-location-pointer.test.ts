import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { delimiter, join, resolve } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { writeAutoRAGHomePointer } from "../../src/config/home.ts";

const CLI_ENTRY = resolve(import.meta.dirname, "../../dist/cli/index.js");
const LIVE = process.env.AUTORAG_LIVE_E2E === "1" && existsSync(CLI_ENTRY);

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

describe.skipIf(!LIVE)("home-location pointer live e2e", () => {
	const roots: string[] = [];

	function makeTempDir(prefix: string): string {
		const dir = mkdtempSync(join(tmpdir(), prefix));
		roots.push(dir);
		return dir;
	}

	afterEach(() => {
		for (const dir of roots.splice(0)) {
			rmSync(dir, { recursive: true, force: true });
		}
	});

	it("indexes and retrieves documents strictly inside the external storage home pointed to by home-location.json", () => {
		const fakeUserHome = makeTempDir("autorag-e2e-userhome-");
		const externalDisk = makeTempDir("autorag-e2e-external-");
		const externalHome = join(externalDisk, "DazziStorage");
		const externalWorkspace = join(externalHome, "workspace");
		const corpusDir = join(fakeUserHome, "Documents");

		mkdirSync(corpusDir, { recursive: true });
		mkdirSync(externalWorkspace, { recursive: true });
		writeFileSync(
			join(corpusDir, "budget-2026.md"),
			"# Quarterly Budget\n\nProject Zephyr storage allocation is 4200 USD for Q4 external archive disks.\n",
		);

		writeAutoRAGHomePointer(externalHome, { HOME: fakeUserHome });
		writeFileSync(
			join(externalHome, "config.json"),
			`${JSON.stringify(
				{
					workspacePath: externalWorkspace,
					memoryPath: join(externalHome, "memory.json"),
					searchPaths: [corpusDir],
					minSync: {
						enabled: true,
						embedder: { id: "none" },
					},
				},
				null,
				2,
			)}\n`,
		);

		const realPath = [
			join(homedir(), ".cargo", "bin"),
			...(process.env.PATH ?? "").split(delimiter).filter((entry) => !entry.includes("autorag-fake-minsync-path-")),
		].join(delimiter);

		const cleanEnv: NodeJS.ProcessEnv = {
			...process.env,
			NODE_ENV: "production",
			PATH: realPath,
			HOME: fakeUserHome,
			USERPROFILE: fakeUserHome,
		};
		delete cleanEnv.AUTORAG_HOME;
		delete cleanEnv.AUTORAG_CONFIG;
		delete cleanEnv.AUTORAG_WORKSPACE;
		delete cleanEnv.AUTORAG_MEMORY_PATH;

		runCli(["lite", "refresh", "--json"], cleanEnv, fakeUserHome);

		expect(existsSync(join(externalWorkspace, ".autorag", "parsed"))).toBe(true);
		expect(existsSync(join(externalWorkspace, ".autorag", "minsync"))).toBe(true);
		expect(existsSync(join(fakeUserHome, ".autorag", "workspace"))).toBe(false);
		expect(existsSync(join(fakeUserHome, ".autorag", "config.json"))).toBe(false);

		const retrieveOut = runCli(["lite", "retrieve", "Project Zephyr 4200", "--json"], cleanEnv, fakeUserHome);
		const parsed = JSON.parse(retrieveOut) as {
			readonly results?: readonly { readonly source?: string; readonly text?: string }[];
		};
		expect(Array.isArray(parsed.results)).toBe(true);
		expect((parsed.results ?? []).some((item) => item.source?.includes("budget-2026.md"))).toBe(true);
	});
});
