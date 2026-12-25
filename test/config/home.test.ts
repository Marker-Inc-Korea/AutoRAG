import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { resolveConfig, resolveConfigPath } from "../../src/cli/config.ts";
import {
	AUTORAG_HOME_ENV,
	AUTORAG_HOME_POINTER_FILENAME,
	autoRAGHomePointerPath,
	defaultAutoRAGHome,
	readAutoRAGHomePointer,
	resolveAutoRAGHome,
	rewriteRelocatedConfigPaths,
	writeAutoRAGHomePointer,
} from "../../src/config/home.ts";

describe("home location pointer", () => {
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

	it("resolves default home when neither env nor pointer is set", () => {
		const userHome = makeTempDir("autorag-home-default-");
		const env = { HOME: userHome };

		expect(defaultAutoRAGHome(env)).toBe(join(userHome, ".autorag"));
		expect(autoRAGHomePointerPath(env)).toBe(join(userHome, ".autorag", AUTORAG_HOME_POINTER_FILENAME));
		expect(readAutoRAGHomePointer(env)).toBeNull();
		expect(resolveAutoRAGHome(env)).toBe(join(userHome, ".autorag"));
	});

	it("persists and resolves a custom home directory via pointer file", () => {
		const userHome = makeTempDir("autorag-home-pointer-");
		const externalRoot = makeTempDir("autorag-external-disk-");
		const targetHome = join(externalRoot, "AutoRAG");
		const env = { HOME: userHome };

		writeAutoRAGHomePointer(targetHome, env);

		expect(existsSync(autoRAGHomePointerPath(env))).toBe(true);
		expect(readAutoRAGHomePointer(env)).toBe(resolve(targetHome));
		expect(resolveAutoRAGHome(env)).toBe(resolve(targetHome));

		const resolvedPath = resolveConfigPath({ flags: {}, env, cwd: userHome });
		expect(resolvedPath.configPath).toBe(join(resolve(targetHome), "config.json"));
		expect(resolvedPath.explicit).toBe(false);
	});

	it("gives explicit AUTORAG_HOME env precedence over pointer file", () => {
		const userHome = makeTempDir("autorag-home-env-");
		const externalHome = join(makeTempDir("autorag-external-"), "AutoRAG");
		const envOverride = join(makeTempDir("autorag-override-"), "custom");

		writeAutoRAGHomePointer(externalHome, { HOME: userHome });

		const resolved = resolveAutoRAGHome({ HOME: userHome, [AUTORAG_HOME_ENV]: envOverride });
		expect(resolved).toBe(resolve(envOverride));
	});

	it("removes the pointer file when reset to null or default home", () => {
		const userHome = makeTempDir("autorag-home-reset-");
		const externalHome = join(makeTempDir("autorag-external-reset-"), "AutoRAG");
		const env = { HOME: userHome };

		writeAutoRAGHomePointer(externalHome, env);
		expect(existsSync(autoRAGHomePointerPath(env))).toBe(true);

		writeAutoRAGHomePointer(null, env);
		expect(existsSync(autoRAGHomePointerPath(env))).toBe(false);
		expect(resolveAutoRAGHome(env)).toBe(defaultAutoRAGHome(env));

		writeAutoRAGHomePointer(externalHome, env);
		writeAutoRAGHomePointer(defaultAutoRAGHome(env), env);
		expect(existsSync(autoRAGHomePointerPath(env))).toBe(false);
		expect(resolveAutoRAGHome(env)).toBe(defaultAutoRAGHome(env));
	});

	it("rejects relative target paths when writing pointer", () => {
		const userHome = makeTempDir("autorag-home-rel-");
		expect(() => writeAutoRAGHomePointer("relative/path", { HOME: userHome })).toThrow();
	});

	it("ignores malformed or relative pointer files gracefully", () => {
		const userHome = makeTempDir("autorag-home-malformed-");
		const env = { HOME: userHome };
		const pointer = autoRAGHomePointerPath(env);
		mkdirSync(defaultAutoRAGHome(env), { recursive: true });

		writeFileSync(pointer, "{not valid json");
		expect(readAutoRAGHomePointer(env)).toBeNull();
		expect(resolveAutoRAGHome(env)).toBe(defaultAutoRAGHome(env));

		writeFileSync(pointer, JSON.stringify({ home: "relative/dir" }));
		expect(readAutoRAGHomePointer(env)).toBeNull();
		expect(resolveAutoRAGHome(env)).toBe(defaultAutoRAGHome(env));
	});

	it("loads config and default memoryPath from the pointed external home", () => {
		const userHome = makeTempDir("autorag-home-load-");
		const externalHome = join(makeTempDir("autorag-external-load-"), "AutoRAG");
		const externalWorkspace = join(externalHome, "workspace");
		mkdirSync(externalWorkspace, { recursive: true });
		writeFileSync(
			join(externalHome, "config.json"),
			JSON.stringify({
				workspacePath: externalWorkspace,
				searchPaths: [join(userHome, "Documents")],
			}),
		);
		writeAutoRAGHomePointer(externalHome, { HOME: userHome });

		const config = resolveConfig({ flags: {}, cwd: userHome, env: { HOME: userHome }, readOnly: true });
		expect(config.configPath).toBe(join(resolve(externalHome), "config.json"));
		expect(config.workspacePath).toBe(resolve(externalWorkspace));
		expect(config.memoryPath).toBe(join(resolve(externalHome), "memory.json"));
	});

	it("rewrites workspacePath, memoryPath, and minSync.workspacePath inside old home while preserving external paths", () => {
		const fromHome = "/Users/tester/.autorag";
		const toHome = "/Volumes/ExternalHDD/AutoRAG";
		const raw = {
			workspacePath: "/Users/tester/.autorag/workspace",
			memoryPath: "/Users/tester/.autorag/memory.json",
			searchPaths: ["/Users/tester/Documents"],
			minSync: {
				enabled: true,
				workspacePath: "/Users/tester/.autorag/workspace/.autorag/minsync",
			},
		};

		const rewritten = rewriteRelocatedConfigPaths(raw, fromHome, toHome);
		expect(rewritten.workspacePath).toBe(join(resolve(toHome), "workspace"));
		expect(rewritten.memoryPath).toBe(join(resolve(toHome), "memory.json"));
		expect(rewritten.searchPaths).toEqual(["/Users/tester/Documents"]);
		expect((rewritten.minSync as Record<string, unknown>).workspacePath).toBe(
			join(resolve(toHome), "workspace", ".autorag", "minsync"),
		);
		expect(raw.workspacePath).toBe("/Users/tester/.autorag/workspace");

		const outside = rewriteRelocatedConfigPaths(
			{
				workspacePath: "/Users/tester/CustomWorkspace",
				memoryPath: "/Users/tester/custom-memory.json",
			},
			fromHome,
			toHome,
		);
		expect(outside.workspacePath).toBe("/Users/tester/CustomWorkspace");
		expect(outside.memoryPath).toBe("/Users/tester/custom-memory.json");
	});

	it("writes valid JSON payload to the pointer file", () => {
		const userHome = makeTempDir("autorag-home-json-");
		const externalHome = join(makeTempDir("autorag-external-json-"), "AutoRAG");
		const env = { HOME: userHome };

		writeAutoRAGHomePointer(externalHome, env);
		const parsed = JSON.parse(readFileSync(autoRAGHomePointerPath(env), "utf8")) as { home?: string };
		expect(parsed.home).toBe(resolve(externalHome));
	});
});
