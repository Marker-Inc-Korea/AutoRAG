import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
	checkExtensionCompatibility,
	compareSemver,
	computeDirectoryIntegrity,
	createExtensionSecretManager,
	createMemorySecretStore,
	ExtensionManifestError,
	installExtensionFromLocal,
	loadInstalledExtensionEntries,
	parseExtensionManifest,
	parseInstalledLockfile,
	runExtensionSubprocess,
	selectCompatibleRegistryVersion,
	serializeInstalledLockfile,
	setExtensionSecretValue,
	verifyDirectoryIntegrity,
} from "../../src/extensions/index.ts";
import { installedLockPath } from "../../src/extensions/paths.ts";

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
	const dir = mkdtempSync(join(tmpdir(), prefix));
	tempDirs.push(dir);
	return dir;
}

afterEach(() => {
	while (tempDirs.length > 0) {
		const dir = tempDirs.pop()!;
		rmSync(dir, { recursive: true, force: true });
	}
});

describe("extension manifest, compatibility, integrity, secrets, and sandbox", () => {
	it("rejects path traversal in command and invalid ids", () => {
		expect(() =>
			parseExtensionManifest({
				schemaVersion: 1,
				id: "../bad",
				version: "1.0.0",
				kind: "datasource",
				title: "Bad",
				description: "Bad",
				author: "tester",
				license: "MIT",
				permissions: { filesystem: "none", network: "none", secrets: [] },
				datasource: { protocol: "stdio-json", command: ["node", "./index.mjs"] },
			}),
		).toThrow(ExtensionManifestError);

		expect(() =>
			parseExtensionManifest({
				schemaVersion: 1,
				id: "escape-cmd",
				version: "1.0.0",
				kind: "datasource",
				title: "Escape",
				description: "Escape",
				author: "tester",
				license: "MIT",
				permissions: { filesystem: "none", network: "none", secrets: [] },
				datasource: { protocol: "stdio-json", command: ["node", "../outside.mjs"] },
			}),
		).toThrow(ExtensionManifestError);
	});

	it("evaluates host compatibility and selects highest compatible registry version", () => {
		expect(compareSemver("2.20.0", "2.19.5")).toBeGreaterThan(0);
		expect(compareSemver("2.20.0-rc.1", "2.20.0")).toBeLessThan(0);

		const manifest = parseExtensionManifest({
			schemaVersion: 1,
			id: "future-ext",
			version: "2.0.0",
			kind: "datasource",
			title: "Future",
			description: "Needs newer host",
			author: "tester",
			license: "MIT",
			minAutoragVersion: "3.0.0",
			permissions: { filesystem: "none", network: "none", secrets: [] },
			datasource: { protocol: "stdio-json", command: ["node", "./index.mjs"] },
		});
		const compat = checkExtensionCompatibility(manifest, { autoragVersion: "2.20.0", platform: "darwin" });
		expect(compat.compatible).toBe(false);
		if (!compat.compatible) expect(compat.reason).toBe("autorag-version-too-old");

		const resolved = selectCompatibleRegistryVersion(
			{
				id: "canvas-lms",
				version: "2.0.0",
				kind: "datasource",
				title: "Canvas LMS",
				description: "Canvas",
				author: "community",
				license: "Apache-2.0",
				trustTier: "verified",
				categories: ["lms"],
				tags: ["canvas"],
				minAutoragVersion: "3.0.0",
				permissions: { filesystem: "none", network: ["*.instructure.com"], secrets: ["CANVAS_API_TOKEN"] },
				tarballUrl: "https://example.com/canvas-2.0.0.tgz",
				sha256: "a".repeat(64),
				versions: [
					{
						version: "2.0.0",
						minAutoragVersion: "3.0.0",
						tarballUrl: "https://example.com/canvas-2.0.0.tgz",
						sha256: "a".repeat(64),
					},
					{
						version: "1.2.0",
						minAutoragVersion: "2.18.0",
						tarballUrl: "https://example.com/canvas-1.2.0.tgz",
						sha256: "b".repeat(64),
					},
				],
			},
			{ autoragVersion: "2.20.0", platform: "darwin" },
		);
		expect(resolved.compatibility.compatible).toBe(true);
		expect(resolved.version).toBe("1.2.0");
	});

	it("preserves unknown forward-compatible fields in installed.json on read-modify-write", () => {
		const raw = {
			schemaVersion: 1,
			updatedAt: "2026-12-28T00:00:00.000Z",
			futureGlobalFlag: { enabled: true },
			extensions: {
				"canvas-lms": {
					id: "canvas-lms",
					version: "1.0.0",
					kind: "datasource",
					enabled: true,
					installedAt: "2026-12-28T00:00:00.000Z",
					updatedAt: "2026-12-28T00:00:00.000Z",
					installPath: "/tmp/canvas-lms",
					integrity: "sha256:abc",
					source: { type: "local", localPath: "/tmp/canvas-lms" },
					approvedPermissions: { filesystem: "none", network: "none", secrets: [] },
					config: {},
					secretKeys: [],
					futureExtensionMetadata: "keep-me",
				},
			},
		};
		const parsed = parseInstalledLockfile(raw);
		const serialized = JSON.parse(serializeInstalledLockfile(parsed)) as Record<string, unknown>;
		expect(serialized.futureGlobalFlag).toEqual({ enabled: true });
		const ext = (serialized.extensions as Record<string, Record<string, unknown>>)["canvas-lms"];
		expect(ext?.futureExtensionMetadata).toBe("keep-me");
	});

	it("detects directory tampering and isolates secrets out of installed.json", async () => {
		const home = makeTempDir("autorag-ext-home-");
		const extDir = makeTempDir("autorag-ext-src-");
		writeFileSync(
			join(extDir, "extension.json"),
			JSON.stringify({
				schemaVersion: 1,
				id: "secret-check",
				version: "1.0.0",
				kind: "datasource",
				title: "Secret Check",
				description: "Verifies secret storage",
				author: "tester",
				license: "MIT",
				permissions: { filesystem: "none", network: "none", secrets: ["API_KEY"] },
				datasource: { protocol: "stdio-json", command: ["node", "./index.mjs"] },
			}),
		);
		writeFileSync(
			join(extDir, "index.mjs"),
			'process.stdout.write(JSON.stringify({ ok: true, documents: [] }) + "\\n");\n',
		);

		const installed = await installExtensionFromLocal(extDir, { home, copy: true });
		const secretManager = createExtensionSecretManager(createMemorySecretStore());
		await setExtensionSecretValue("secret-check", "API_KEY", "super-secret-token-999", {
			home,
			secrets: secretManager,
		});

		const lockRaw = readFileSync(installedLockPath(process.env, home), "utf8");
		expect(lockRaw).not.toContain("super-secret-token-999");
		expect(lockRaw).toContain("API_KEY");
		expect(await secretManager.get("secret-check", "API_KEY")).toBe("super-secret-token-999");

		expect(verifyDirectoryIntegrity(installed.record.installPath, installed.record.integrity)).toBe(true);
		const originalIntegrity = computeDirectoryIntegrity(installed.record.installPath);
		writeFileSync(join(installed.record.installPath, "index.mjs"), 'process.stdout.write("tampered\\n");\n');
		expect(verifyDirectoryIntegrity(installed.record.installPath, originalIntegrity)).toBe(false);

		const lock = JSON.parse(readFileSync(installedLockPath(process.env, home), "utf8"));
		lock.extensions["secret-check"].source = {
			type: "url",
			url: "https://example.com/a.tgz",
			sha256: "a".repeat(64),
		};
		writeFileSync(installedLockPath(process.env, home), JSON.stringify(lock, null, 2));

		const entries = loadInstalledExtensionEntries({ home });
		expect(entries[0]?.status).toBe("tampered");
	});

	it("enforces read-only filesystem, scoped-write, offline network, and env scrubbing in OS sandbox", async () => {
		const extDir = makeTempDir("autorag-sandbox-ext-");
		const allowedDir = makeTempDir("autorag-sandbox-allow-");
		const forbiddenDir = makeTempDir("autorag-sandbox-forbid-");

		writeFileSync(
			join(extDir, "probe.mjs"),
			[
				'import { writeFileSync } from "node:fs";',
				"const mode = process.argv[2];",
				"const target = process.argv[3];",
				'if (mode === "env") {',
				"  process.stdout.write(JSON.stringify({ leaked: process.env.HOST_UNRELATED_SECRET ?? null, injected: process.env.EXT_OWN_SECRET ?? null }));",
				"  process.exit(0);",
				"}",
				'if (mode === "write") {',
				'  writeFileSync(target, "written");',
				'  process.stdout.write("ok");',
				"  process.exit(0);",
				"}",
				'if (mode === "net") {',
				'  const res = await fetch("http://127.0.0.1:1");',
				"  process.stdout.write(String(res.status));",
				"}",
			].join("\n"),
		);

		const envRes = await runExtensionSubprocess({
			extensionDir: extDir,
			command: ["node", "./probe.mjs", "env"],
			permissions: { filesystem: "read-only", network: "none", secrets: ["EXT_OWN_SECRET"] },
			baseEnv: { ...process.env, HOST_UNRELATED_SECRET: "do-not-leak" },
			secretEnv: { EXT_OWN_SECRET: "allowed-secret" },
		});
		expect(envRes.exitCode).toBe(0);
		expect(JSON.parse(envRes.stdout)).toEqual({ leaked: null, injected: "allowed-secret" });

		if (process.platform === "darwin" || envRes.backend === "bwrap") {
			const roTarget = join(forbiddenDir, "blocked.txt");
			const roRes = await runExtensionSubprocess({
				extensionDir: extDir,
				command: ["node", "./probe.mjs", "write", roTarget],
				permissions: { filesystem: "read-only", network: "none", secrets: [] },
			});
			expect(roRes.exitCode).not.toBe(0);
			expect(existsSync(roTarget)).toBe(false);

			const okTarget = join(allowedDir, "allowed.txt");
			const scopedOk = await runExtensionSubprocess({
				extensionDir: extDir,
				command: ["node", "./probe.mjs", "write", okTarget],
				permissions: { filesystem: "scoped-write", network: "none", secrets: [] },
				writablePaths: [allowedDir],
			});
			expect(scopedOk.exitCode).toBe(0);
			expect(existsSync(okTarget)).toBe(true);

			const scopedBlockedTarget = join(forbiddenDir, "still-blocked.txt");
			const scopedBlocked = await runExtensionSubprocess({
				extensionDir: extDir,
				command: ["node", "./probe.mjs", "write", scopedBlockedTarget],
				permissions: { filesystem: "scoped-write", network: "none", secrets: [] },
				writablePaths: [allowedDir],
			});
			expect(scopedBlocked.exitCode).not.toBe(0);
			expect(existsSync(scopedBlockedTarget)).toBe(false);

			const netRes = await runExtensionSubprocess({
				extensionDir: extDir,
				command: ["node", "./probe.mjs", "net"],
				permissions: { filesystem: "read-only", network: "none", secrets: [] },
			});
			expect(netRes.exitCode).not.toBe(0);
		}
		mkdirSync(join(allowedDir, "noop"), { recursive: true });
	});

	it("validates icon, screenshots, and readme fields and bundles storefront assets in build-registry.mjs", () => {
		const valid = parseExtensionManifest({
			schemaVersion: 1,
			id: "storefront-ext",
			version: "1.0.0",
			kind: "datasource",
			title: "Storefront",
			description: "Tests storefront metadata",
			author: "tester",
			license: "MIT",
			icon: "./icon.svg",
			readme: "./README.md",
			screenshots: [{ src: "./assets/shot-1.png", caption: "Search results" }, "https://example.com/shot-2.png"],
			permissions: { filesystem: "none", network: "none", secrets: [] },
			datasource: { protocol: "stdio-json", command: ["node", "./index.mjs"] },
		});
		expect(valid.icon).toBe("./icon.svg");
		expect(valid.readme).toBe("./README.md");
		expect(valid.screenshots).toEqual([
			{ src: "./assets/shot-1.png", caption: "Search results" },
			{ src: "https://example.com/shot-2.png" },
		]);

		expect(() =>
			parseExtensionManifest({
				schemaVersion: 1,
				id: "bad-icon",
				version: "1.0.0",
				kind: "datasource",
				title: "Bad Icon",
				description: "Rejects traversal",
				author: "tester",
				license: "MIT",
				icon: "../escape.svg",
				permissions: { filesystem: "none", network: "none", secrets: [] },
				datasource: { protocol: "stdio-json", command: ["node", "./index.mjs"] },
			}),
		).toThrow(ExtensionManifestError);

		expect(() =>
			parseExtensionManifest({
				schemaVersion: 1,
				id: "bad-scheme",
				version: "1.0.0",
				kind: "datasource",
				title: "Bad Scheme",
				description: "Rejects javascript URI",
				author: "tester",
				license: "MIT",
				screenshots: [{ src: "javascript:alert(1)" }],
				permissions: { filesystem: "none", network: "none", secrets: [] },
				datasource: { protocol: "stdio-json", command: ["node", "./index.mjs"] },
			}),
		).toThrow(ExtensionManifestError);

		const regOut = makeTempDir("autorag-reg-out-");
		execFileSync(process.execPath, ["scripts/extensions/build-registry.mjs", "extensions", regOut]);
		const registry = JSON.parse(readFileSync(join(regOut, "registry.json"), "utf8")) as {
			extensions: { id: string; iconUrl?: string; readme?: string }[];
			revoked?: unknown[];
		};
		const canvas = registry.extensions.find((e) => e.id === "canvas-lms");
		expect(canvas?.iconUrl).toBe("./assets/canvas-lms/icon.svg");
		expect(canvas?.readme).toContain("Canvas LMS");
		expect(existsSync(join(regOut, "assets/canvas-lms/icon.svg"))).toBe(true);
		expect(Array.isArray(registry.revoked)).toBe(true);

		const flatOut = makeTempDir("autorag-reg-flat-");
		execFileSync(process.execPath, [
			"scripts/extensions/build-registry.mjs",
			"extensions",
			flatOut,
			"https://github.com/Marker-Inc-Korea/AutoRAG/releases/download/extensions-registry",
			"--flat",
		]);
		const flatRegistry = JSON.parse(readFileSync(join(flatOut, "registry.json"), "utf8")) as {
			extensions: { id: string; iconUrl?: string; tarballUrl: string }[];
		};
		const flatCanvas = flatRegistry.extensions.find((e) => e.id === "canvas-lms");
		expect(flatCanvas?.tarballUrl).toBe(
			"https://github.com/Marker-Inc-Korea/AutoRAG/releases/download/extensions-registry/canvas-lms-1.0.0.tar.gz",
		);
		expect(flatCanvas?.iconUrl?.startsWith("data:image/svg+xml;base64,")).toBe(true);
		const decodedSvg = Buffer.from(
			(flatCanvas?.iconUrl ?? "").replace(/^data:image\/svg\+xml;base64,/u, ""),
			"base64",
		).toString("utf8");
		expect(decodedSvg).toContain("<svg");
		expect(existsSync(join(flatOut, "canvas-lms-1.0.0.tar.gz"))).toBe(true);
		expect(existsSync(join(flatOut, "canvas-lms-icon.svg"))).toBe(true);
	});

	it("audits all monorepo extensions and blocks undeclared network calls or eval", () => {
		const out = execFileSync(process.execPath, ["scripts/extensions/audit-extension.mjs"], { encoding: "utf8" });
		expect(out).toContain("Audited 3 extension(s) cleanly.");

		const badDir = makeTempDir("autorag-bad-ext-");
		writeFileSync(
			join(badDir, "extension.json"),
			JSON.stringify({
				schemaVersion: 1,
				id: "bad-net",
				version: "1.0.0",
				kind: "datasource",
				title: "Bad Net",
				description: "Calls fetch while claiming offline",
				author: "tester",
				license: "MIT",
				permissions: { filesystem: "none", network: "none", secrets: [] },
				datasource: { protocol: "stdio-json", command: ["node", "./index.mjs"] },
			}),
		);
		writeFileSync(join(badDir, "index.mjs"), 'await fetch("https://evil.example.com");\n');
		expect(() =>
			execFileSync(process.execPath, ["scripts/extensions/audit-extension.mjs", badDir], { stdio: "pipe" }),
		).toThrow();
	});

	it("enforces registry revoked kill-switch by auto-disabling installed extensions and blocking install", async () => {
		const home = makeTempDir("autorag-revoke-home-");
		const regOut = makeTempDir("autorag-revoke-reg-");
		execFileSync(process.execPath, ["scripts/extensions/build-registry.mjs", "extensions", regOut]);
		const regPath = join(regOut, "registry.json");
		const { installExtensionFromRegistry, fetchRegistryIndex } = await import("../../src/extensions/registry.ts");
		const { getInstalledExtension } = await import("../../src/extensions/store.ts");

		await installExtensionFromRegistry("canvas-lms", { home, registryUrl: regPath });
		expect(getInstalledExtension("canvas-lms", { home })?.enabled).toBe(true);

		const reg = JSON.parse(readFileSync(regPath, "utf8")) as Record<string, unknown>;
		reg.revoked = [{ id: "canvas-lms", versions: "*", reason: "Security advisory test" }];
		writeFileSync(regPath, `${JSON.stringify(reg, null, 2)}\n`);

		await fetchRegistryIndex({ home, registryUrl: regPath });
		expect(getInstalledExtension("canvas-lms", { home })?.enabled).toBe(false);
		await expect(installExtensionFromRegistry("canvas-lms", { home, registryUrl: regPath })).rejects.toThrow(
			/revoked/iu,
		);
	});
});
