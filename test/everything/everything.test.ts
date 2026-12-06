import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import JSZip from "jszip";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
	buildEverythingIni,
	buildEverythingSearchArgs,
	type EverythingBundleManifest,
	EverythingClient,
	ensureEverythingBinaries,
	everythingInstanceName,
	parseEverythingJson,
} from "../../src/everything/index.ts";

let root: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-everything-"));
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

function sha256(bytes: Buffer): string {
	return createHash("sha256").update(bytes).digest("hex");
}

async function zipWith(member: string, bytes: Buffer): Promise<Buffer> {
	const zip = new JSZip();
	zip.file(member, bytes);
	return Buffer.from(await zip.generateAsync({ type: "uint8array" }));
}

async function writeBundle(options: { tamperEs?: boolean } = {}): Promise<{
	bundleDir: string;
	manifest: EverythingBundleManifest;
}> {
	const bundleDir = join(root, "bundle");
	mkdirSync(bundleDir, { recursive: true });
	const everythingBytes = Buffer.from("everything-binary");
	const esBytes = Buffer.from("es-binary");
	const everythingZip = await zipWith("everything.exe", everythingBytes);
	const esZip = await zipWith("es.exe", options.tamperEs ? Buffer.from("tampered") : esBytes);
	writeFileSync(join(bundleDir, "Everything.zip"), everythingZip);
	writeFileSync(join(bundleDir, "ES.zip"), esZip);
	const manifest: EverythingBundleManifest = {
		everythingVersion: "1.4.1.1032",
		esVersion: "1.1.0.38",
		licenseFiles: [],
		architectures: {
			x64: {
				everythingArchive: "Everything.zip",
				everythingArchiveSha256: sha256(everythingZip),
				everythingMember: "everything.exe",
				everythingSha256: sha256(everythingBytes),
				esArchive: "ES.zip",
				esArchiveSha256: sha256(esZip),
				esMember: "es.exe",
				esSha256: sha256(esBytes),
			},
		},
	};
	return { bundleDir, manifest };
}

describe("ensureEverythingBinaries", () => {
	it("extracts the bundled portable Everything and ES into the workspace cache on Windows", async () => {
		const { bundleDir, manifest } = await writeBundle();
		const result = await ensureEverythingBinaries({
			root,
			platform: "win32",
			arch: "x64",
			bundleDir,
			manifest,
		});
		expect(result).toMatchObject({ ok: true, source: "installed" });
		if (!result.ok) throw new Error("expected install");
		expect(readFileSync(result.everythingPath, "utf8")).toBe("everything-binary");
		expect(readFileSync(result.esPath, "utf8")).toBe("es-binary");
		expect(result.everythingPath.startsWith(join(root, ".autorag", "everything", "1.4.1.1032"))).toBe(true);

		const again = await ensureEverythingBinaries({ root, platform: "win32", arch: "x64", bundleDir, manifest });
		expect(again).toMatchObject({ ok: true, source: "cached" });
	});

	it("refuses a bundle whose extracted binary does not match the pinned digest", async () => {
		const { bundleDir, manifest } = await writeBundle({ tamperEs: true });
		const tampered = {
			...manifest,
			architectures: {
				x64: {
					...manifest.architectures.x64!,
					esArchiveSha256: sha256(readFileSync(join(bundleDir, "ES.zip"))),
				},
			},
		};
		const result = await ensureEverythingBinaries({
			root,
			platform: "win32",
			arch: "x64",
			bundleDir,
			manifest: tampered,
		});
		expect(result.ok).toBe(false);
		if (result.ok) throw new Error("expected failure");
		expect(result.message).toContain("es.exe");
		expect(result.message).toContain("SHA-256");
		expect(existsSync(join(root, ".autorag", "everything", "1.4.1.1032", "x64", "es.exe"))).toBe(false);
	});

	it("is unavailable outside Windows", async () => {
		const { bundleDir, manifest } = await writeBundle();
		const result = await ensureEverythingBinaries({ root, platform: "darwin", arch: "arm64", bundleDir, manifest });
		expect(result).toMatchObject({ ok: false, reason: "unsupported-platform" });
	});

	it("reports an unsupported Windows architecture verbatim", async () => {
		const { bundleDir, manifest } = await writeBundle();
		const result = await ensureEverythingBinaries({ root, platform: "win32", arch: "ia32", bundleDir, manifest });
		expect(result).toMatchObject({ ok: false, reason: "unsupported-platform" });
		if (result.ok) throw new Error("expected failure");
		expect(result.message).toContain("ia32");
	});

	it("cached mode never extracts and reports not-installed with a refresh hint", async () => {
		const { bundleDir, manifest } = await writeBundle();
		const result = await ensureEverythingBinaries({
			root,
			platform: "win32",
			arch: "x64",
			bundleDir,
			manifest,
			mode: "cached",
		});
		expect(result).toMatchObject({ ok: false, reason: "not-installed" });
		if (result.ok) throw new Error("expected failure");
		expect(result.message).toContain("autorag refresh");
		expect(existsSync(join(root, ".autorag"))).toBe(false);
	});

	it("cached mode returns the verified cache and never rewrites an invalid one", async () => {
		const { bundleDir, manifest } = await writeBundle();
		const installed = await ensureEverythingBinaries({ root, platform: "win32", arch: "x64", bundleDir, manifest });
		expect(installed).toMatchObject({ ok: true, source: "installed" });
		if (!installed.ok) throw new Error("expected install");

		const cachedOptions = {
			root,
			platform: "win32" as const,
			arch: "x64",
			bundleDir,
			manifest,
			mode: "cached" as const,
		};
		expect(await ensureEverythingBinaries(cachedOptions)).toMatchObject({ ok: true, source: "cached" });

		writeFileSync(installed.esPath, "corrupted");
		expect(await ensureEverythingBinaries(cachedOptions)).toMatchObject({ ok: false, reason: "not-installed" });
		expect(readFileSync(installed.esPath, "utf8")).toBe("corrupted");
	});
});

describe("buildEverythingIni", () => {
	it("indexes only configured folders and never requests elevation, volume scans, or network servers", () => {
		const ini = buildEverythingIni({
			folders: ["C:\\Users\\me\\docs dir", "D:\\a,folder"],
			excludeFolders: ["C:\\Users\\me\\docs dir\\.autorag"],
		});
		const lines = ini.split("\r\n");
		expect(lines[0]).toBe("[Everything]");
		expect(lines).toContain("run_as_admin=0");
		expect(lines).toContain("app_data=0");
		expect(lines).toContain("auto_include_fixed_volumes=0");
		expect(lines).toContain("auto_include_removable_volumes=0");
		expect(lines).toContain("auto_include_fixed_refs_volumes=0");
		expect(lines).toContain("auto_include_removable_refs_volumes=0");
		expect(lines).toContain("allow_http_server=0");
		expect(lines).toContain("allow_etp_server=0");
		expect(lines).toContain("check_for_updates_on_startup=0");
		expect(lines).toContain("show_tray_icon=0");
		expect(lines).toContain('folders="C:\\\\Users\\\\me\\\\docs dir","D:\\\\a,folder"');
		expect(lines).toContain("folder_monitor_changes=1,1");
		expect(lines).toContain('exclude_folders="C:\\\\Users\\\\me\\\\docs dir\\\\.autorag"');
		expect(ini.endsWith("\r\n")).toBe(true);
	});
});

describe("everythingInstanceName", () => {
	it("is stable per workspace and distinct across workspaces", () => {
		const a = everythingInstanceName("C:\\work\\a");
		expect(a).toMatch(/^autorag-[0-9a-f]{12}$/);
		expect(everythingInstanceName("C:\\work\\a")).toBe(a);
		expect(everythingInstanceName("C:\\work\\b")).not.toBe(a);
	});
});

describe("buildEverythingSearchArgs", () => {
	it("uses CommandLineToArgvW parsing and passes the query after -- so leading dashes are never ES switches", () => {
		const args = buildEverythingSearchArgs("autorag-abc", { query: "-weird name", maxResults: 50 });
		expect(args.slice(0, 7)).toEqual([
			"-argv",
			"-instance",
			"autorag-abc",
			"-cp",
			"65001",
			"-json",
			"-full-path-and-name",
		]);
		expect(args).toContain("-size");
		expect(args).toContain("-date-modified");
		expect(args.slice(-4)).toEqual(["-n", "50", "--", "-weird name"]);
	});

	it("maps typed filters to ES switches", () => {
		const args = buildEverythingSearchArgs("i", {
			query: "^refund.*\\.pdf$",
			regex: true,
			matchCase: true,
			matchPath: true,
			wholeWord: true,
			kind: "folders",
			path: "C:\\docs",
			sort: "date-modified-descending",
			offset: 10,
			maxResults: 5,
		});
		expect(args).toEqual(
			expect.arrayContaining([
				"-regex",
				"-case",
				"-match-path",
				"-whole-word",
				"/ad",
				"-path",
				"C:\\docs",
				"-sort",
				"date-modified-descending",
				"-offset",
				"10",
			]),
		);
		expect(args.slice(-3)).toEqual(["-regex", "--", "^refund.*\\.pdf$"]);
	});

	it("waits for the instance with -timeout when a timeout is given", () => {
		const args = buildEverythingSearchArgs("i", { query: "a" }, 30_000);
		expect(args).toContain("-timeout");
		expect(args[args.indexOf("-timeout") + 1]).toBe("30000");
		expect(args.slice(-2)).toEqual(["--", "a"]);
		expect(buildEverythingSearchArgs("i", { query: "a" })).not.toContain("-timeout");
	});

	it("keeps a regex pattern starting with a dash behind the -- terminator", () => {
		const args = buildEverythingSearchArgs("i", { query: "-[a-z]+\\.tmp$", regex: true });
		expect(args.slice(-3)).toEqual(["-regex", "--", "-[a-z]+\\.tmp$"]);
	});
});

describe("parseEverythingJson", () => {
	it("parses ES JSON with UTF-8 names, folder suffixes, and FILETIME dates", () => {
		const stdout =
			'[{"filename":"C:\\\\docs\\\\하위\\\\","size":null,"date_modified":"2026-10-01T17:09:33"},\r\n' +
			'{"filename":"C:\\\\docs\\\\하위\\\\환불 정책.txt","size":3,"date_modified":"2026-10-01T17:09:33"}]\r\n';
		expect(parseEverythingJson(stdout)).toEqual([
			{ path: "C:\\docs\\하위", type: "folder", size: undefined, dateModified: "2026-10-01T17:09:33" },
			{ path: "C:\\docs\\하위\\환불 정책.txt", type: "file", size: 3, dateModified: "2026-10-01T17:09:33" },
		]);
	});

	it("treats empty ES output as zero results", () => {
		expect(parseEverythingJson("")).toEqual([]);
		expect(parseEverythingJson("\r\n")).toEqual([]);
	});

	it("throws the raw output when ES does not return a JSON array", () => {
		expect(() => parseEverythingJson("Error 8: Everything IPC not found.")).toThrow(/Error 8: Everything IPC/);
	});
});

describe("EverythingClient", () => {
	function fakeClient(
		responses: Array<{ code: number; stdout?: string; stderr?: string }>,
		excludeFolders: readonly string[] = [],
	) {
		const calls: Array<{ command: string; args: readonly string[] }> = [];
		const launched: Array<{ command: string; args: readonly string[] }> = [];
		const client = new EverythingClient({
			root,
			folders: [join(root, "docs")],
			excludeFolders,
			platform: "win32",
			resolveBinaries: async () => ({
				ok: true,
				everythingPath: "C:\\cache\\everything.exe",
				esPath: "C:\\cache\\es.exe",
				source: "cached",
			}),
			run: async (command, args) => {
				calls.push({ command, args });
				const next = responses.shift() ?? { code: 0, stdout: "" };
				return { code: next.code, stdout: next.stdout ?? "", stderr: next.stderr ?? "" };
			},
			launch: (command, args) => {
				launched.push({ command, args });
			},
			startupTimeoutMs: 200,
			pollIntervalMs: 1,
		});
		return { client, calls, launched };
	}

	it("starts a private user-level instance with its own config and db when refresh indexes", async () => {
		const { client, launched } = fakeClient([
			{ code: 8, stderr: "Error 8: Everything IPC not found." },
			{ code: 0, stdout: "1.4.1.1032\r\n" },
			{ code: 0 },
			{ code: 0, stdout: "1\r\n" },
		]);
		const result = await client.index();
		expect(result).toMatchObject({ ok: true, indexedItems: 1 });
		expect(launched).toHaveLength(1);
		const launchArgs = launched[0]!.args;
		expect(launched[0]!.command).toBe("C:\\cache\\everything.exe");
		expect(launchArgs).toEqual(
			expect.arrayContaining(["-instance", client.instanceName, "-startup", "-config", "-db"]),
		);
		expect(launchArgs).not.toContain("-admin");
		expect(launchArgs).not.toContain("-install-service");
		const ini = readFileSync(join(root, ".autorag", "everything", "Everything.ini"), "utf8");
		expect(ini).toContain("run_as_admin=0");
	});

	it("searches the running instance without ever starting it", async () => {
		const { client, calls, launched } = fakeClient([
			{ code: 0, stdout: "1.4.1.1032\r\n" },
			{ code: 0, stdout: '[{"filename":"C:\\\\docs\\\\a.txt","size":1,"date_modified":"2026-10-01T00:00:00"}]' },
		]);
		const result = await client.search({ query: "a" });
		expect(result).toEqual({
			ok: true,
			results: [{ path: "C:\\docs\\a.txt", type: "file", size: 1, dateModified: "2026-10-01T00:00:00" }],
		});
		expect(launched).toHaveLength(0);
		expect(calls.at(-1)!.args).toEqual(expect.arrayContaining(["-instance", client.instanceName, "-json"]));
		const searchArgs = calls.at(-1)!.args;
		expect(searchArgs[searchArgs.indexOf("-timeout") + 1]).toBe("30000");
	});

	it("pings once and trusts a verified instance for later searches", async () => {
		const hit = { code: 0, stdout: '[{"filename":"C:\\\\docs\\\\a.txt"}]' };
		const { client, calls } = fakeClient([{ code: 0, stdout: "1.4.1.1032\r\n" }, hit, hit, hit]);
		for (let i = 0; i < 3; i++) expect(await client.search({ query: "a" })).toMatchObject({ ok: true });
		const pings = calls.filter((call) => call.args.includes("-get-everything-version"));
		expect(pings).toHaveLength(1);
		expect(calls).toHaveLength(4);
		// Waiting for the database is for an instance not yet seen answering; a trusted one that is gone must fail at once.
		const searches = calls.filter((call) => call.args.includes("-json"));
		expect(searches[0]!.args).toContain("-timeout");
		expect(searches[1]!.args).not.toContain("-timeout");
		expect(searches[2]!.args).not.toContain("-timeout");
	});

	it("asks a trusted instance again, waiting for its database, when it finds nothing", async () => {
		const hit = { code: 0, stdout: '[{"filename":"C:\\\\docs\\\\a.txt"}]' };
		const { client, calls } = fakeClient([
			{ code: 0, stdout: "1.4.1.1032\r\n" },
			hit,
			{ code: 0, stdout: "[]" },
			hit,
		]);
		expect(await client.search({ query: "a" })).toMatchObject({ ok: true });
		// The instance was restarted behind the client's back and is still loading: ES answers [] unless it waits.
		const reloaded = await client.search({ query: "a" });
		expect(reloaded).toMatchObject({ ok: true });
		if (!reloaded.ok) throw new Error("expected success");
		expect(reloaded.results).toHaveLength(1);
		const searches = calls.filter((call) => call.args.includes("-json"));
		expect(searches).toHaveLength(3);
		expect(searches[1]!.args).not.toContain("-timeout");
		expect(searches[2]!.args).toContain("-timeout");
		expect(calls.filter((call) => call.args.includes("-get-everything-version"))).toHaveLength(1);
	});

	it("verifies the instance again after a failed search", async () => {
		const { client, calls } = fakeClient([
			{ code: 0, stdout: "1.4.1.1032\r\n" },
			{ code: 4, stderr: "Error 4: Expected switch parameter." },
			{ code: 8, stderr: "Error 8: Everything IPC not found." },
		]);
		expect(await client.search({ query: "a" })).toMatchObject({ ok: false, reason: "search-failed" });
		expect(await client.search({ query: "a" })).toMatchObject({ ok: false, reason: "not-running" });
		const pings = calls.filter((call) => call.args.includes("-get-everything-version"));
		expect(pings).toHaveLength(2);
		expect(calls).toHaveLength(3);
	});

	it("reports not-running when a trusted instance has since exited", async () => {
		const { client } = fakeClient([
			{ code: 0, stdout: "1.4.1.1032\r\n" },
			{ code: 0, stdout: "[]" },
			{ code: 8, stderr: "Error 8: Everything IPC not found." },
			{ code: 8, stderr: "Error 8: Everything IPC not found." },
		]);
		expect(await client.search({ query: "a" })).toEqual({ ok: true, results: [] });
		expect(await client.search({ query: "a" })).toMatchObject({ ok: false, reason: "not-running" });
		expect(await client.search({ query: "a" })).toMatchObject({ ok: false, reason: "not-running" });
	});

	it("verifies the instance again after stop", async () => {
		const { client, calls } = fakeClient([
			{ code: 0, stdout: "1.4.1.1032\r\n" },
			{ code: 0, stdout: "[]" },
			{ code: 0 },
			{ code: 0, stdout: "1.4.1.1032\r\n" },
			{ code: 0, stdout: "[]" },
		]);
		await client.search({ query: "a" });
		await client.stop();
		await client.search({ query: "a" });
		const pings = calls.filter((call) => call.args.includes("-get-everything-version"));
		expect(pings).toHaveLength(2);
	});

	it("runs concurrent searches at the same time", async () => {
		const releases: Array<() => void> = [];
		let inFlight = 0;
		let peak = 0;
		const client = new EverythingClient({
			root,
			folders: [join(root, "docs")],
			platform: "win32",
			resolveBinaries: async () => ({
				ok: true,
				everythingPath: "C:\\cache\\everything.exe",
				esPath: "C:\\cache\\es.exe",
				source: "cached",
			}),
			run: async (_command, args) => {
				if (!args.includes("-json")) return { code: 0, stdout: "1.4.1.1032", stderr: "" };
				inFlight += 1;
				peak = Math.max(peak, inFlight);
				await new Promise<void>((resolve) => releases.push(resolve));
				inFlight -= 1;
				return { code: 0, stdout: "[]", stderr: "" };
			},
			launch: () => undefined,
		});
		const searches = Promise.all([client.search({ query: "alpha" }), client.search({ query: "beta" })]);
		for (let turn = 0; turn < 200 && releases.length < 2; turn++) await Promise.resolve();
		expect(peak).toBe(2);
		for (const release of releases) release();
		await searches;
	});

	it("filters excluded files and subtrees using Windows paths while keeping sibling prefixes", async () => {
		const paths = [
			"C:\\DOCS\\PRIVATE\\",
			"c:/docs/private/nested/hidden.txt",
			"C:\\docs\\SECRET.TXT",
			"C:\\docs\\private-copy\\kept.txt",
			"C:\\docs\\secret.txt.bak",
		];
		const { client } = fakeClient(
			[
				{ code: 0, stdout: "1.4.1.1032" },
				{ code: 0, stdout: JSON.stringify(paths.map((filename) => ({ filename }))) },
			],
			["c:/docs/private/", "c:\\DOCS\\secret.txt"],
		);
		const result = await client.search({ query: "*" });
		expect(result.ok).toBe(true);
		if (!result.ok) throw new Error(result.message);
		expect(result.results.map((entry) => entry.path)).toEqual(paths.slice(3));
	});

	it("applies exclusions before offset and page size without sending a native offset", async () => {
		const paths = [
			"C:\\docs\\private\\hidden.txt",
			"C:\\docs\\a.txt",
			"C:\\docs\\secret.txt",
			"C:\\docs\\b.txt",
			"C:\\docs\\c.txt",
			"C:\\docs\\d.txt",
		];
		const { client, calls } = fakeClient(
			[
				{ code: 0, stdout: "1.4.1.1032" },
				{ code: 0, stdout: JSON.stringify(paths.map((filename) => ({ filename }))) },
			],
			["C:\\docs\\private", "C:\\docs\\secret.txt"],
		);
		const result = await client.search({ query: "*.txt", offset: 1, maxResults: 2, sort: "path-ascending" });
		expect(result.ok).toBe(true);
		if (!result.ok) throw new Error(result.message);
		expect(result.results.map((entry) => entry.path)).toEqual([paths[3], paths[4]]);
		const searchArgs = calls.at(-1)!.args;
		expect(searchArgs).not.toContain("-offset");
		expect(searchArgs[searchArgs.indexOf("-n") + 1]).toBe("1000");
		expect(searchArgs[searchArgs.indexOf("-sort") + 1]).toBe("path-ascending");
	});

	it("keeps native pagination unchanged without exclusions", async () => {
		const { client, calls } = fakeClient([
			{ code: 0, stdout: "1.4.1.1032" },
			{ code: 0, stdout: JSON.stringify([{ filename: "C:\\docs\\third.txt" }]) },
		]);
		const request = { query: "*.txt", offset: 2, maxResults: 1 };
		const result = await client.search(request);
		expect(result.ok).toBe(true);
		if (!result.ok) throw new Error(result.message);
		expect(result.results.map((entry) => entry.path)).toEqual(["C:\\docs\\third.txt"]);
		expect(calls.at(-1)!.args).toEqual(buildEverythingSearchArgs(client.instanceName, request, 30_000));
	});

	it("continues beyond a full excluded native page to find an allowed result", async () => {
		const { client, calls } = fakeClient(
			[
				{ code: 0, stdout: "1.4.1.1032" },
				{
					code: 0,
					stdout: JSON.stringify(
						Array.from({ length: 1000 }, (_, index) => ({ filename: `C:\\docs\\private\\${index}.txt` })),
					),
				},
				{ code: 0, stdout: JSON.stringify([{ filename: "C:\\docs\\kept.txt" }]) },
			],
			["C:\\docs\\private"],
		);
		const result = await client.search({ query: "*.txt", maxResults: 1 });
		expect(result.ok).toBe(true);
		if (!result.ok) throw new Error(result.message);
		expect(result.results.map((entry) => entry.path)).toEqual(["C:\\docs\\kept.txt"]);
		expect(calls).toHaveLength(3);
		const searchArgs = calls.at(-1)!.args;
		expect(searchArgs[searchArgs.indexOf("-n") + 1]).toBe("1000");
		expect(searchArgs[searchArgs.indexOf("-offset") + 1]).toBe("1000");
	});

	it("supports filtered page offsets beyond the first 1000 native results", async () => {
		const { client, calls } = fakeClient(
			[
				{ code: 0, stdout: "1.4.1.1032" },
				{
					code: 0,
					stdout: JSON.stringify(
						Array.from({ length: 1000 }, (_, index) => ({ filename: `C:\\docs\\${index}.txt` })),
					),
				},
				{ code: 0, stdout: JSON.stringify([{ filename: "C:\\docs\\1000.txt" }]) },
			],
			["C:\\unrelated"],
		);
		const result = await client.search({ query: "*.txt", offset: 1000, maxResults: 1 });
		expect(result.ok).toBe(true);
		if (!result.ok) throw new Error(result.message);
		expect(result.results.map((entry) => entry.path)).toEqual(["C:\\docs\\1000.txt"]);
		expect(calls).toHaveLength(3);
		expect(calls[1]!.args).not.toContain("-offset");
		const searchArgs = calls[2]!.args;
		expect(searchArgs[searchArgs.indexOf("-offset") + 1]).toBe("1000");
	});

	it("reports the total filtering deadline instead of returning a partial successful page", async () => {
		const now = vi.spyOn(Date, "now").mockReturnValue(1_000);
		try {
			const client = new EverythingClient({
				root,
				folders: ["C:\\docs"],
				excludeFolders: ["C:\\docs\\private"],
				platform: "win32",
				timeoutMs: 100,
				resolveBinaries: async () => ({
					ok: true,
					everythingPath: "C:\\cache\\everything.exe",
					esPath: "C:\\cache\\es.exe",
					source: "cached",
				}),
				run: async (_command, args) => {
					if (args.includes("-get-everything-version")) return { code: 0, stdout: "1.4.1.1032", stderr: "" };
					now.mockReturnValue(1_101);
					return { code: 0, stdout: JSON.stringify([{ filename: "C:\\docs\\kept.txt" }]), stderr: "" };
				},
			});
			const result = await client.search({ query: "*.txt", maxResults: 10 });
			expect(result).toMatchObject({ ok: false, reason: "search-failed" });
			if (result.ok) throw new Error("expected deadline failure");
			expect(result.message).toContain("exceeded 100ms");
		} finally {
			now.mockRestore();
		}
	});

	it("passes configured exclusions to the index without dropping state-directory exclusions", async () => {
		const excluded = ["C:\\docs\\private", "C:\\docs\\secret.txt"];
		const { client } = fakeClient(
			[
				{ code: 8, stderr: "Everything IPC not found" },
				{ code: 0, stdout: "1.4.1.1032" },
				{ code: 0 },
				{ code: 0, stdout: "2" },
			],
			excluded,
		);
		expect(await client.index()).toMatchObject({ ok: true });
		const ini = readFileSync(join(root, ".autorag", "everything", "Everything.ini"), "utf8");
		const exclusionLine = ini.split("\r\n").find((line) => line.startsWith("exclude_folders="));
		for (const path of [join(root, ".autorag"), join(root, "docs", ".autorag"), ...excluded]) {
			expect(exclusionLine).toContain(`"${path.replace(/\\/g, "\\\\")}"`);
		}
	});

	it("reports not-running instead of launching when no instance answers a search", async () => {
		// Starting Everything (and waiting for it to index) belongs to refresh.
		const { client, launched } = fakeClient([{ code: 8, stderr: "Error 8: Everything IPC not found." }]);
		const result = await client.search({ query: "a" });
		expect(result).toMatchObject({ ok: false, reason: "not-running" });
		expect(launched).toHaveLength(0);
	});

	it("surfaces ES exit status and stderr verbatim when a search fails", async () => {
		const { client } = fakeClient([
			{ code: 0, stdout: "1.4.1.1032\r\n" },
			{ code: 4, stderr: "Error 4: Expected switch parameter." },
		]);
		const result = await client.search({ query: "x" });
		expect(result.ok).toBe(false);
		if (result.ok) throw new Error("expected failure");
		expect(result.message).toContain("exit 4");
		expect(result.message).toContain("Error 4: Expected switch parameter.");
	});

	it("reports a startup failure with the last ES error when the instance never answers", async () => {
		const { client } = fakeClient(
			Array.from({ length: 500 }, () => ({ code: 8, stderr: "Error 8: Everything IPC not found." })),
		);
		const result = await client.index();
		expect(result.ok).toBe(false);
		if (result.ok) throw new Error("expected failure");
		expect(result.message).toContain("Error 8: Everything IPC not found.");
	});

	it("restarts a running instance with the rewritten folder config and waits for the indexed count", async () => {
		const { client, calls, launched } = fakeClient([
			{ code: 0, stdout: "1.4.1.1032\r\n" },
			{ code: 0 },
			{ code: 0, stdout: "1.4.1.1032\r\n" },
			{ code: 0 },
			{ code: 0, stdout: "3\r\n" },
		]);
		const result = await client.index();
		expect(result).toEqual({ ok: true, indexedFolders: [join(root, "docs")], indexedItems: 3 });
		expect(calls.map((call) => call.args[2])).toEqual([
			"-get-everything-version",
			"-exit",
			"-get-everything-version",
			"-save-db",
			"-get-result-count",
		]);
		expect(launched).toHaveLength(1);
	});

	it("does nothing on non-Windows platforms", async () => {
		const client = new EverythingClient({ root, folders: [root], platform: "linux" });
		expect(client.isSupported()).toBe(false);
		expect(await client.search({ query: "a" })).toMatchObject({ ok: false, reason: "unsupported-platform" });
	});

	it("never installs on a cold search and still installs on the following refresh", async () => {
		const { bundleDir, manifest } = await writeBundle();
		const calls: Array<{ command: string; args: readonly string[] }> = [];
		let launches = 0;
		const client = new EverythingClient({
			root,
			folders: [join(root, "docs")],
			platform: "win32",
			resolveBinaries: (mode) =>
				ensureEverythingBinaries({ root, platform: "win32", arch: "x64", bundleDir, manifest, mode }),
			run: async (command, args) => {
				calls.push({ command, args });
				const stdout = args.includes("-get-everything-version")
					? "1.4.1.1032\r\n"
					: args.includes("-json")
						? '[{"filename":"C:\\\\docs\\\\a.txt","size":1,"date_modified":"2026-10-01T00:00:00"}]'
						: "0\r\n";
				return { code: 0, stdout, stderr: "" };
			},
			launch: () => {
				launches += 1;
			},
		});

		// Cold query: nothing extracted, no process started, actionable failure.
		const cold = await client.search({ query: "a" });
		expect(cold).toMatchObject({ ok: false, reason: "not-installed" });
		if (cold.ok) throw new Error("expected failure");
		expect(cold.message).toContain("autorag refresh");
		expect(calls).toHaveLength(0);
		expect(launches).toBe(0);
		expect(existsSync(join(root, ".autorag", "everything"))).toBe(false);

		// The miss did not poison refresh: index still builds, starts, and indexes.
		expect(await client.index()).toMatchObject({ ok: true });
		expect(launches).toBe(1);
		expect(existsSync(join(root, ".autorag", "everything", "1.4.1.1032", "x64", "es.exe"))).toBe(true);

		// A warm query now reads only the verified cache.
		expect(await client.search({ query: "a" })).toEqual({
			ok: true,
			results: [{ path: "C:\\docs\\a.txt", type: "file", size: 1, dateModified: "2026-10-01T00:00:00" }],
		});
	});

	it("stop never installs binaries just to stop a non-running instance", async () => {
		const { bundleDir, manifest } = await writeBundle();
		const calls: string[][] = [];
		const client = new EverythingClient({
			root,
			folders: [root],
			platform: "win32",
			resolveBinaries: (mode) =>
				ensureEverythingBinaries({ root, platform: "win32", arch: "x64", bundleDir, manifest, mode }),
			run: async (_command, args) => {
				calls.push([...args]);
				return { code: 0, stdout: "1.4.1.1032\r\n", stderr: "" };
			},
			launch: () => {},
		});
		await client.stop();
		expect(calls).toHaveLength(0);
		expect(existsSync(join(root, ".autorag", "everything"))).toBe(false);
	});

	it("a query through the default resolver writes nothing to the workspace cache", async () => {
		const client = new EverythingClient({ root, folders: [root], platform: "win32" });
		expect((await client.search({ query: "a" })).ok).toBe(false);
		expect(existsSync(join(root, ".autorag"))).toBe(false);
	});
});
