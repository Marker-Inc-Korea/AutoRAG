import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { afterEach, describe, expect, it } from "vitest";
import { loadAutomations } from "../../src/automation/config.ts";
import { runExt } from "../../src/cli/commands/ext.ts";
import type { CommandContext } from "../../src/cli/commands/types.ts";
import {
	activateWatchExtension,
	executeWatchExtension,
	installExtensionFromLocal,
	listInstalledExtensionActions,
	runExtensionAction,
	verifyExtensionActionInSandbox,
} from "../../src/extensions/index.ts";

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
	const dir = mkdtempSync(join(tmpdir(), prefix));
	tempDirs.push(dir);
	return dir;
}

afterEach(() => {
	while (tempDirs.length > 0) {
		rmSync(tempDirs.pop()!, { recursive: true, force: true });
	}
});

async function invokeExtCli(
	positionals: readonly string[],
	flags: Record<string, string | boolean>,
	cwd: string,
	repeatedFlags?: Record<string, string[]>,
): Promise<{ code: number; stdout: string; stderr: string }> {
	const out: string[] = [];
	const err: string[] = [];
	const ctx: CommandContext = {
		positionals: [...positionals],
		flags,
		...(repeatedFlags !== undefined ? { repeatedFlags } : {}),
		json: flags.json === true,
		debug: false,
		cwd,
		stdout: (line) => out.push(line),
		stderr: (line) => err.push(line),
		promptYesNo: async () => true,
	};
	const code = await runExt(ctx);
	return { code, stdout: out.join("\n"), stderr: err.join("\n") };
}

describe("automation extension runtime and autorag ext CLI", () => {
	it("materializes watch templates into automations.json and executes watch + action + sandbox diff", async () => {
		const home = makeTempDir("autorag-auto-ext-home-");
		const watchDir = makeTempDir("autorag-auto-ext-watch-");
		const extDir = resolve("examples/extensions/inbox-organizer");

		await installExtensionFromLocal(extDir, { home });
		const actions = listInstalledExtensionActions({ home });
		expect(actions.map((a) => a.qualifiedId)).toEqual(["ext:inbox-organizer:document-inventory"]);

		const activated = activateWatchExtension({
			extensionId: "inbox-organizer",
			templateId: "sort-by-type-and-month",
			paths: [watchDir],
			home,
			selfCommand: [process.execPath, "autorag.js"],
		});
		const rules = loadAutomations(join(home, "automations.json"));
		expect(rules.some((r) => r.id === activated.automation.id)).toBe(true);

		const sampleNote = join(watchDir, "meeting-notes.md");
		writeFileSync(sampleNote, "# Weekly Sync\n\n- Action item 1\n");

		const dryRun = await runExtensionAction({
			extensionId: "inbox-organizer",
			actionId: "document-inventory",
			paths: [sampleNote],
			dryRun: true,
			home,
		});
		expect(dryRun.ok).toBe(true);
		expect(dryRun.output).toContain("meeting-notes.md");
		expect(existsSync(join(watchDir, "inventory-outline.md"))).toBe(false);

		const verified = await verifyExtensionActionInSandbox({
			extensionId: "inbox-organizer",
			actionId: "document-inventory",
			paths: [sampleNote],
			home,
		});
		expect(verified.ok).toBe(true);
		expect(verified.diff.created.some((f) => f.path === "inventory-outline.md")).toBe(true);
		expect(existsSync(join(watchDir, "inventory-outline.md"))).toBe(false);

		const watchExec = await executeWatchExtension({
			extensionId: "inbox-organizer",
			templateId: "sort-by-type-and-month",
			files: [sampleNote],
			home,
		});
		expect(watchExec.exitCode).toBe(0);
		expect(existsSync(sampleNote)).toBe(false);
		expect(watchExec.stdout).toContain("Organized");
	});

	it("runs autorag ext search/info/install/list/configure/disable/enable/update/remove/create against a real registry.json", async () => {
		const home = makeTempDir("autorag-cli-ext-home-");
		const regOut = makeTempDir("autorag-cli-ext-reg-");
		const scaffoldRoot = makeTempDir("autorag-cli-ext-scaffold-");
		execFileSync(process.execPath, [
			resolve("scripts/extensions/build-registry.mjs"),
			resolve("examples/extensions"),
			regOut,
		]);
		const registryUrl = pathToFileURL(join(regOut, "registry.json")).toString();

		const prevHome = process.env.AUTORAG_HOME;
		process.env.AUTORAG_HOME = home;
		try {
			const caps = await invokeExtCli(["capabilities"], { json: true }, scaffoldRoot);
			expect(caps.code).toBe(0);
			expect(JSON.parse(caps.stdout).apiVersion).toBe(1);

			const searchRes = await invokeExtCli(
				["search", "canvas"],
				{ json: true, registry: registryUrl },
				scaffoldRoot,
			);
			expect(searchRes.code).toBe(0);
			const searchJson = JSON.parse(searchRes.stdout);
			expect(searchJson.results.map((r: { entry: { id: string } }) => r.entry.id)).toEqual(["canvas-lms"]);

			const installNoYes = await invokeExtCli(
				["install", "canvas-lms"],
				{ json: true, registry: registryUrl },
				scaffoldRoot,
			);
			expect(installNoYes.code).toBe(1);

			const installOk = await invokeExtCli(
				["install", "canvas-lms"],
				{ json: true, yes: true, registry: registryUrl },
				scaffoldRoot,
			);
			expect(installOk.code).toBe(0);
			const installed = JSON.parse(installOk.stdout);
			expect(installed.record.id).toBe("canvas-lms");
			expect(installed.record.source.type).toBe("registry");

			const listRes = await invokeExtCli(["list"], { json: true }, scaffoldRoot);
			expect(listRes.code).toBe(0);
			expect(JSON.parse(listRes.stdout).extensions.length).toBe(1);

			const cfgRes = await invokeExtCli(["configure", "canvas-lms"], { json: true }, scaffoldRoot, {
				set: ["baseUrl=https://school.instructure.com"],
			});
			expect(cfgRes.code).toBe(0);
			expect(JSON.parse(cfgRes.stdout).record.config.baseUrl).toBe("https://school.instructure.com");

			const disableRes = await invokeExtCli(["disable", "canvas-lms"], { json: true }, scaffoldRoot);
			expect(disableRes.code).toBe(0);
			expect(JSON.parse(disableRes.stdout).record.enabled).toBe(false);

			const enableRes = await invokeExtCli(["enable", "canvas-lms"], { json: true }, scaffoldRoot);
			expect(enableRes.code).toBe(0);
			expect(JSON.parse(enableRes.stdout).record.enabled).toBe(true);

			const updateRes = await invokeExtCli(
				["update", "canvas-lms"],
				{ json: true, registry: registryUrl },
				scaffoldRoot,
			);
			expect(updateRes.code).toBe(0);
			expect(JSON.parse(updateRes.stdout).results[0].updated).toBe(false);

			const removeRes = await invokeExtCli(["remove", "canvas-lms"], { json: true }, scaffoldRoot);
			expect(removeRes.code).toBe(0);

			const createRes = await invokeExtCli(
				["create", "my-custom-sync"],
				{ json: true, kind: "datasource", output: join(scaffoldRoot, "my-custom-sync") },
				scaffoldRoot,
			);
			expect(createRes.code).toBe(0);
			const createdDir = JSON.parse(createRes.stdout).dir;
			expect(existsSync(join(createdDir, "extension.json"))).toBe(true);
			const rawManifest = JSON.parse(readFileSync(join(createdDir, "extension.json"), "utf8"));
			expect(rawManifest.id).toBe("my-custom-sync");
		} finally {
			if (prevHome === undefined) delete process.env.AUTORAG_HOME;
			else process.env.AUTORAG_HOME = prevHome;
			mkdirSync(scaffoldRoot, { recursive: true });
		}
	});
});
