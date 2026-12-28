import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { type AutomationDaemonHandle, startAutomationDaemon } from "../../src/automation/daemon.ts";
import {
	automationServiceDescriptor,
	getAutomationStatus,
	installAutomationService,
	parseWindowsWhoamiSid,
	renderLaunchdPlist,
	renderSystemdUnit,
	renderWindowsTaskLauncherJs,
	renderWindowsTaskXml,
	uninstallAutomationService,
} from "../../src/automation/service.ts";

let root: string;
let userHome: string;
let autoragHome: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-automation-service-"));
	userHome = join(root, "user");
	autoragHome = join(userHome, ".autorag");
	mkdirSync(autoragHome, { recursive: true });
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

describe("automationServiceDescriptor", () => {
	it("uses the canonical label for the default ~/.autorag home and a suffixed label for isolated homes", () => {
		const env = { HOME: userHome };
		const def = automationServiceDescriptor({ platform: "darwin", home: autoragHome, env });
		expect(def.id).toBe("com.autorag.automate");
		expect(def.definitionPath).toBe(join(userHome, "Library", "LaunchAgents", "com.autorag.automate.plist"));

		const custom = automationServiceDescriptor({ platform: "darwin", home: join(root, "qa-home"), env });
		expect(custom.id).toMatch(/^com\.autorag\.automate-[0-9a-f]{8}$/);
	});

	it("places systemd user units under XDG_CONFIG_HOME when set", () => {
		const xdg = join(root, "xdg");
		const desc = automationServiceDescriptor({
			platform: "linux",
			home: autoragHome,
			env: { HOME: userHome, XDG_CONFIG_HOME: xdg },
		});
		expect(desc.definitionPath).toBe(join(xdg, "systemd", "user", "autorag-automate.service"));
	});
});

describe("service definition renderers", () => {
	it("escapes XML special characters in launchd plist and Windows Task XML", () => {
		const spec = {
			id: "com.autorag.automate",
			nodePath: "/opt/node & co/bin/node",
			cliEntry: "/opt/app <1>/dist/cli/index.js",
			envFilePath: "/tmp/a&b/service.env",
			logPath: "/tmp/a&b/daemon.log",
			home: "/tmp/a&b",
			pathEnv: "/usr/local/bin:/usr/bin",
		};
		const plist = renderLaunchdPlist(spec);
		expect(plist).toContain("/opt/node &amp; co/bin/node");
		expect(plist).toContain("/opt/app &lt;1&gt;/dist/cli/index.js");
		expect(plist).toContain("<key>SuccessfulExit</key>");

		const xml = renderWindowsTaskXml({
			...spec,
			launcherPath: "/tmp/a&b/com.autorag.automate.js",
		});
		expect(xml).toContain("<ExecutionTimeLimit>PT0S</ExecutionTimeLimit>");
		expect(xml).toContain("<MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>");
		expect(xml).toContain("<Command>wscript.exe</Command>");
		expect(xml).toContain("<Arguments>//B //Nologo &quot;/tmp/a&amp;b/com.autorag.automate.js&quot;</Arguments>");
		expect(xml).not.toContain("/opt/node &amp; co/bin/node");
	});

	it("renders a pure-ASCII WScript JScript launcher that hides the daemon window and preserves non-ASCII paths", () => {
		const launcher = renderWindowsTaskLauncherJs({
			id: "AutoRAG-Automate",
			nodePath: "C:\\Program Files\\Dazzi\\resources\\tools\\node\\node.exe",
			cliEntry: "C:\\Program Files\\Dazzi\\resources\\tools\\librarian\\dist\\cli\\index.js",
			envFilePath: "C:\\Users\\이지현\\.autorag\\automations\\service.env",
			logPath: "C:\\Users\\이지현\\.autorag\\automations\\daemon.log",
			home: "C:\\Users\\이지현\\.autorag",
			pathEnv: "C:\\Windows\\System32",
		});
		expect(/^[\x00-\x7f]+$/u.test(launcher)).toBe(true);
		expect(launcher).toContain('new ActiveXObject("WScript.Shell")');
		expect(launcher).toContain(", 0, true)");
		expect(launcher).toContain("WScript.Quit(");
		expect(launcher).toContain("\\uc774\\uc9c0\\ud604");
		expect(launcher).not.toContain("cmd.exe");
		expect(launcher).not.toContain("powershell");
		const commandLine = launcher.split(/\r?\n/u).find((line) => line.startsWith("var command = "));
		const parsedCommand = JSON.parse(commandLine?.slice("var command = ".length, -1) ?? '""') as string;
		expect(parsedCommand).toBe(
			'"C:\\Program Files\\Dazzi\\resources\\tools\\node\\node.exe" "--env-file=C:\\Users\\이지현\\.autorag\\automations\\service.env" "C:\\Program Files\\Dazzi\\resources\\tools\\librarian\\dist\\cli\\index.js" automate daemon',
		);
	});

	it("scopes Windows LogonTrigger and Principal to windowsUserId for non-admin registration", () => {
		const xml = renderWindowsTaskXml({
			id: "AutoRAG-Automate",
			nodePath: "C:\\Program Files\\nodejs\\node.exe",
			cliEntry: "C:\\Users\\demo\\cli.js",
			envFilePath: "C:\\Users\\demo\\.autorag\\automations\\service.env",
			logPath: "C:\\Users\\demo\\.autorag\\automations\\daemon.log",
			launcherPath: "C:\\Users\\demo\\.autorag\\automations\\AutoRAG-Automate.js",
			home: "C:\\Users\\demo\\.autorag",
			pathEnv: "C:\\Windows\\System32",
			windowsUserId: "S-1-5-21-12345-67890-1001",
		});
		expect(xml).toContain("<UserId>S-1-5-21-12345-67890-1001</UserId>");
		expect(xml).toContain("<LogonType>InteractiveToken</LogonType>");
		expect(xml).toContain("<RunLevel>LeastPrivilege</RunLevel>");
		expect(xml).toContain("<Command>wscript.exe</Command>");
		expect(xml).toContain(
			"<Arguments>//B //Nologo &quot;C:\\Users\\demo\\.autorag\\automations\\AutoRAG-Automate.js&quot;</Arguments>",
		);
	});

	it("parses the user SID from whoami /user /fo csv /nh including non-ASCII usernames", () => {
		expect(parseWindowsWhoamiSid('"DESKTOP-XYZ\\이지현","S-1-5-21-3255120666-2228135398-1015284855-1001"\r\n')).toBe(
			"S-1-5-21-3255120666-2228135398-1015284855-1001",
		);
		expect(parseWindowsWhoamiSid("unexpected output")).toBeUndefined();
	});

	it("quotes paths with spaces in systemd ExecStart and Environment", () => {
		const unit = renderSystemdUnit({
			id: "autorag-automate",
			nodePath: "/opt/my node/bin/node",
			cliEntry: "/home/u/My App/cli.js",
			envFilePath: "/home/u/My App/service.env",
			logPath: "/home/u/My App/daemon.log",
			home: "/home/u/My App",
			pathEnv: "/usr/local/bin:/usr/bin",
		});
		expect(unit).toContain(
			'ExecStart="/opt/my node/bin/node" "--env-file=/home/u/My App/service.env" "/home/u/My App/cli.js" automate daemon',
		);
		expect(unit).toContain("Restart=on-failure");
	});
});

describe("installAutomationService / uninstallAutomationService / getAutomationStatus", () => {
	it("writes the service definition, invokes the platform controller, and cleans up on uninstall", async () => {
		const calls: Array<{ cmd: string; args: readonly string[] }> = [];
		const exec = async (cmd: string, args: readonly string[]) => {
			calls.push({ cmd, args });
			return { code: 0, stdout: "", stderr: "" };
		};
		const env = { HOME: userHome, PATH: "/custom/bin:/usr/bin" };

		const installed = await installAutomationService({
			platform: "darwin",
			home: autoragHome,
			env,
			selfCommand: ["/usr/local/bin/node", "/app/dist/cli/index.js"],
			exec,
			waitForRunningMs: 0,
		});
		expect(installed.running).toBe(false);
		expect(existsSync(installed.definitionPath)).toBe(true);
		expect(existsSync(installed.envFilePath)).toBe(true);
		expect(readFileSync(installed.envFilePath, "utf8")).toContain(`AUTORAG_HOME=${autoragHome}`);
		expect(calls.map((c) => `${c.cmd} ${c.args[0]}`)).toEqual(["launchctl bootout", "launchctl bootstrap"]);

		writeFileSync(
			join(autoragHome, "automations.json"),
			JSON.stringify({ automations: [{ id: "inbox", paths: [userHome], run: ["node", "-e", "0"] }] }),
		);
		const status = getAutomationStatus({ platform: "darwin", home: autoragHome, env });
		expect(status.service.installed).toBe(true);
		expect(status.service.running).toBe(false);
		expect(status.automations).toHaveLength(1);
		expect(status.automations[0]?.id).toBe("inbox");

		await uninstallAutomationService({ platform: "darwin", home: autoragHome, env, exec });
		expect(existsSync(installed.definitionPath)).toBe(false);
		expect(existsSync(installed.envFilePath)).toBe(false);
	});

	it("reports running once the started daemon holds its lock", async () => {
		const env = { HOME: userHome, PATH: "/usr/bin" };
		let daemon: AutomationDaemonHandle | undefined;
		const exec = async (_cmd: string, args: readonly string[]) => {
			if (args[0] === "bootstrap") daemon = await startAutomationDaemon({ home: autoragHome, env });
			return { code: 0, stdout: "", stderr: "" };
		};
		try {
			const installed = await installAutomationService({
				platform: "darwin",
				home: autoragHome,
				env,
				selfCommand: ["/usr/local/bin/node", "/app/dist/cli/index.js"],
				exec,
				waitForRunningMs: 2000,
			});
			expect(installed.running).toBe(true);
		} finally {
			await daemon?.stop();
		}
	});

	it("resolves the current user SID on Windows and writes a hidden WScript launcher and least-privilege Task XML", async () => {
		const calls: Array<{ cmd: string; args: readonly string[] }> = [];
		const exec = async (cmd: string, args: readonly string[]) => {
			calls.push({ cmd, args });
			if (cmd === "whoami") {
				return { code: 0, stdout: '"DESKTOP\\이지현","S-1-5-21-111-222-1001"\r\n', stderr: "" };
			}
			return { code: 0, stdout: "", stderr: "" };
		};
		const installed = await installAutomationService({
			platform: "win32",
			home: autoragHome,
			env: { USERPROFILE: userHome, PATH: "C:\\Windows\\System32" },
			selfCommand: ["C:\\Program Files\\nodejs\\node.exe", "C:\\app\\cli.js"],
			exec,
			waitForRunningMs: 0,
		});
		expect(installed.launcherPath).toBe(join(autoragHome, "automations", "AutoRAG-Automate.js"));
		expect(existsSync(installed.launcherPath!)).toBe(true);
		const launcher = readFileSync(installed.launcherPath!, "utf8");
		expect(/^[\x00-\x7f]+$/u.test(launcher)).toBe(true);
		expect(launcher).toContain('new ActiveXObject("WScript.Shell")');
		expect(readFileSync(installed.envFilePath, "utf8")).toContain(`AUTORAG_DAEMON_LOG=${installed.logPath}`);
		const xml = readFileSync(installed.definitionPath, "utf16le");
		expect(xml).toContain("<UserId>S-1-5-21-111-222-1001</UserId>");
		expect(xml).toContain("<LogonType>InteractiveToken</LogonType>");
		expect(xml).toContain("<RunLevel>LeastPrivilege</RunLevel>");
		expect(xml).toContain("<Command>wscript.exe</Command>");
		expect(xml).toContain(`//B //Nologo &quot;${installed.launcherPath}&quot;`);
		expect(calls.map((c) => `${c.cmd} ${c.args[0]}`)).toEqual(["whoami /user", "schtasks /Create", "schtasks /Run"]);

		const lockDir = join(autoragHome, "automations", "daemon.lock");
		mkdirSync(lockDir, { recursive: true });
		writeFileSync(
			join(lockDir, "owner-live.json"),
			JSON.stringify({ token: "t1", pid: 424242, createdAt: Date.now() }),
		);
		calls.length = 0;

		await uninstallAutomationService({
			platform: "win32",
			home: autoragHome,
			env: { USERPROFILE: userHome, PATH: "C:\\Windows\\System32" },
			exec,
		});
		expect(existsSync(installed.definitionPath)).toBe(false);
		expect(existsSync(installed.envFilePath)).toBe(false);
		expect(existsSync(installed.launcherPath!)).toBe(false);
		expect(calls.map((c) => `${c.cmd} ${c.args.join(" ")}`)).toEqual([
			"schtasks /End /TN AutoRAG-Automate",
			"schtasks /Delete /TN AutoRAG-Automate /F",
			"taskkill /PID 424242 /T /F",
		]);
	});

	it("stops a previously installed Windows task and daemon process when reinstalling", async () => {
		const calls: Array<{ cmd: string; args: readonly string[] }> = [];
		const exec = async (cmd: string, args: readonly string[]) => {
			calls.push({ cmd, args });
			if (cmd === "whoami") {
				return { code: 0, stdout: '"DESKTOP\\hana","S-1-5-21-111-222-1001"\r\n', stderr: "" };
			}
			return { code: 0, stdout: "", stderr: "" };
		};
		const env = { USERPROFILE: userHome, PATH: "C:\\Windows\\System32" };
		const automationsDir = join(autoragHome, "automations");
		const lockDir = join(automationsDir, "daemon.lock");
		mkdirSync(lockDir, { recursive: true });
		writeFileSync(join(automationsDir, "AutoRAG-Automate.xml"), "<Task/>", "utf16le");
		writeFileSync(
			join(lockDir, "owner-old.json"),
			JSON.stringify({ token: "old", pid: 919191, createdAt: Date.now() }),
		);

		await installAutomationService({
			platform: "win32",
			home: autoragHome,
			env,
			selfCommand: ["C:\\Program Files\\nodejs\\node.exe", "C:\\app\\cli.js"],
			exec,
			waitForRunningMs: 0,
		});
		expect(calls.map((c) => `${c.cmd} ${c.args[0]}`)).toEqual([
			"whoami /user",
			"schtasks /End",
			"taskkill /PID",
			"schtasks /Create",
			"schtasks /Run",
		]);
	});
});
