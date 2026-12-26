import { arch as osArch, platform as osPlatform, release as osRelease } from "node:os";
import { currentDateAddendum } from "./current-date.ts";
import { detectAvailableShells } from "./shell-tools.ts";

const OS_NAMES: Readonly<Record<string, string>> = { darwin: "macOS", win32: "Windows", linux: "Linux" };

export interface EnvironmentInfo {
	readonly cwd: string;
	readonly platform: string;
	readonly arch: string;
	readonly release: string;
	readonly shell: string | undefined;
	readonly powershell?: string | undefined;
}

function describeShells(shell: string | undefined, powershell: string | undefined): string {
	if (powershell !== undefined && shell !== undefined) {
		return `the \`powershell\` tool runs commands in ${powershell}, and the \`bash\` tool runs commands in ${shell}`;
	}
	if (powershell !== undefined) {
		return `the \`powershell\` tool runs commands in ${powershell} (no bash shell is installed; use \`powershell\`)`;
	}
	if (shell !== undefined) {
		return `the \`bash\` tool runs commands in ${shell}`;
	}
	return "no shell could be found, so shell tools will fail";
}

export function environmentAddendum(info: EnvironmentInfo): string {
	const os = OS_NAMES[info.platform] ?? info.platform;
	const shell = describeShells(info.shell, info.powershell);
	return `\n\n<environment>\nOS: ${os} (${info.platform} ${info.release}, ${info.arch}).\nShell: ${shell}.\nWorking directory: ${info.cwd} (relative paths resolve against it).\n</environment>`;
}

export function runtimeContextAddendum(cwd: string, now: Date = new Date()): string {
	const platform = osPlatform();
	const detected = detectAvailableShells({ platform });
	return (
		environmentAddendum({
			cwd,
			platform,
			arch: osArch(),
			release: osRelease(),
			shell: detected.bash,
			powershell: detected.powershell,
		}) + currentDateAddendum(now)
	);
}
