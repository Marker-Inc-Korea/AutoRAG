import { arch as osArch, platform as osPlatform, release as osRelease } from "node:os";
import { getShellConfig } from "@earendil-works/pi-coding-agent";
import { currentDateAddendum } from "./current-date.ts";

const OS_NAMES: Readonly<Record<string, string>> = { darwin: "macOS", win32: "Windows", linux: "Linux" };

export interface EnvironmentInfo {
	readonly cwd: string;
	readonly platform: string;
	readonly arch: string;
	readonly release: string;
	readonly shell: string | undefined;
}

function resolveBashShell(): string | undefined {
	try {
		return getShellConfig().shell;
	} catch {
		return undefined;
	}
}

export function environmentAddendum(info: EnvironmentInfo): string {
	const os = OS_NAMES[info.platform] ?? info.platform;
	const shell =
		info.shell === undefined
			? "no shell could be found, so the `bash` tool will fail"
			: `the \`bash\` tool runs commands in ${info.shell}`;
	return `\n\n<environment>\nOS: ${os} (${info.platform} ${info.release}, ${info.arch}).\nShell: ${shell}.\nWorking directory: ${info.cwd} (relative paths resolve against it).\n</environment>`;
}

export function runtimeContextAddendum(cwd: string, now: Date = new Date()): string {
	return (
		environmentAddendum({
			cwd,
			platform: osPlatform(),
			arch: osArch(),
			release: osRelease(),
			shell: resolveBashShell(),
		}) + currentDateAddendum(now)
	);
}
