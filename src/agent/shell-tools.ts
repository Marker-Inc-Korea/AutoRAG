import { createRequire } from "node:module";

interface PiShellConfigModule {
	readonly getShellConfig: (customShellPath?: string) => { readonly shell: string };
	readonly getPowerShellConfig: () => { readonly shell: string };
}

let cachedPiShellModule: PiShellConfigModule | undefined;

function loadPiShellModule(): PiShellConfigModule {
	cachedPiShellModule ??= createRequire(import.meta.url)("@earendil-works/pi-coding-agent") as PiShellConfigModule;
	return cachedPiShellModule;
}

export type ShellToolName = "bash" | "powershell";

export const ALL_PI_BUILTIN_TOOL_NAMES = ["read", "bash", "powershell", "edit", "write", "grep", "find", "ls"] as const;

const BASE_BUILTIN_TOOL_NAMES = ["read", "bash", "edit", "write", "grep", "find", "ls"] as const;

export interface AvailableShells {
	readonly platform: NodeJS.Platform;
	readonly bash: string | undefined;
	readonly powershell: string | undefined;
}

export interface ShellDetectionOptions {
	readonly platform?: NodeJS.Platform;
	readonly customShellPath?: string;
	readonly resolveBash?: (customShellPath?: string) => string | undefined;
	readonly resolvePowerShell?: () => string | undefined;
}

function defaultResolveBash(customShellPath?: string): string | undefined {
	try {
		return loadPiShellModule().getShellConfig(customShellPath).shell;
	} catch {
		return undefined;
	}
}

function defaultResolvePowerShell(): string | undefined {
	try {
		return loadPiShellModule().getPowerShellConfig().shell;
	} catch {
		return undefined;
	}
}

export function detectAvailableShells(options: ShellDetectionOptions = {}): AvailableShells {
	const platform = options.platform ?? process.platform;
	const resolveBash = options.resolveBash ?? defaultResolveBash;
	const resolvePowerShell = options.resolvePowerShell ?? defaultResolvePowerShell;
	const bash = resolveBash(options.customShellPath);
	const powershell = platform === "win32" ? resolvePowerShell() : undefined;
	return { platform, bash, powershell };
}

export function resolveShellToolNames(options: ShellDetectionOptions = {}): readonly ShellToolName[] {
	const platform = options.platform ?? process.platform;
	if (platform !== "win32") return ["bash"];
	const shells = detectAvailableShells(options);
	if (shells.powershell !== undefined && shells.bash !== undefined) return ["powershell", "bash"];
	if (shells.powershell !== undefined) return ["powershell"];
	if (shells.bash !== undefined) return ["bash"];
	return ["powershell"];
}

export function replaceBashWithPlatformShells(
	tools: readonly string[],
	options: ShellDetectionOptions = {},
): readonly string[] {
	if (!tools.includes("bash")) return [...tools];
	const shells = resolveShellToolNames(options);
	const out: string[] = [];
	const seen = new Set<string>();
	for (const tool of tools) {
		const expanded = tool === "bash" ? shells : [tool];
		for (const name of expanded) {
			if (seen.has(name)) continue;
			seen.add(name);
			out.push(name);
		}
	}
	return out;
}

export function resolveBuiltinToolNames(options: ShellDetectionOptions = {}): readonly string[] {
	return replaceBashWithPlatformShells(BASE_BUILTIN_TOOL_NAMES, options);
}
