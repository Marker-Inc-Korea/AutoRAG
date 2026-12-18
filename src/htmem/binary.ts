import { accessSync, constants, existsSync } from "node:fs";
import { delimiter, join } from "node:path";
import { pathEnvValue } from "../process/path-env.ts";

export const HTMEM_BINARY_ENV = "HT_MEM_BIN";

export const HTMEM_INSTALL_HINT =
	"Install the standalone `ht-mem` binary from the `ht-mem-cli` crate (e.g. `cargo install --git https://github.com/vkehfdl1/ht-mem ht-mem-cli --features accelerate,metal` or set HT_MEM_BIN / htmem.binaryPath).";

export class HtMemBinaryMissingError extends Error {
	readonly code = "htmem-binary-missing";

	constructor(detail?: string) {
		super(
			detail
				? `ht-mem binary not found: ${detail}. ${HTMEM_INSTALL_HINT}`
				: `ht-mem binary not found. ${HTMEM_INSTALL_HINT}`,
		);
		this.name = "HtMemBinaryMissingError";
	}
}

export function htMemExecutableName(platform: NodeJS.Platform = process.platform): string {
	return platform === "win32" ? "ht-mem.exe" : "ht-mem";
}

function isExecutable(candidate: string): boolean {
	if (!existsSync(candidate)) return false;
	try {
		accessSync(candidate, constants.X_OK);
		return true;
	} catch {
		return false;
	}
}

export function lookupHtMemInPath(env: NodeJS.ProcessEnv = process.env): string | undefined {
	const pathEnv = pathEnvValue(env);
	if (typeof pathEnv !== "string" || pathEnv.length === 0) return undefined;
	const execName = htMemExecutableName(process.platform);
	for (const dir of pathEnv.split(delimiter)) {
		if (dir.length === 0) continue;
		const candidate = join(dir, execName);
		if (isExecutable(candidate)) return candidate;
	}
	return undefined;
}

export interface ResolveHtMemBinaryOptions {
	readonly workspacePath: string;
	readonly binaryPath?: string;
	readonly env?: NodeJS.ProcessEnv;
}

export function findHtMemBinary(options: ResolveHtMemBinaryOptions): string | undefined {
	const env = options.env ?? process.env;
	if (options.binaryPath !== undefined) {
		return isExecutable(options.binaryPath) ? options.binaryPath : undefined;
	}
	const envBin = env[HTMEM_BINARY_ENV]?.trim();
	if (envBin && isExecutable(envBin)) return envBin;
	const inPath = lookupHtMemInPath(env);
	if (inPath !== undefined) return inPath;
	const cached = join(options.workspacePath, ".autorag", "bin", htMemExecutableName(process.platform));
	if (isExecutable(cached)) return cached;
	return undefined;
}

export function resolveHtMemBinary(options: ResolveHtMemBinaryOptions): string {
	const resolved = findHtMemBinary(options);
	if (resolved !== undefined) return resolved;
	if (options.binaryPath !== undefined) {
		throw new HtMemBinaryMissingError(`configured path ${options.binaryPath} is missing or not executable`);
	}
	throw new HtMemBinaryMissingError();
}
