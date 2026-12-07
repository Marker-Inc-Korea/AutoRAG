import { accessSync, constants, existsSync } from "node:fs";
import { delimiter, join } from "node:path";
import { pathEnvValue } from "../process/path-env.ts";
import { minSyncBinaryMissingError, minSyncInstallFailedError, minSyncOutdatedError } from "./errors.ts";
import { type EnsureMinSyncBinaryOptions, ensureMinSyncBinary, executableName } from "./installer.ts";
import { type OutdatedMinSyncBinary, outdatedMinSyncVersion } from "./version.ts";

export interface ResolveMinSyncBinaryOptions {
	readonly root: string;
	readonly binaryPath?: string;
	readonly autoInstall?: boolean;
	readonly installer?: Omit<EnsureMinSyncBinaryOptions, "root">;
	readonly install?: boolean;
}

export function lookupMinSyncInPath(env: NodeJS.ProcessEnv, outdated?: OutdatedMinSyncBinary[]): string | undefined {
	const pathEnv = pathEnvValue(env);
	if (typeof pathEnv !== "string" || pathEnv.length === 0) return undefined;
	const execName = executableName(process.platform);
	for (const dir of pathEnv.split(delimiter)) {
		if (dir.length === 0) continue;
		const candidate = join(dir, execName);
		try {
			accessSync(candidate, constants.X_OK);
		} catch {
			continue;
		}
		const version = outdatedMinSyncVersion(candidate);
		if (version === undefined) return candidate;
		outdated?.push({ path: candidate, version });
	}
	return undefined;
}

export async function resolveMinSyncBinary(options: ResolveMinSyncBinaryOptions): Promise<string> {
	if (options.binaryPath && existsSync(options.binaryPath)) return options.binaryPath;
	if (options.binaryPath !== undefined) throw minSyncBinaryMissingError();
	const outdated: OutdatedMinSyncBinary[] = [];
	const pathBinary = lookupMinSyncInPath(process.env, outdated);
	if (pathBinary) return pathBinary;
	const cachedBinary = join(options.root, ".autorag", "bin", executableName(process.platform));
	if (existsSync(cachedBinary)) {
		const version = outdatedMinSyncVersion(cachedBinary);
		if (version === undefined) return cachedBinary;
		outdated.push({ path: cachedBinary, version });
	}
	if ((options.autoInstall ?? true) && options.install !== false) {
		try {
			const installed = await ensureMinSyncBinary({ ...options.installer, root: options.root });
			return installed.binaryPath;
		} catch (error) {
			throw minSyncInstallFailedError(error, options.installer?.platform);
		}
	}
	throw outdated.length > 0 ? minSyncOutdatedError(outdated) : minSyncBinaryMissingError();
}

export function isMinSyncBinaryMissing(options: Pick<ResolveMinSyncBinaryOptions, "root" | "binaryPath">): boolean {
	if (options.binaryPath !== undefined) return !existsSync(options.binaryPath);
	if (lookupMinSyncInPath(process.env) !== undefined) return false;
	const cachedBinary = join(options.root, ".autorag", "bin", executableName(process.platform));
	return !existsSync(cachedBinary) || outdatedMinSyncVersion(cachedBinary) !== undefined;
}
