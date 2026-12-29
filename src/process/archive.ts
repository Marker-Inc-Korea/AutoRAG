import { win32 } from "node:path";
import { spawnProcess } from "../minsync/process.ts";
import { getEnvEntry } from "./controlled-env.ts";

export function tarCommand(env: NodeJS.ProcessEnv = process.env, platform: NodeJS.Platform = process.platform): string {
	if (platform !== "win32") return "tar";
	return win32.join(getEnvEntry(env, "SystemRoot", platform) ?? "C:\\Windows", "System32", "tar.exe");
}

export async function extractArchive(archive: string, directory: string): Promise<void> {
	const result = await spawnProcess(tarCommand(), ["-xf", archive, "-C", directory], directory);
	if (!result.ok) throw new Error(result.stderr.trim() || `Could not extract ${archive}`);
}
