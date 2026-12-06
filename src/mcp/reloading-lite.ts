import { statSync } from "node:fs";
import { resolveConfigPath } from "../cli/config.ts";
import type { AutoRAGLite } from "../core.ts";

export interface ReloadingLiteOptions {
	readonly create: () => AutoRAGLite;
	readonly signature: () => string;
	readonly onError?: (error: Error) => void;
}

export function createReloadingLite(options: ReloadingLiteOptions): AutoRAGLite {
	let attempted = options.signature();
	let current = options.create();

	const sync = (): AutoRAGLite => {
		const next = options.signature();
		if (next === attempted) return current;
		attempted = next;
		try {
			current = options.create();
		} catch (error) {
			options.onError?.(error instanceof Error ? error : new Error(String(error)));
		}
		return current;
	};

	return new Proxy({} as AutoRAGLite, {
		get(_target, property) {
			const runtime = sync();
			const value: unknown = Reflect.get(runtime, property, runtime);
			return typeof value === "function" ? value.bind(runtime) : value;
		},
		has(_target, property) {
			return property in sync();
		},
	});
}

export function configSignature(env: NodeJS.ProcessEnv = process.env): string {
	const { configPath, legacyPath } = resolveConfigPath({ flags: {}, env });
	return [configPath, legacyPath].map((path) => (path === undefined ? "-" : fingerprint(path))).join("|");
}

function fingerprint(path: string): string {
	try {
		const stats = statSync(path);
		return `${stats.ino}:${stats.size}:${stats.mtimeMs}`;
	} catch {
		return "absent";
	}
}
