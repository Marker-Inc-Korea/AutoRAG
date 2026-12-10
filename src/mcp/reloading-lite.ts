import { statSync } from "node:fs";
import { resolveConfigPath } from "../cli/config.ts";
import type { AutoRAGLite } from "../core.ts";

export interface ReloadingLiteOptions {
	readonly create: () => AutoRAGLite;
	readonly signature: () => string;
	readonly onError?: (error: Error) => void;
}

interface RuntimeState {
	readonly runtime: AutoRAGLite;
	active: number;
	retired: boolean;
	disposing: boolean;
	readonly done: Promise<void>;
	finish: () => void;
}

export function createReloadingLite(options: ReloadingLiteOptions): AutoRAGLite {
	const stateFor = (runtime: AutoRAGLite): RuntimeState => {
		let finish = (): void => {};
		const done = new Promise<void>((resolve) => {
			finish = resolve;
		});
		return { runtime, active: 0, retired: false, disposing: false, done, finish };
	};
	let attempted = options.signature();
	let current = stateFor(options.create());
	let closed = false;
	const retired = new Set<RuntimeState>();
	const report = (error: unknown): void =>
		options.onError?.(error instanceof Error ? error : new Error(String(error)));
	const reap = (state: RuntimeState): void => {
		if (!state.retired || state.active !== 0 || state.disposing) return;
		state.disposing = true;
		void Promise.resolve()
			.then(() => state.runtime.dispose?.())
			.catch(report)
			.finally(() => {
				retired.delete(state);
				state.finish();
			});
	};
	const retire = (state: RuntimeState): void => {
		state.retired = true;
		retired.add(state);
		reap(state);
	};
	const sync = (): RuntimeState => {
		if (closed) throw new Error("AutoRAGLite is disposed");
		const next = options.signature();
		if (next === attempted) return current;
		attempted = next;
		try {
			const replacement = stateFor(options.create());
			const previous = current;
			current = replacement;
			retire(previous);
		} catch (error) {
			report(error);
		}
		return current;
	};
	const dispose = async (): Promise<void> => {
		if (!closed) {
			closed = true;
			retire(current);
		}
		await Promise.all([...retired].map((state) => state.done));
	};
	return new Proxy({} as AutoRAGLite, {
		get(_target, property) {
			if (property === "dispose") return dispose;
			const state = sync();
			const value: unknown = Reflect.get(state.runtime, property, state.runtime);
			if (typeof value !== "function") return value;
			return (...args: unknown[]): unknown => {
				if (state.retired) throw new Error("AutoRAGLite runtime was retired");
				state.active += 1;
				const release = (): void => {
					state.active -= 1;
					reap(state);
				};
				try {
					const result: unknown = Reflect.apply(value, state.runtime, args);
					if (
						result !== null &&
						typeof result === "object" &&
						"then" in result &&
						typeof result.then === "function"
					)
						return Promise.resolve(result).finally(release);
					release();
					return result;
				} catch (error) {
					release();
					throw error;
				}
			};
		},
		has(_target, property) {
			return property === "dispose" || property in sync().runtime;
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
