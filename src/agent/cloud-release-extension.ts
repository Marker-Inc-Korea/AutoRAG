import { type Dirent, readdirSync, type Stats, statSync } from "node:fs";
import { isAbsolute, join } from "node:path";
import { setTimeout as sleepFor } from "node:timers/promises";
import type { ExtensionAPI, ExtensionFactory } from "@earendil-works/pi-coding-agent";
import {
	type CloudEvictResult,
	type CloudFileProbe,
	type CloudRoot,
	canonicalPath,
	isPathInside,
} from "../filesystem/cloud-placeholder.ts";
import { DEFAULT_CLOUD_EVICT_BACKOFF_MS, DEFAULT_CLOUD_EVICT_RETRIES } from "../mirror/cloud.ts";

export const DEFAULT_CLOUD_RELEASE_CHILD_CAP = 500;

const WORD = /"([^"]*)"|'([^']*)'|(\S+)/g;

export function absolutePathsIn(value: unknown): string[] {
	const found: string[] = [];
	const visit = (node: unknown): void => {
		if (typeof node === "string") {
			if (isAbsolute(node)) found.push(node);
			for (const match of node.matchAll(WORD)) {
				const word = match[1] ?? match[2] ?? match[3];
				if (word !== undefined && isAbsolute(word)) found.push(word);
			}
			return;
		}
		if (Array.isArray(node)) {
			for (const item of node) visit(item);
			return;
		}
		if (node !== null && typeof node === "object") {
			for (const item of Object.values(node)) visit(item);
		}
	};
	visit(value);
	return found;
}

export interface CloudReleaseExtensionOptions {
	readonly probe?: CloudFileProbe;
	readonly cloudRoots?: () => Promise<readonly CloudRoot[]>;
	readonly childCap?: number;
	readonly evictRetries?: number;
	readonly evictBackoffMs?: number;
	readonly sleep?: (ms: number) => Promise<void>;
	readonly log?: (message: string) => void;
}

export function createCloudReleaseExtension(options: CloudReleaseExtensionOptions): ExtensionFactory {
	return (pi: ExtensionAPI): void => {
		const probe = options.probe;
		if (probe === undefined) return;
		const childCap = Math.max(0, options.childCap ?? DEFAULT_CLOUD_RELEASE_CHILD_CAP);
		const evictRetries = Math.max(0, options.evictRetries ?? DEFAULT_CLOUD_EVICT_RETRIES);
		const evictBackoffMs = options.evictBackoffMs ?? DEFAULT_CLOUD_EVICT_BACKOFF_MS;
		const sleep = options.sleep ?? (async (ms) => void (await sleepFor(ms)));
		const log = options.log ?? ((message: string) => process.stderr.write(`[cloud-release] ${message}\n`));

		let rootsPromise: Promise<readonly string[]> | undefined;
		const releasableRoots = async (): Promise<readonly string[]> => {
			if (options.cloudRoots === undefined) return [];
			rootsPromise ??= options
				.cloudRoots()
				.then((roots) =>
					roots
						.filter((root) => root.kind === "file-provider" || root.kind === "cloud-files")
						.map((root) => canonicalPath(root.path)),
				)
				.catch(() => []);
			return rootsPromise;
		};

		let watched = new Set<string>();

		const underRoot = (path: string, roots: readonly string[]): boolean =>
			roots.some((root) => isPathInside(path, root));

		const candidatesFrom = async (input: unknown): Promise<string[]> => {
			const roots = await releasableRoots();
			if (roots.length === 0) return [];
			const files: string[] = [];
			let children = 0;
			for (const candidate of absolutePathsIn(input)) {
				const path = canonicalPath(candidate);
				if (!underRoot(path, roots)) continue;
				let stats: Stats;
				try {
					stats = statSync(path);
				} catch {
					continue;
				}
				if (!stats.isDirectory()) {
					files.push(path);
					continue;
				}
				let entries: Dirent[];
				try {
					entries = readdirSync(path, { withFileTypes: true });
				} catch {
					continue;
				}
				for (const entry of entries) {
					if (children >= childCap) break;
					if (entry.isDirectory()) continue;
					const child = canonicalPath(join(path, entry.name));
					if (!underRoot(child, roots)) continue;
					files.push(child);
					children += 1;
				}
			}
			return files;
		};

		const remember = async (files: readonly string[]): Promise<void> => {
			if (files.length === 0) return;
			try {
				const dataless = await probe.datalessAmong(files);
				for (const file of files) if (dataless.has(file)) watched.add(file);
			} catch {}
		};

		const release = async (path: string): Promise<CloudEvictResult> => {
			let result = await probe.evict(path);
			for (let retry = 0; !result.ok && retry < evictRetries; retry += 1) {
				if (evictBackoffMs > 0) await sleep(evictBackoffMs * 2 ** retry);
				result = await probe.evict(path);
			}
			return result;
		};

		pi.on("agent_start", () => {
			watched = new Set();
		});

		pi.on("tool_call", async (event) => {
			try {
				await remember(await candidatesFrom(event.input));
			} catch {}
		});

		pi.on("tool_result", async (event) => {
			try {
				const roots = await releasableRoots();
				if (roots.length === 0) return;
				const text = event.content
					.filter((item) => item.type === "text")
					.map((item) => item.text)
					.join("\n");
				const files = absolutePathsIn(text)
					.map((path) => canonicalPath(path))
					.filter((path) => underRoot(path, roots));
				await remember(files);
			} catch {}
		});

		pi.on("agent_end", async () => {
			const files = [...watched];
			watched = new Set();
			if (files.length === 0) return;
			let dataless: ReadonlySet<string>;
			try {
				dataless = await probe.datalessAmong(files);
			} catch {
				return;
			}
			for (const file of files) {
				if (dataless.has(file)) continue;
				try {
					const provider = await probe.providerOf(file);
					if (!probe.canRelease(provider)) continue;
					const result = await release(file);
					if (!result.ok) log(`could not release ${file}: ${result.message}`);
				} catch (error) {
					log(`could not release ${file}: ${error instanceof Error ? error.message : String(error)}`);
				}
			}
		});
	};
}
