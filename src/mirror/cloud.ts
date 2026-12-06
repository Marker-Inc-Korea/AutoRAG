import { setTimeout as sleepFor } from "node:timers/promises";
import { type CloudFileProbe, type CloudProvider, defaultCloudProbe } from "../filesystem/cloud-placeholder.ts";

export const DEFAULT_CLOUD_MAX_FILES = 200;

export const DEFAULT_CLOUD_MAX_BYTES = 512 * 1024 * 1024;

export const DEFAULT_CLOUD_EVICT_RETRIES = 3;

export const DEFAULT_CLOUD_EVICT_BACKOFF_MS = 500;

export interface CloudGateOptions {
	readonly probe?: CloudFileProbe;
	readonly maxFiles?: number;
	readonly maxBytes?: number;
	readonly evictAfterParse?: boolean;
	readonly evictRetries?: number;
	readonly evictBackoffMs?: number;
	readonly sleep?: (ms: number) => Promise<void>;
}

export type CloudReleaseResult = { readonly ok: true } | { readonly ok: false; readonly message: string };

export type CloudDecision =
	| { readonly kind: "local" }
	| { readonly kind: "download" }
	| { readonly kind: "skip"; readonly provider: CloudProvider | undefined }
	| { readonly kind: "next-batch" };

const LOCAL: CloudDecision = { kind: "local" };

export class CloudGate {
	private readonly probe: CloudFileProbe | undefined;
	private readonly maxFiles: number;
	private readonly maxBytes: number;
	private readonly evictRetries: number;
	private readonly evictBackoffMs: number;
	private readonly sleep: (ms: number) => Promise<void>;
	private readonly providerByDirectory = new Map<string, Promise<CloudProvider | undefined>>();
	private placeholders: ReadonlySet<string> = new Set();
	private downloadedFiles = 0;
	private downloadedBytes = 0;
	readonly evictAfterParse: boolean;

	constructor(options: CloudGateOptions = {}) {
		this.probe = options.probe ?? defaultCloudProbe();
		this.maxFiles = options.maxFiles ?? DEFAULT_CLOUD_MAX_FILES;
		this.maxBytes = options.maxBytes ?? DEFAULT_CLOUD_MAX_BYTES;
		this.evictAfterParse = options.evictAfterParse !== false;
		this.evictRetries = Math.max(0, options.evictRetries ?? DEFAULT_CLOUD_EVICT_RETRIES);
		this.evictBackoffMs = options.evictBackoffMs ?? DEFAULT_CLOUD_EVICT_BACKOFF_MS;
		this.sleep = options.sleep ?? (async (ms) => void (await sleepFor(ms)));
	}

	async classify(paths: readonly string[]): Promise<void> {
		if (this.probe === undefined || paths.length === 0) return;
		this.placeholders = await this.probe.datalessAmong(paths);
	}

	isPlaceholder(path: string): boolean {
		return this.placeholders.has(path);
	}

	startBatch(): void {
		this.downloadedFiles = 0;
		this.downloadedBytes = 0;
	}

	async decide(path: string, sizeBytes: number, directory: string): Promise<CloudDecision> {
		if (this.probe === undefined || !this.placeholders.has(path)) return LOCAL;
		const provider = await this.providerIn(directory, path);
		if (!this.probe.canRelease(provider)) return { kind: "skip", provider };
		const overFiles = this.downloadedFiles >= this.maxFiles;
		const overBytes = this.downloadedFiles > 0 && this.downloadedBytes + sizeBytes > this.maxBytes;
		if (overFiles || overBytes) return { kind: "next-batch" };
		this.downloadedFiles += 1;
		this.downloadedBytes += sizeBytes;
		return { kind: "download" };
	}

	async release(path: string): Promise<CloudReleaseResult> {
		const probe = this.probe;
		if (probe === undefined) return { ok: true };
		let result = await probe.evict(path);
		for (let retry = 0; !result.ok && retry < this.evictRetries; retry += 1) {
			if (this.evictBackoffMs > 0) await this.sleep(this.evictBackoffMs * 2 ** retry);
			result = await probe.evict(path);
		}
		if (result.ok) return result;
		const attempts = this.evictRetries + 1;
		return {
			ok: false,
			message: `${result.message} (gave up after ${attempts} attempt${attempts === 1 ? "" : "s"})`,
		};
	}

	private providerIn(directory: string, path: string): Promise<CloudProvider | undefined> {
		const probe = this.probe;
		if (probe === undefined) return Promise.resolve(undefined);
		let provider = this.providerByDirectory.get(directory);
		if (provider === undefined) {
			provider = probe.providerOf(path);
			this.providerByDirectory.set(directory, provider);
		}
		return provider;
	}
}
