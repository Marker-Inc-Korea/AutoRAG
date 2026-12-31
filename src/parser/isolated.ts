import { existsSync, mkdtempSync } from "node:fs";
import { rm } from "node:fs/promises";
import { tmpdir, totalmem } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { Worker } from "node:worker_threads";
import { abortReason } from "../process/abort-reason.ts";
import type { DefaultParserRegistryOptions } from "./defaults.ts";
import { ParseError, ParseIsolationError } from "./errors.ts";
import type { ParseInput, ParseOutput } from "./types.ts";

export const DEFAULT_PARSE_FILE_TIMEOUT_MS = 120_000;
export const DEFAULT_MAX_FILES_PER_WORKER = 100;
export const DEFAULT_PARSE_WORKER_IDLE_MS = 30_000;

const GIB = 1024 ** 3;

export function resolveDefaultParseWorkerMaxHeapMb(totalMemoryBytes: number = totalmem()): number {
	if (totalMemoryBytes <= 8 * GIB) return 512;
	if (totalMemoryBytes <= 16 * GIB) return 1024;
	return 1536;
}

export const ISOLATED_PARSER_NAMES: ReadonlySet<string> = new Set([
	"kordoc",
	"spreadsheet",
	"csv",
	"sqlite",
	"pptx",
	"eml",
	"html",
]);
export const NON_KORDOC_ISOLATED_PARSER_NAMES: ReadonlySet<string> = new Set([
	"spreadsheet",
	"csv",
	"sqlite",
	"pptx",
	"eml",
	"html",
]);

export interface WorkerParserOptions {
	readonly languages?: DefaultParserRegistryOptions["languages"];
	readonly ocr?: DefaultParserRegistryOptions["ocr"];
	readonly images?: DefaultParserRegistryOptions["images"];
	readonly kordoc?: { readonly ocr?: boolean | "force" };
}

export interface ParseWorkerRequest {
	readonly scratchRoot?: string;
	readonly id: number;
	readonly parserName: string;
	readonly virtualPath: string;
	readonly sourcePath?: string;
	readonly bytes?: Uint8Array;
	readonly readFromSourcePath?: boolean;
	readonly transientRetries?: number;
	readonly transientBackoffMs?: number;
}

export type ParseWorkerResponse =
	| { readonly id: number; readonly ok: true; readonly output: ParseOutput }
	| {
			readonly id: number;
			readonly ok: false;
			readonly kind: "read-error";
			readonly code?: string;
			readonly message: string;
			readonly stack?: string;
	  }
	| {
			readonly id: number;
			readonly ok: false;
			readonly kind: "parse-error";
			readonly parserName: string;
			readonly message: string;
			readonly stack?: string;
	  }
	| {
			readonly id: number;
			readonly ok: false;
			readonly kind: "error";
			readonly message: string;
			readonly stack?: string;
	  };

export class ParseWorkerReadError extends Error {
	readonly code: string | undefined;

	constructor(message: string, code?: string, stack?: string) {
		super(message);
		this.name = "ParseWorkerReadError";
		this.code = code;
		if (stack !== undefined) this.stack = stack;
	}
}

export function isolatedParserNames(options: DefaultParserRegistryOptions): ReadonlySet<string> {
	const kordoc = options.kordoc;
	if (kordoc?.parse !== undefined || typeof kordoc?.ocr === "function") return NON_KORDOC_ISOLATED_PARSER_NAMES;
	return ISOLATED_PARSER_NAMES;
}

export function workerParserOptions(options: DefaultParserRegistryOptions): WorkerParserOptions {
	const kordoc = options.kordoc;
	const kordocOcr = typeof kordoc?.ocr === "function" ? undefined : kordoc?.ocr;
	return {
		...(options.languages === undefined ? {} : { languages: options.languages }),
		...(options.ocr === undefined ? {} : { ocr: options.ocr }),
		...(options.images === undefined ? {} : { images: options.images }),
		...(kordocOcr === undefined ? {} : { kordoc: { ocr: kordocOcr } }),
	};
}

export function validateIsolationOptions(
	options: Pick<DefaultParserRegistryOptions, "fileTimeoutMs" | "maxHeapMb">,
): void {
	for (const key of ["fileTimeoutMs", "maxHeapMb"] as const) {
		const value = options[key];
		if (value !== undefined && !(Number.isFinite(value) && value > 0)) {
			throw new RangeError(`parserOptions.${key} must be a positive number, received ${String(value)}`);
		}
	}
}

export interface IsolatedParseRunnerOptions {
	readonly parserOptions: WorkerParserOptions;
	readonly fileTimeoutMs?: number;
	readonly maxHeapMb?: number;
	readonly maxFilesPerWorker?: number;
	readonly idleTimeoutMs?: number;
	readonly workerUrl?: URL;
}

export interface IsolatedParseCallOptions {
	readonly readFromSourcePath?: boolean;
	readonly transientRetries?: number;
	readonly transientBackoffMs?: number;
}

export class IsolatedParseRunner {
	readonly #options: IsolatedParseRunnerOptions;
	readonly #fileTimeoutMs: number;
	readonly #maxHeapMb: number;
	readonly #maxFilesPerWorker: number;
	readonly #idleTimeoutMs: number;
	#worker: Worker | undefined;
	readonly #scratchRoots = new WeakMap<Worker, string>();
	readonly #cleanups = new Set<Promise<void>>();
	#handledByWorker = 0;
	#spawnCount = 0;
	#inFlight = 0;
	#idleTimer: ReturnType<typeof setTimeout> | undefined;
	#nextId = 0;
	#tail: Promise<unknown> = Promise.resolve();

	constructor(options: IsolatedParseRunnerOptions) {
		this.#options = options;
		this.#fileTimeoutMs = options.fileTimeoutMs ?? DEFAULT_PARSE_FILE_TIMEOUT_MS;
		this.#maxHeapMb = options.maxHeapMb ?? resolveDefaultParseWorkerMaxHeapMb();
		this.#maxFilesPerWorker = Math.max(1, Math.floor(options.maxFilesPerWorker ?? DEFAULT_MAX_FILES_PER_WORKER));
		this.#idleTimeoutMs = Math.max(0, Math.floor(options.idleTimeoutMs ?? DEFAULT_PARSE_WORKER_IDLE_MS));
	}

	get workerSpawnCount(): number {
		return this.#spawnCount;
	}

	get hasLiveWorker(): boolean {
		return this.#worker !== undefined;
	}

	parse(
		parserName: string,
		input: ParseInput,
		signal?: AbortSignal,
		callOptions?: IsolatedParseCallOptions,
	): Promise<ParseOutput> {
		const run = this.#tail.then(() => this.#run(parserName, input, signal, callOptions));
		this.#tail = run.then(
			() => undefined,
			() => undefined,
		);
		return run;
	}

	async close(): Promise<void> {
		this.#clearIdleTimer();
		const worker = this.#worker;
		this.#worker = undefined;
		this.#handledByWorker = 0;
		await Promise.all([worker?.terminate(), ...this.#cleanups]);
	}

	#scratchRoot(worker: Worker): string {
		const existing = this.#scratchRoots.get(worker);
		if (existing !== undefined) return existing;
		const root = mkdtempSync(join(tmpdir(), "autorag-worker-"));
		this.#scratchRoots.set(worker, root);
		const exited = new Promise<void>((resolve) => worker.once("exit", () => resolve()));
		const cleanup = exited.then(() => rm(root, { recursive: true, force: true, maxRetries: 3 }));
		this.#cleanups.add(cleanup);
		void cleanup.then(
			() => this.#cleanups.delete(cleanup),
			(error) => process.emitWarning(error),
		);
		return root;
	}

	#clearIdleTimer(): void {
		if (this.#idleTimer !== undefined) {
			clearTimeout(this.#idleTimer);
			this.#idleTimer = undefined;
		}
	}

	#scheduleIdleCleanup(): void {
		this.#clearIdleTimer();
		if (this.#idleTimeoutMs <= 0 || this.#worker === undefined || this.#inFlight > 0) return;
		const worker = this.#worker;
		const timer = setTimeout(() => {
			this.#idleTimer = undefined;
			if (this.#inFlight === 0 && this.#worker === worker) {
				this.#discard(worker);
			}
		}, this.#idleTimeoutMs);
		timer.unref?.();
		this.#idleTimer = timer;
	}

	#run(
		parserName: string,
		input: ParseInput,
		signal: AbortSignal | undefined,
		callOptions: IsolatedParseCallOptions | undefined,
	): Promise<ParseOutput> {
		return new Promise((resolve, reject) => {
			if (signal?.aborted) {
				reject(abortReason(signal));
				return;
			}
			this.#clearIdleTimer();
			const worker = this.#worker ?? this.#spawn();
			const scratchRoot = parserName === "sqlite" ? this.#scratchRoot(worker) : undefined;
			this.#inFlight += 1;
			const id = ++this.#nextId;
			let settled = false;
			const finish = (): void => {
				if (settled) return;
				settled = true;
				this.#inFlight = Math.max(0, this.#inFlight - 1);
				clearTimeout(timer);
				signal?.removeEventListener("abort", onAbort);
				worker.off("message", onMessage);
				worker.off("error", onError);
				worker.off("exit", onExit);
			};
			const lost = (code: ParseIsolationError["code"], message: string): void => {
				finish();
				this.#discard(worker);
				reject(new ParseError(parserName, input.virtualPath, new ParseIsolationError(code, message)));
			};
			const onMessage = (response: ParseWorkerResponse): void => {
				if (response.id !== id) return;
				finish();
				this.#handledByWorker += 1;
				if (this.#handledByWorker >= this.#maxFilesPerWorker && this.#worker === worker) {
					this.#discard(worker);
				} else {
					this.#scheduleIdleCleanup();
				}
				if (response.ok) {
					resolve(response.output);
				} else if (response.kind === "read-error") {
					reject(new ParseWorkerReadError(response.message, response.code, response.stack));
				} else if (response.kind === "parse-error") {
					reject(
						new ParseError(
							response.parserName,
							input.virtualPath,
							Object.assign(
								new Error(response.message),
								response.stack === undefined ? {} : { stack: response.stack },
							),
						),
					);
				} else {
					reject(
						Object.assign(
							new Error(response.message),
							response.stack === undefined ? {} : { stack: response.stack },
						),
					);
				}
			};
			const onError = (error: Error & { code?: string }): void => {
				if (error.code === "ERR_WORKER_OUT_OF_MEMORY") {
					lost("WORKER_OOM", `parse worker ran out of memory: ${error.message}`);
				} else {
					lost("WORKER_CRASHED", `parse worker crashed: ${error.message}`);
				}
			};
			const onExit = (code: number): void => {
				lost("WORKER_CRASHED", `parse worker exited with code ${code} before returning a result`);
			};
			const onAbort = (): void => {
				finish();
				this.#discard(worker);
				reject(abortReason(signal as AbortSignal));
			};
			const timer = setTimeout(() => {
				lost(
					"PARSE_TIMEOUT",
					`parse exceeded the ${this.#fileTimeoutMs}ms per-file deadline and its worker was terminated`,
				);
			}, this.#fileTimeoutMs);
			worker.on("message", onMessage);
			worker.on("error", onError);
			worker.on("exit", onExit);
			signal?.addEventListener("abort", onAbort, { once: true });
			const readFromSourcePath = callOptions?.readFromSourcePath === true && input.sourcePath !== undefined;
			const request: ParseWorkerRequest = {
				...(scratchRoot === undefined ? {} : { scratchRoot }),
				id,
				parserName,
				virtualPath: input.virtualPath,
				...(input.sourcePath === undefined ? {} : { sourcePath: input.sourcePath }),
				...(readFromSourcePath
					? {
							readFromSourcePath: true,
							...(callOptions?.transientRetries === undefined
								? {}
								: { transientRetries: callOptions.transientRetries }),
							...(callOptions?.transientBackoffMs === undefined
								? {}
								: { transientBackoffMs: callOptions.transientBackoffMs }),
						}
					: { bytes: input.bytes }),
			};
			worker.postMessage(request);
		});
	}

	#spawn(): Worker {
		const worker = new Worker(this.#options.workerUrl ?? defaultWorkerUrl(), {
			workerData: this.#options.parserOptions,
			resourceLimits: { maxOldGenerationSizeMb: this.#maxHeapMb },
		});
		worker.unref();
		const forget = (): void => {
			if (this.#worker === worker) {
				this.#worker = undefined;
				this.#handledByWorker = 0;
				this.#clearIdleTimer();
			}
		};
		worker.on("error", forget);
		worker.on("exit", forget);
		this.#worker = worker;
		this.#handledByWorker = 0;
		this.#spawnCount += 1;
		return worker;
	}

	#discard(worker: Worker): void {
		if (this.#worker === worker) {
			this.#worker = undefined;
			this.#handledByWorker = 0;
			this.#clearIdleTimer();
		}
		void worker.terminate();
	}
}

export function findDefaultParseWorkerUrl(): URL | undefined {
	const here = dirname(fileURLToPath(import.meta.url));
	for (const candidate of [
		join(here, "parse-worker.ts"),
		join(here, "parser", "parse-worker.js"),
		join(here, "..", "parser", "parse-worker.js"),
	]) {
		if (existsSync(candidate)) return pathToFileURL(candidate);
	}
	return undefined;
}

function defaultWorkerUrl(): URL {
	const found = findDefaultParseWorkerUrl();
	if (found !== undefined) return found;
	const here = dirname(fileURLToPath(import.meta.url));
	throw new Error(`The AutoRAG parse worker entry was not found near ${here}.`);
}
