import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { Worker } from "node:worker_threads";
import { abortReason } from "../process/abort-reason.ts";
import type { DefaultParserRegistryOptions } from "./defaults.ts";
import { ParseError, ParseIsolationError } from "./errors.ts";
import type { ParseInput, ParseOutput } from "./types.ts";

export const DEFAULT_PARSE_FILE_TIMEOUT_MS = 120_000;

export const ISOLATED_PARSER_NAMES: ReadonlySet<string> = new Set(["kordoc", "spreadsheet", "csv", "pptx", "eml"]);
export const NON_KORDOC_ISOLATED_PARSER_NAMES: ReadonlySet<string> = new Set(["spreadsheet", "csv", "pptx", "eml"]);

export interface WorkerParserOptions {
	readonly languages?: DefaultParserRegistryOptions["languages"];
	readonly ocr?: DefaultParserRegistryOptions["ocr"];
	readonly images?: DefaultParserRegistryOptions["images"];
	readonly kordoc?: { readonly ocr?: boolean | "force" };
}

export interface ParseWorkerRequest {
	readonly id: number;
	readonly parserName: string;
	readonly virtualPath: string;
	readonly sourcePath?: string;
	readonly bytes: Uint8Array;
}

export type ParseWorkerResponse =
	| { readonly id: number; readonly ok: true; readonly output: ParseOutput }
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
	readonly workerUrl?: URL;
}

export class IsolatedParseRunner {
	readonly #options: IsolatedParseRunnerOptions;
	readonly #fileTimeoutMs: number;
	#worker: Worker | undefined;
	#nextId = 0;
	#tail: Promise<unknown> = Promise.resolve();

	constructor(options: IsolatedParseRunnerOptions) {
		this.#options = options;
		this.#fileTimeoutMs = options.fileTimeoutMs ?? DEFAULT_PARSE_FILE_TIMEOUT_MS;
	}

	parse(parserName: string, input: ParseInput, signal?: AbortSignal): Promise<ParseOutput> {
		const run = this.#tail.then(() => this.#run(parserName, input, signal));
		this.#tail = run.then(
			() => undefined,
			() => undefined,
		);
		return run;
	}

	async close(): Promise<void> {
		const worker = this.#worker;
		this.#worker = undefined;
		await worker?.terminate();
	}

	#run(parserName: string, input: ParseInput, signal: AbortSignal | undefined): Promise<ParseOutput> {
		return new Promise((resolve, reject) => {
			if (signal?.aborted) {
				reject(abortReason(signal));
				return;
			}
			const worker = this.#worker ?? this.#spawn();
			const id = ++this.#nextId;
			const lost = (code: ParseIsolationError["code"], message: string): void => {
				settle();
				this.#discard(worker);
				reject(new ParseError(parserName, input.virtualPath, new ParseIsolationError(code, message)));
			};
			const onMessage = (response: ParseWorkerResponse): void => {
				if (response.id !== id) return;
				settle();
				if (response.ok) {
					resolve(response.output);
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
				settle();
				this.#discard(worker);
				reject(abortReason(signal as AbortSignal));
			};
			const timer = setTimeout(() => {
				lost(
					"PARSE_TIMEOUT",
					`parse exceeded the ${this.#fileTimeoutMs}ms per-file deadline and its worker was terminated`,
				);
			}, this.#fileTimeoutMs);
			const settle = (): void => {
				clearTimeout(timer);
				signal?.removeEventListener("abort", onAbort);
				worker.off("message", onMessage);
				worker.off("error", onError);
				worker.off("exit", onExit);
			};
			worker.on("message", onMessage);
			worker.on("error", onError);
			worker.on("exit", onExit);
			signal?.addEventListener("abort", onAbort, { once: true });
			const request: ParseWorkerRequest = {
				id,
				parserName,
				virtualPath: input.virtualPath,
				...(input.sourcePath === undefined ? {} : { sourcePath: input.sourcePath }),
				bytes: input.bytes,
			};
			worker.postMessage(request);
		});
	}

	#spawn(): Worker {
		const worker = new Worker(this.#options.workerUrl ?? defaultWorkerUrl(), {
			workerData: this.#options.parserOptions,
			...(this.#options.maxHeapMb === undefined
				? {}
				: { resourceLimits: { maxOldGenerationSizeMb: this.#options.maxHeapMb } }),
		});
		worker.unref();
		const forget = (): void => {
			if (this.#worker === worker) this.#worker = undefined;
		};
		worker.on("error", forget);
		worker.on("exit", forget);
		this.#worker = worker;
		return worker;
	}

	#discard(worker: Worker): void {
		if (this.#worker === worker) this.#worker = undefined;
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
