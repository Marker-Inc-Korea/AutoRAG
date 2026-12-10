import { type ChildProcessWithoutNullStreams, spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { createInterface, type Interface } from "node:readline";
import { fileURLToPath } from "node:url";

import type { RetrievalMethod, RetrievalMethodDescriptor, RetrievalOptions, RetrievalResult } from "./types.ts";

export interface MultiVectorMethodOptions {
	enabled?: boolean;
	python: string;
	workspace?: string;
	config: string;
	name?: string;
	type?: "vector" | "visual";
	refreshIndex?: string;
	refreshIndexes?: string[];
	progressive?: boolean;
	attachImages?: boolean;
	maxImages?: number;
	timeoutMs?: number;
}

export interface NormalizedMultiVectorOptions extends MultiVectorMethodOptions {
	enabled: true;
	workspace: string;
	attachImages: boolean;
	progressive: boolean;
	maxImages: number;
	timeoutMs: number;
}

export interface MultiVectorRetrievalOptions extends RetrievalOptions {
	indexNames?: readonly string[];
	querySessionId?: string;
}

function indexNames(value: unknown, label: string): string[] {
	if (
		!Array.isArray(value) ||
		value.length === 0 ||
		value.length > 64 ||
		value.some((name) => typeof name !== "string" || name.trim().length === 0 || name.length > 256) ||
		new Set(value).size !== value.length
	)
		throw new Error(`${label} must contain 1 to 64 unique nonempty strings of at most 256 characters`);
	return [...value] as string[];
}

function querySession(value: unknown): string {
	if (typeof value !== "string" || value.trim().length === 0 || value.length > 128)
		throw new Error("querySessionId must be a nonempty string of at most 128 characters");
	return value;
}

export function findPackagedMultiVectorWorkspace(moduleUrl = import.meta.url): string | undefined {
	let directory = dirname(fileURLToPath(moduleUrl));
	for (let depth = 0; depth < 6; depth += 1) {
		const candidate = join(directory, "scripts", "multivector");
		if (existsSync(join(candidate, "multivector", "__main__.py"))) return candidate;
		const parent = dirname(directory);
		if (parent === directory) break;
		directory = parent;
	}
	return undefined;
}

export function normalizeMultiVectorOptions(
	raw: unknown,
	basePath = process.cwd(),
): NormalizedMultiVectorOptions | false {
	if (raw === undefined || raw === false) return false;
	if (typeof raw !== "object" || raw === null || Array.isArray(raw))
		throw new Error("multiVector must be false or an object");
	const record = raw as Record<string, unknown>;
	if (record.enabled !== undefined && typeof record.enabled !== "boolean")
		throw new Error("multiVector.enabled must be a boolean");
	if (record.enabled === false) return false;
	const text = (key: string, required: boolean): string | undefined => {
		const value = record[key];
		if (value === undefined && !required) return undefined;
		if (typeof value !== "string" || value.trim().length === 0)
			throw new Error(`multiVector.${key} must be a nonempty string`);
		return value;
	};
	const positive = (key: string, fallback: number): number => {
		const value = record[key] ?? fallback;
		if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 1)
			throw new Error(`multiVector.${key} must be a positive integer`);
		return value;
	};
	const python = text("python", true) as string;
	const configuredWorkspace = text("workspace", false);
	const moduleRoot = configuredWorkspace ?? findPackagedMultiVectorWorkspace();
	if (moduleRoot === undefined)
		throw new Error("Bundled multi-vector backend not found; configure multiVector.workspace");
	const workspace = resolve(basePath, moduleRoot);
	const config = resolve(workspace, text("config", true) as string);
	const name = text("name", false);
	const refreshIndex = text("refreshIndex", false);
	const refreshIndexes =
		record.refreshIndexes === undefined ? undefined : indexNames(record.refreshIndexes, "multiVector.refreshIndexes");
	if (refreshIndex !== undefined && refreshIndexes !== undefined)
		throw new Error("multiVector.refreshIndex and refreshIndexes are mutually exclusive");
	if (record.progressive !== undefined && typeof record.progressive !== "boolean")
		throw new Error("multiVector.progressive must be a boolean");
	const timeoutMs = positive("timeoutMs", 300000);
	if (timeoutMs > 2147483647) throw new Error("multiVector.timeoutMs must not exceed 2147483647");
	if (record.type !== undefined && record.type !== "visual" && record.type !== "vector")
		throw new Error("multiVector.type must be visual or vector");
	if (record.attachImages !== undefined && typeof record.attachImages !== "boolean")
		throw new Error("multiVector.attachImages must be a boolean");
	return {
		enabled: true,
		python,
		workspace,
		config,
		attachImages: record.attachImages === true,
		progressive: record.progressive === true,
		maxImages: positive("maxImages", 3),
		timeoutMs,
		...(name === undefined ? {} : { name }),
		...(refreshIndex === undefined ? {} : { refreshIndex }),
		...(refreshIndexes === undefined ? {} : { refreshIndexes }),
		...(record.type === undefined ? {} : { type: record.type }),
	};
}

interface PendingRequest {
	resolve: (value: unknown) => void;
	reject: (error: Error) => void;
	detach: () => void;
}

interface Worker {
	process: ChildProcessWithoutNullStreams;
	reader: Interface;
	pending: Map<number, PendingRequest>;
	stderr: string;
	stopped: boolean;
	reaped: boolean;
	exited: Promise<void>;
	stopTimer?: ReturnType<typeof setTimeout>;
}

function asError(value: unknown): Error {
	return value instanceof Error ? value : new Error(String(value));
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseResults(value: unknown): RetrievalResult[] {
	if (!isRecord(value) || !Array.isArray(value.results)) {
		throw new Error("Multi-vector RPC result must contain a results array");
	}
	return value.results.map((result: unknown) => {
		if (
			!isRecord(result) ||
			typeof result.id !== "string" ||
			typeof result.source !== "string" ||
			typeof result.content !== "string" ||
			typeof result.score !== "number" ||
			!Number.isFinite(result.score) ||
			!isRecord(result.metadata)
		) {
			throw new Error("Multi-vector RPC result has an invalid retrieval result");
		}
		return result as unknown as RetrievalResult;
	});
}

export class MultiVectorMethod implements RetrievalMethod {
	readonly options: NormalizedMultiVectorOptions;
	private worker: Worker | undefined;
	private readonly stoppingWorkers = new Set<Worker>();
	private sequence = 0;
	private closed = false;

	constructor(options: MultiVectorMethodOptions) {
		const normalized = normalizeMultiVectorOptions(options);
		if (normalized === false) throw new Error("Cannot instantiate a disabled multi-vector method");
		this.options = normalized;
	}

	describe(): RetrievalMethodDescriptor {
		return {
			name: this.options.name ?? "multivector",
			type: this.options.type ?? "visual",
			description: "Local Col-style multi-vector MaxSim retrieval",
			status: "active",
			capabilities: ["multi-vector", "late-interaction", "local"],
		};
	}

	async retrieve(query: string, options: MultiVectorRetrievalOptions = {}): Promise<RetrievalResult[]> {
		if (typeof query !== "string" || query.trim().length === 0) {
			throw new Error("query must be a nonempty string");
		}
		const topK = options.topK ?? 10;
		if (!Number.isSafeInteger(topK) || topK <= 0) {
			throw new Error("topK must be a positive integer");
		}
		const selectedIndexes =
			options.indexNames === undefined ? undefined : indexNames(options.indexNames, "indexNames");
		const session = options.querySessionId === undefined ? undefined : querySession(options.querySessionId);
		const result = await this.request(
			{
				op: this.options.progressive && selectedIndexes === undefined ? "search_progressive" : "search",
				query,
				top_k: topK,
				...(options.scope === undefined ? {} : { scope: options.scope }),
				...(selectedIndexes === undefined ? {} : { index_names: selectedIndexes }),
				...(session === undefined ? {} : { query_session: session }),
			},
			options.signal,
		);
		if (isRecord(result) && Array.isArray(result.diagnostics)) {
			for (const diagnostic of result.diagnostics) {
				if (isRecord(diagnostic))
					options.onFallback?.({
						method: this.describe().name,
						fallback: "available-multivector-indexes",
						reason: JSON.stringify(diagnostic),
					});
			}
		}
		return parseResults(result).map((hit) => ({
			...hit,
			metadata: { ...hit.metadata, method: this.describe().name },
		}));
	}

	async refresh(paths: readonly string[], force = false, signal?: AbortSignal): Promise<Record<string, unknown>> {
		if (this.options.refreshIndex === undefined && this.options.refreshIndexes === undefined)
			throw new Error("multiVector.refreshIndex or refreshIndexes is required for explicit refresh");
		const target =
			this.options.refreshIndexes === undefined
				? { name: this.options.refreshIndex }
				: { names: [...this.options.refreshIndexes] };
		const result = await this.request({ op: "refresh", request: { ...target, paths: [...paths], force } }, signal);
		if (!isRecord(result)) throw new Error("Multi-vector refresh result must be an object");
		return result;
	}

	private setReferences(worker: Worker, referenced: boolean): void {
		const action = referenced ? "ref" : "unref";
		worker.process[action]();
		for (const stream of [worker.process.stdin, worker.process.stdout, worker.process.stderr]) {
			const handle = stream as unknown as { ref?: () => void; unref?: () => void };
			handle[action]?.();
		}
	}

	async close(): Promise<void> {
		this.closed = true;
		if (this.worker !== undefined) this.stopWorker(this.worker, new Error("MultiVectorRetriever is closed"));
		await Promise.all([...this.stoppingWorkers].map((worker) => worker.exited));
	}

	private errorWithStderr(worker: Worker, error: Error): Error {
		return worker.stderr.length === 0 ? error : new Error(`${error.message}\n${worker.stderr}`);
	}

	private stopWorker(worker: Worker, error: Error): void {
		if (worker.stopped) return;
		worker.stopped = true;
		if (this.worker === worker) this.worker = undefined;
		worker.reader.close();
		for (const pending of worker.pending.values()) {
			pending.detach();
			pending.reject(error);
		}
		worker.pending.clear();
		worker.process.stdin.destroy();
		if (!worker.reaped) {
			this.stoppingWorkers.add(worker);
			this.setReferences(worker, true);
			worker.stopTimer = setTimeout(() => {
				if (!worker.reaped) worker.process.kill("SIGKILL");
			}, 2000);
			worker.process.kill("SIGTERM");
		}
	}

	private receive(worker: Worker, line: string): void {
		if (worker.stopped) return;
		try {
			const response: unknown = JSON.parse(line);
			if (!isRecord(response) || typeof response.id !== "number") {
				throw new Error("Multi-vector RPC protocol response requires a numeric request id");
			}
			const pending = worker.pending.get(response.id);
			if (pending === undefined) throw new Error(`Multi-vector RPC protocol returned unknown id ${response.id}`);
			if (Object.hasOwn(response, "error")) {
				if (
					!isRecord(response.error) ||
					typeof response.error.type !== "string" ||
					typeof response.error.message !== "string"
				) {
					throw new Error("Multi-vector RPC protocol has an invalid error payload");
				}
				worker.pending.delete(response.id);
				pending.detach();
				pending.reject(
					this.errorWithStderr(worker, new Error(`${response.error.type}: ${response.error.message}`)),
				);
				if (worker.pending.size === 0) this.setReferences(worker, false);
				return;
			}
			if (!Object.hasOwn(response, "result")) throw new Error("Multi-vector RPC protocol response has no result");
			worker.pending.delete(response.id);
			pending.detach();
			pending.resolve(response.result);
			if (worker.pending.size === 0) this.setReferences(worker, false);
		} catch (error) {
			this.stopWorker(
				worker,
				this.errorWithStderr(worker, new Error(`Multi-vector RPC protocol failure: ${asError(error).message}`)),
			);
		}
	}

	private ensureWorker(): Worker {
		if (this.closed) throw new Error("MultiVectorRetriever is closed");
		if (this.worker !== undefined) return this.worker;
		const child = spawn(this.options.python, ["-u", "-m", "multivector", "serve", "--config", this.options.config], {
			cwd: this.options.workspace,
			stdio: "pipe",
			env: { ...process.env, PYTHONUNBUFFERED: "1", HF_HUB_OFFLINE: "1", TRANSFORMERS_OFFLINE: "1" },
		});
		const reader = createInterface({ input: child.stdout, crlfDelay: Infinity });
		const exited = new Promise<void>((done) => child.once("close", () => done()));
		const worker: Worker = {
			process: child,
			reader,
			pending: new Map(),
			stderr: "",
			stopped: false,
			reaped: false,
			exited,
		};
		this.worker = worker;
		child.stderr.setEncoding("utf8");
		child.stderr.on("data", (data: string) => {
			worker.stderr = (worker.stderr + data).slice(-16384);
		});
		child.on("error", (error) => this.stopWorker(worker, this.errorWithStderr(worker, error)));
		child.stdin.on("error", (error) => this.stopWorker(worker, this.errorWithStderr(worker, error)));
		child.on("close", (code, signal) => {
			worker.reaped = true;
			clearTimeout(worker.stopTimer);
			this.stoppingWorkers.delete(worker);
			const message = `Multi-vector worker exited: code=${code}, signal=${signal}`;
			this.stopWorker(worker, this.errorWithStderr(worker, new Error(message)));
		});
		reader.on("line", (line) => this.receive(worker, line));
		return worker;
	}

	private request(payload: Record<string, unknown>, signal?: AbortSignal): Promise<unknown> {
		if (signal?.aborted) return Promise.reject(asError(signal.reason));
		let worker: Worker;
		try {
			worker = this.ensureWorker();
		} catch (error) {
			return Promise.reject(asError(error));
		}
		const id = ++this.sequence;
		this.setReferences(worker, true);
		return new Promise((resolveRequest, reject) => {
			const abort = (): void => this.stopWorker(worker, asError(signal?.reason ?? "retrieval cancelled"));
			const timer = setTimeout(
				() =>
					this.stopWorker(
						worker,
						this.errorWithStderr(
							worker,
							new Error(`Multi-vector request timed out after ${this.options.timeoutMs}ms`),
						),
					),
				this.options.timeoutMs,
			);
			const detach = (): void => {
				clearTimeout(timer);
				signal?.removeEventListener("abort", abort);
			};
			worker.pending.set(id, { resolve: resolveRequest, reject, detach });
			signal?.addEventListener("abort", abort, { once: true });
			if (signal?.aborted) {
				abort();
				return;
			}
			worker.process.stdin.write(`${JSON.stringify({ id, ...payload })}\n`, (error) => {
				if (error !== null && error !== undefined) this.stopWorker(worker, this.errorWithStderr(worker, error));
			});
		});
	}
}
