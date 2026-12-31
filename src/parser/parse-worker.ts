import { readFile } from "node:fs/promises";
import { setTimeout as sleep } from "node:timers/promises";
import { parentPort, workerData } from "node:worker_threads";
import { createDefaultParserRegistry } from "./defaults.ts";
import { ParseError, SourceBusyError } from "./errors.ts";
import type { ParseWorkerRequest, ParseWorkerResponse, WorkerParserOptions } from "./isolated.ts";

const registry = createDefaultParserRegistry(workerData as WorkerParserOptions);
const TRANSIENT_ERROR_CODES: Readonly<Record<string, true>> = { EMFILE: true, EBUSY: true, EIO: true, ETIMEDOUT: true };
const DEFAULT_TRANSIENT_RETRIES = 2;
const DEFAULT_TRANSIENT_BACKOFF_MS = 100;

async function readFileWithTransientRetry(path: string, retries: number, backoffMs: number): Promise<Uint8Array> {
	for (let attempt = 0; ; attempt += 1) {
		try {
			return await readFile(path);
		} catch (error) {
			const code = error instanceof Error ? (error as NodeJS.ErrnoException).code : undefined;
			if (attempt >= retries || typeof code !== "string" || !Object.hasOwn(TRANSIENT_ERROR_CODES, code)) {
				throw error;
			}
			if (backoffMs > 0) await sleep(backoffMs * 2 ** attempt);
		}
	}
}

function describe(error: unknown): { readonly message: string; readonly stack?: string; readonly code?: string } {
	if (error instanceof Error) {
		const code = (error as NodeJS.ErrnoException).code;
		return {
			message: error.message,
			...(error.stack === undefined ? {} : { stack: error.stack }),
			...(typeof code === "string" ? { code } : {}),
		};
	}
	return { message: typeof error === "string" ? error : "unknown parser failure" };
}

async function handle(request: ParseWorkerRequest): Promise<ParseWorkerResponse> {
	const parser = registry.list().find((candidate) => candidate.name === request.parserName);
	if (parser === undefined) {
		return { id: request.id, ok: false, kind: "error", message: `Unknown parser "${request.parserName}"` };
	}
	let bytes: Uint8Array;
	if (request.readFromSourcePath === true && request.sourcePath !== undefined) {
		try {
			bytes = await readFileWithTransientRetry(
				request.sourcePath,
				request.transientRetries ?? DEFAULT_TRANSIENT_RETRIES,
				request.transientBackoffMs ?? DEFAULT_TRANSIENT_BACKOFF_MS,
			);
		} catch (error) {
			return { id: request.id, ok: false, kind: "read-error", ...describe(error) };
		}
	} else {
		bytes = request.bytes ?? Buffer.alloc(0);
	}
	try {
		const output = await parser.parse({
			...(request.scratchRoot === undefined ? {} : { scratchRoot: request.scratchRoot }),
			virtualPath: request.virtualPath,
			...(request.sourcePath === undefined ? {} : { sourcePath: request.sourcePath }),
			bytes,
		});
		return { id: request.id, ok: true, output };
	} catch (error) {
		if (error instanceof SourceBusyError) {
			return { id: request.id, ok: false, kind: "read-error", ...describe(error) };
		}
		if (error instanceof ParseError) {
			return {
				id: request.id,
				ok: false,
				kind: "parse-error",
				parserName: error.parserName,
				...describe(error.cause),
			};
		}
		return { id: request.id, ok: false, kind: "error", ...describe(error) };
	}
}

parentPort?.on("message", (request: ParseWorkerRequest) => {
	void handle(request).then((response) => parentPort?.postMessage(response));
});
