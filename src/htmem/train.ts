import { execFile } from "node:child_process";
import { existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { portableSpawnCommand } from "../process/portable-spawn.ts";
import { exportHtMemTrainingData } from "./export.ts";
import { inspectMinSyncLanceDb, normalizeHtMemBackboneId } from "./lancedb.ts";
import { resolveHtMemBundlePath, validateHtMemBundle } from "./manager.ts";
import type { HtMemTrainOptions, HtMemTrainResult } from "./types.ts";

const DEFAULT_TRAIN_TIMEOUT_MS = 600_000;

export function resolveHtMemPython(options?: {
	readonly pythonPath?: string;
	readonly env?: NodeJS.ProcessEnv;
}): string {
	const explicit = options?.pythonPath?.trim();
	if (explicit && explicit.length > 0) return explicit;
	const env = options?.env ?? process.env;
	const fromEnv = env.HT_MEM_PYTHON?.trim();
	if (fromEnv && fromEnv.length > 0) return fromEnv;
	return "python3";
}

function runPythonTrain(
	pythonPath: string,
	args: readonly string[],
	timeoutMs: number,
	signal?: AbortSignal,
): Promise<string> {
	return new Promise((resolvePromise, reject) => {
		const portable = portableSpawnCommand(pythonPath, args);
		execFile(
			portable.command,
			[...portable.args],
			{
				timeout: timeoutMs,
				maxBuffer: 16 * 1024 * 1024,
				signal,
				windowsHide: true,
				...(portable.windowsVerbatimArguments ? { windowsVerbatimArguments: true } : {}),
			},
			(error, stdout, stderr) => {
				if (error !== null) {
					const detail = stderr.trim() || error.message;
					reject(new Error(`ht-mem LanceDB training failed: ${detail}`));
					return;
				}
				resolvePromise(stdout);
			},
		);
	});
}

function parseLastJsonLine(stdout: string): Record<string, unknown> {
	const lines = stdout
		.split(/\r?\n/u)
		.map((line) => line.trim())
		.filter((line) => line.length > 0);
	for (let i = lines.length - 1; i >= 0; i -= 1) {
		const line = lines[i];
		if (!line?.startsWith("{")) continue;
		try {
			const parsed = JSON.parse(line) as unknown;
			if (typeof parsed === "object" && parsed !== null) {
				return parsed as Record<string, unknown>;
			}
		} catch {}
	}
	throw new Error(`ht-mem trainer returned no JSON summary: ${stdout.slice(0, 300)}`);
}

export async function trainHtMemBundle(options: HtMemTrainOptions): Promise<HtMemTrainResult> {
	const lanceInfo = inspectMinSyncLanceDb(options.workspacePath);
	if (!lanceInfo.ok) {
		throw new Error(lanceInfo.reason ?? `MinSync LanceDB store not found at ${lanceInfo.storeDir}`);
	}

	const bundlePath = resolveHtMemBundlePath(options.workspacePath, options.bundlePath);
	mkdirSync(dirname(bundlePath), { recursive: true });

	let trainingJsonlPath = options.trainingJsonlPath;
	if (trainingJsonlPath === undefined && options.memoryPath !== undefined) {
		const exportDir = join(options.workspacePath, ".autorag", "htmem", "train-export");
		try {
			const exported = exportHtMemTrainingData({
				memoryPath: options.memoryPath,
				workspacePath: options.workspacePath,
				outputDir: exportDir,
				validFraction: 0,
				minLabel: options.minLabel ?? 2,
				pureDocMix: options.pureDocMix ?? true,
			});
			if (existsSync(exported.trainPath) && exported.manifest.trainCount > 0) {
				trainingJsonlPath = exported.trainPath;
			}
		} catch {
			if (!options.coldOnly) {
				trainingJsonlPath = undefined;
			}
		}
	}

	const pythonPath = resolveHtMemPython({ pythonPath: options.pythonPath, env: options.env });
	const args: string[] = [
		"-m",
		"ht_mem.train_lancedb",
		"--lancedb",
		lanceInfo.storeDir,
		"--minsync-dir",
		lanceInfo.minSyncDir,
		"--workspace-root",
		options.workspacePath,
		"--out-bundle",
		bundlePath,
		"--device",
		options.device ?? "auto",
		"--epochs",
		String(options.epochs ?? 8),
		"--min-queries",
		String(options.minQueries ?? 12),
		"--trainer",
		options.trainer ?? "query_lora",
		"--negative-strategy",
		options.negativeStrategy ?? "mix_4qhard_4kmeans",
		"--lora-top-layers",
		String(options.loraTopLayers ?? 9),
		"--val-gate-min-gain",
		String(options.valGateMinGain ?? 0.002),
	];
	if (options.saturationValThreshold !== undefined) {
		args.push("--saturation-val-threshold", String(options.saturationValThreshold));
	}
	if (trainingJsonlPath !== undefined) {
		args.push("--training-jsonl", trainingJsonlPath);
	}
	if (options.backbone !== undefined) {
		args.push("--backbone", normalizeHtMemBackboneId(options.backbone));
	}
	if (options.beams !== undefined) {
		args.push("--beams", options.beams);
	}
	if (options.coldOnly === true) {
		args.push("--cold-only");
	}

	const stdout = await runPythonTrain(pythonPath, args, options.timeoutMs ?? DEFAULT_TRAIN_TIMEOUT_MS, options.signal);
	const payload = parseLastJsonLine(stdout);
	const validation = validateHtMemBundle(bundlePath);
	if (!validation.ok) {
		throw new Error(validation.reason ?? `Trained HT-MEM bundle failed validation at ${bundlePath}`);
	}

	return {
		ok: true,
		bundlePath,
		backbone: String(payload.backbone ?? lanceInfo.modelId ?? "unknown"),
		architecture: typeof payload.architecture === "string" ? payload.architecture : undefined,
		nDocs: Number(payload.n_docs ?? 0),
		dim: Number(payload.dim ?? lanceInfo.dimension ?? 0),
		hasSparse: Boolean(payload.has_sparse),
		nQueriesMatched: Number(payload.n_queries_matched ?? 0),
		selectedMode: String(payload.selected_mode ?? "cold"),
		...(typeof payload.trainer === "string" ? { trainer: payload.trainer } : {}),
		...(typeof payload.negative_strategy === "string" ? { negativeStrategy: payload.negative_strategy } : {}),
		...(typeof payload.val_ndcg_cold === "number" ? { valNdcgCold: payload.val_ndcg_cold } : {}),
		...(typeof payload.val_ndcg_trained === "number" ? { valNdcgTrained: payload.val_ndcg_trained } : {}),
		elapsedSeconds: Number(payload.elapsed_s ?? 0),
		lancedbStoreDir: lanceInfo.storeDir,
		...(trainingJsonlPath !== undefined ? { trainingJsonlPath } : {}),
	};
}
