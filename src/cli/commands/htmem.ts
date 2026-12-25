import { resolve } from "node:path";
import {
	applyHtMemPatch,
	checkHtMemVectorDbPrereq,
	exportHtMemTrainingData,
	getHtMemStatus,
	type HtMemConfig,
	type HtMemDevice,
	type HtMemPatch,
	type HtMemStatus,
	inspectHtMemBundle,
	resolveHtMemBinary,
	resolveHtMemBundlePath,
	resolveHtMemSettings,
	searchHtMemBundle,
	trainHtMemBundle,
	validateHtMemBundle,
} from "../../htmem/index.ts";
import { normalizeHtMemConfig, readRawConfigObject, resolveConfig, writeConfigObject } from "../config.ts";
import { renderError } from "../output.ts";
import type { CommandContext } from "./types.ts";

const USAGE =
	"Usage: autorag htmem <status|enable|disable|use <bundle-dir>|train [--bundle <dir>] [--python <path>] [--device <auto|cpu|metal|cuda>] [--epochs <n>] [--cold-only] [--enable]|export-train --output <dir> [--valid-fraction <0..1>] [--min-label <1..3>]|search <query> [--top-k <n>] [--device <auto|cpu|metal|cuda>] [--beams <b1,b2>]>";

const VALID_DEVICES = new Set<HtMemDevice>(["auto", "cpu", "metal", "cuda"]);

export async function runHtMem(ctx: CommandContext): Promise<number> {
	const [subcommand, ...rest] = ctx.positionals;
	try {
		const config = resolveConfig({ flags: ctx.flags, cwd: ctx.cwd, readOnly: true });
		const emit = (value: unknown, human: string): void => ctx.stdout(ctx.json ? JSON.stringify(value) : human);
		const embedderId = config.minSync?.embedder?.id;

		switch (subcommand) {
			case "status": {
				const status = getHtMemStatus({
					workspacePath: config.workspacePath,
					memoryPath: config.memoryPath,
					embedderId,
					config: config.htmem,
				});
				let inspected: Awaited<ReturnType<typeof inspectHtMemBundle>> | undefined;
				if (
					status.binary.available &&
					status.binary.path !== undefined &&
					status.bundle.ok &&
					status.bundle.bundlePath !== undefined
				) {
					try {
						inspected = await inspectHtMemBundle({
							binaryPath: status.binary.path,
							bundlePath: status.bundle.bundlePath,
						});
					} catch {
						inspected = undefined;
					}
				}
				const payload = inspected === undefined ? status : { ...status, inspected };
				emit(payload, formatStatus(status, inspected));
				return 0;
			}
			case "enable": {
				const prereq = checkHtMemVectorDbPrereq({ workspacePath: config.workspacePath, embedderId });
				if (!prereq.ok) {
					throw new Error(prereq.reason ?? "HT-MEM requires an initialized MinSync vector index");
				}
				return patchConfig(ctx, config.configPath, { enabled: true });
			}
			case "disable": {
				return patchConfig(ctx, config.configPath, { enabled: false });
			}
			case "use": {
				const bundleArg = rest[0] ?? flagString(ctx.flags.bundle);
				if (bundleArg === undefined) return usageError(ctx, "use requires a bundle directory path");
				const resolvedBundle = resolve(ctx.cwd, bundleArg);
				const validation = validateHtMemBundle(resolvedBundle);
				if (!validation.ok) {
					throw new Error(validation.reason ?? `Invalid HT-MEM bundle at ${resolvedBundle}`);
				}
				const binaryOverride = flagString(ctx.flags.binary);
				const patch: HtMemPatch = {
					bundlePath: resolvedBundle,
					...(binaryOverride !== undefined ? { binaryPath: resolve(ctx.cwd, binaryOverride) } : {}),
				};
				return patchConfig(ctx, config.configPath, patch);
			}
			case "train": {
				const prereq = checkHtMemVectorDbPrereq({ workspacePath: config.workspacePath, embedderId });
				if (!prereq.ok) {
					throw new Error(prereq.reason ?? "HT-MEM requires an initialized MinSync vector index");
				}
				const settings = resolveHtMemSettings(config.htmem);
				const bundleOverride = flagString(ctx.flags.bundle);
				const bundlePath = bundleOverride === undefined ? settings.bundlePath : resolve(ctx.cwd, bundleOverride);
				const pythonFlag = flagString(ctx.flags.python);
				const pythonPath = pythonFlag ?? settings.pythonPath;
				const deviceFlag = flagString(ctx.flags.device);
				if (deviceFlag !== undefined && !VALID_DEVICES.has(deviceFlag as HtMemDevice)) {
					return usageError(ctx, "--device must be one of auto, cpu, metal, cuda");
				}
				const device = (deviceFlag as HtMemDevice | undefined) ?? settings.device;
				const epochsFlag = flagString(ctx.flags.epochs);
				const epochs = epochsFlag === undefined ? 8 : Number(epochsFlag);
				if (!Number.isInteger(epochs) || epochs < 1) return usageError(ctx, "--epochs must be a positive integer");
				const minQueriesFlag = flagString(ctx.flags["min-queries"]);
				const minQueries = minQueriesFlag === undefined ? 12 : Number(minQueriesFlag);
				if (!Number.isInteger(minQueries) || minQueries < 1) {
					return usageError(ctx, "--min-queries must be a positive integer");
				}
				const trainerFlag = flagString(ctx.flags.trainer);
				if (trainerFlag !== undefined && trainerFlag !== "query_lora" && trainerFlag !== "polytree") {
					return usageError(ctx, "--trainer must be one of query_lora, polytree");
				}
				const negativeStrategyFlag = flagString(ctx.flags["negative-strategy"]);
				const validStrategies = new Set([
					"mix_4qhard_4kmeans",
					"mix_4nv_4kmeans",
					"nv_margin",
					"query_hard",
					"doc_kmeans",
					"random",
				]);
				if (negativeStrategyFlag !== undefined && !validStrategies.has(negativeStrategyFlag)) {
					return usageError(
						ctx,
						"--negative-strategy must be one of mix_4qhard_4kmeans, mix_4nv_4kmeans, nv_margin, query_hard, doc_kmeans, random",
					);
				}
				const result = await trainHtMemBundle({
					workspacePath: config.workspacePath,
					memoryPath: config.memoryPath,
					bundlePath,
					pythonPath,
					backbone: flagString(ctx.flags.backbone),
					device,
					beams: flagString(ctx.flags.beams) ?? settings.beams,
					epochs,
					minQueries,
					pureDocMix: settings.pureDocMix,
					trainer: trainerFlag as "query_lora" | "polytree" | undefined,
					negativeStrategy: negativeStrategyFlag as
						| "mix_4qhard_4kmeans"
						| "mix_4nv_4kmeans"
						| "nv_margin"
						| "query_hard"
						| "doc_kmeans"
						| "random"
						| undefined,
					coldOnly: ctx.flags["cold-only"] === true,
				});
				if (ctx.flags.enable === true && config.configPath !== undefined) {
					const raw = readRawConfigObject(config.configPath);
					const current =
						raw.htmem === undefined ? undefined : (normalizeHtMemConfig(raw.htmem, "htmem") as HtMemConfig);
					const next = applyHtMemPatch(current, {
						enabled: true,
						bundlePath: result.bundlePath,
						...(pythonPath !== undefined ? { pythonPath } : {}),
					});
					writeConfigObject(config.configPath, { ...raw, htmem: next });
				}
				emit(
					result,
					[
						`Built HT-MEM bundle at ${result.bundlePath}`,
						`backbone: ${result.backbone} (${result.architecture ?? "unknown"}, dim=${result.dim})`,
						`lancedb: ${result.nDocs} chunks from ${result.lancedbStoreDir} (sparse=${result.hasSparse ? "yes" : "no"})`,
						`mode: ${result.selectedMode} (matched queries=${result.nQueriesMatched}, elapsed=${result.elapsedSeconds.toFixed(1)}s)`,
					].join("\n"),
				);
				return 0;
			}
			case "export-train": {
				const prereq = checkHtMemVectorDbPrereq({ workspacePath: config.workspacePath, embedderId });
				if (!prereq.ok) {
					throw new Error(prereq.reason ?? "HT-MEM requires an initialized MinSync vector index");
				}
				const outputFlag = flagString(ctx.flags.output);
				if (outputFlag === undefined) return usageError(ctx, "export-train requires --output <dir>");
				const validFractionFlag = flagString(ctx.flags["valid-fraction"]);
				const validFraction = validFractionFlag === undefined ? 0.2 : Number(validFractionFlag);
				const minLabelFlag = flagString(ctx.flags["min-label"]);
				const minLabel = minLabelFlag === undefined ? 2 : Number(minLabelFlag);
				const settings = resolveHtMemSettings(config.htmem);
				const result = exportHtMemTrainingData({
					memoryPath: config.memoryPath,
					workspacePath: config.workspacePath,
					outputDir: resolve(ctx.cwd, outputFlag),
					validFraction,
					minLabel,
					pureDocMix: settings.pureDocMix,
				});
				emit(
					result,
					[
						`Exported HT-MEM training dataset to ${result.outputDir}`,
						`train: ${result.manifest.trainCount} queries, valid: ${result.manifest.validCount} queries (skipped leakage: ${result.manifest.skippedLeakage})`,
						`pureDocMix: ${result.manifest.pureDocMix ? "on" : "off"}`,
					].join("\n"),
				);
				return 0;
			}
			case "search": {
				const query = rest.join(" ").trim() || flagString(ctx.flags.query) || "";
				if (query.length === 0) return usageError(ctx, "search requires a query");
				const prereq = checkHtMemVectorDbPrereq({ workspacePath: config.workspacePath, embedderId });
				if (!prereq.ok) {
					throw new Error(prereq.reason ?? "HT-MEM requires an initialized MinSync vector index");
				}
				const settings = resolveHtMemSettings(config.htmem);
				const bundleOverride = flagString(ctx.flags.bundle);
				const bundlePath = resolveHtMemBundlePath(
					config.workspacePath,
					bundleOverride === undefined ? settings.bundlePath : resolve(ctx.cwd, bundleOverride),
				);
				const validation = validateHtMemBundle(bundlePath);
				if (!validation.ok) {
					throw new Error(validation.reason ?? `Invalid HT-MEM bundle at ${bundlePath}`);
				}
				const binaryOverride = flagString(ctx.flags.binary);
				const binaryPath = resolveHtMemBinary({
					workspacePath: config.workspacePath,
					binaryPath: binaryOverride === undefined ? settings.binaryPath : resolve(ctx.cwd, binaryOverride),
				});
				const topKRaw = flagString(ctx.flags["top-k"]);
				const topK = topKRaw === undefined ? settings.topK : Number(topKRaw);
				if (!Number.isInteger(topK) || topK < 1) return usageError(ctx, "--top-k must be a positive integer");
				const deviceFlag = flagString(ctx.flags.device);
				if (deviceFlag !== undefined && !VALID_DEVICES.has(deviceFlag as HtMemDevice)) {
					return usageError(ctx, "--device must be one of auto, cpu, metal, cuda");
				}
				const device = (deviceFlag as HtMemDevice | undefined) ?? settings.device;
				const beams = flagString(ctx.flags.beams) ?? settings.beams;
				const response = await searchHtMemBundle({
					binaryPath,
					bundlePath,
					query,
					topK,
					device,
					beams,
				});
				emit(response, formatSearch(response));
				return 0;
			}
			default:
				return usageError(ctx, USAGE);
		}
	} catch (error) {
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		return 1;
	}
}

function flagString(value: string | boolean | undefined): string | undefined {
	return typeof value === "string" && value.trim().length > 0 ? value.trim() : undefined;
}

function usageError(ctx: CommandContext, message: string): number {
	ctx.stderr(
		renderError(new Error(message === USAGE ? USAGE : `${message}. ${USAGE}`), { json: ctx.json, debug: ctx.debug }),
	);
	return 2;
}

function patchConfig(ctx: CommandContext, configPath: string | undefined, patch: HtMemPatch): number {
	if (configPath === undefined) throw new Error("no config file to update");
	const raw = readRawConfigObject(configPath);
	const current = raw.htmem === undefined ? undefined : (normalizeHtMemConfig(raw.htmem, "htmem") as HtMemConfig);
	const next = applyHtMemPatch(current, patch);
	writeConfigObject(configPath, { ...raw, htmem: next });
	ctx.stdout(ctx.json ? JSON.stringify({ htmem: next }) : `htmem: ${JSON.stringify(next)}`);
	return 0;
}

function formatStatus(status: HtMemStatus, inspected?: Awaited<ReturnType<typeof inspectHtMemBundle>>): string {
	const lines = [
		`htmem: ${status.enabled ? "enabled" : "disabled"} (${status.readyToServe ? "ready" : "not ready"})`,
		`vector db: ${status.vectorDb.ok ? `ok (${status.vectorDb.minSyncDir})` : `missing: ${status.vectorDb.reason ?? "unavailable"}`}`,
		`lancedb: ${status.lancedb.ok ? `ok (${status.lancedb.storeDir}${status.lancedb.modelId ? `, model=${status.lancedb.modelId}` : ""})` : `missing: ${status.lancedb.reason ?? "unavailable"}`}`,
		`binary: ${status.binary.available ? status.binary.path : `missing (${status.binary.installHint})`}`,
		`bundle: ${status.bundle.ok ? status.bundle.bundlePath : `invalid: ${status.bundle.reason ?? "missing"}`}`,
		`logged search runs: ${status.loggedRuns}`,
		`pureDocMix: ${status.settings.pureDocMix ? "on" : "off"}`,
	];
	if (inspected !== undefined) {
		const dimText = inspected.manifest.dim !== undefined ? `, dim=${inspected.manifest.dim}` : "";
		lines.push(`bundle stats: ${inspected.stats.n_docs} docs${dimText}, schema=${inspected.manifest.schema_version}`);
	}
	return lines.join("\n");
}

function formatSearch(response: Awaited<ReturnType<typeof searchHtMemBundle>>): string {
	const header = `htmem (${response.device}, ${response.latency_ms.toFixed(2)}ms, active ${response.active_pct.toFixed(1)}%)`;
	if (response.hits.length === 0) return `${header}\nNo hits.`;
	const rows = response.hits.map((hit, idx) => `${idx + 1}. ${hit.doc_id} (${hit.score.toFixed(4)})`);
	return [header, ...rows].join("\n");
}
