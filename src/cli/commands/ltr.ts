import { existsSync, readFileSync } from "node:fs";
import { dirname, isAbsolute, join, resolve } from "node:path";
import { resolveAutoRAGHome } from "../../config/home.ts";
import { acquireFileLock } from "../../filesystem/file-lock.ts";
import { applyLtrPatch, getLtrStatus, type LtrPatch, type LtrSettings, type LtrStatus } from "../../ltr/manager.ts";
import { deleteLtrModel, type LtrModelMeta, listLtrModels, ltrDirectory } from "../../ltr/model-store.ts";
import { writeFileAtomic } from "../../mirror/atomic-write.ts";
import { renderError } from "../output.ts";
import type { CommandContext } from "./types.ts";

const USAGE =
	"Usage: autorag ltr <status|list|train|enable|disable|use <model|latest>|auto-train <on|off> [--min-new-runs <n>]|delete <model>>";
const DEFAULT_CONFIG_FILENAME = "config.json";
const LEGACY_CONFIG_FILENAME = "autorag.config.json";
const LTR_ALLOWLIST: Readonly<Record<string, true>> = { enabled: true, model: true, autoTrain: true };
const LTR_AUTO_TRAIN_ALLOWLIST: Readonly<Record<string, true>> = { enabled: true, minNewRuns: true };
const LTR_MODEL_ID_PATTERN = /^(latest|[A-Za-z0-9][A-Za-z0-9._-]{0,63})$/u;

function resolvePersistedPath(target: string, origin: string): string {
	return isAbsolute(target) ? target : resolve(origin, target);
}

function flagString(flags: CommandContext["flags"], key: string): string | undefined {
	const value = flags[key];
	return typeof value === "string" && value.trim().length > 0 ? value.trim() : undefined;
}

function envString(env: NodeJS.ProcessEnv, key: string): string | undefined {
	const value = env[key];
	return typeof value === "string" && value.trim().length > 0 ? value.trim() : undefined;
}

function readRawJsonObject(configPath: string): Record<string, unknown> {
	let parsed: unknown;
	try {
		parsed = JSON.parse(readFileSync(configPath, "utf8"));
	} catch (error) {
		throw new Error(`Invalid JSON in config file ${configPath}: ${(error as Error).message}`);
	}
	if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
		throw new Error(`Config file ${configPath} must contain a JSON object`);
	}
	return parsed as Record<string, unknown>;
}

function parseLtrSection(raw: unknown, path: string): LtrSettings {
	if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
		throw new Error(`${path} must be an object`);
	}
	const record = raw as Record<string, unknown>;
	for (const key of Object.keys(record)) {
		if (!Object.hasOwn(LTR_ALLOWLIST, key)) throw new Error(`${path}.${key} is not a recognized field`);
	}
	let enabled: boolean | undefined;
	if (record.enabled !== undefined) {
		if (typeof record.enabled !== "boolean") throw new Error(`${path}.enabled must be a boolean`);
		enabled = record.enabled;
	}
	let model: string | undefined;
	if (record.model !== undefined) {
		if (typeof record.model !== "string" || !LTR_MODEL_ID_PATTERN.test(record.model)) {
			throw new Error(
				`${path}.model must be a non-empty string: \`latest\` or a model id from \`autorag ltr list\``,
			);
		}
		model = record.model;
	}
	let autoTrain: LtrSettings["autoTrain"];
	if (record.autoTrain !== undefined) {
		if (typeof record.autoTrain !== "object" || record.autoTrain === null || Array.isArray(record.autoTrain)) {
			throw new Error(`${path}.autoTrain must be an object`);
		}
		const auto = record.autoTrain as Record<string, unknown>;
		for (const key of Object.keys(auto)) {
			if (!Object.hasOwn(LTR_AUTO_TRAIN_ALLOWLIST, key)) {
				throw new Error(`${path}.autoTrain.${key} is not a recognized field`);
			}
		}
		let autoEnabled: boolean | undefined;
		if (auto.enabled !== undefined) {
			if (typeof auto.enabled !== "boolean") throw new Error(`${path}.autoTrain.enabled must be a boolean`);
			autoEnabled = auto.enabled;
		}
		let minNewRuns: number | undefined;
		if (auto.minNewRuns !== undefined) {
			if (typeof auto.minNewRuns !== "number" || !Number.isInteger(auto.minNewRuns) || auto.minNewRuns < 1) {
				throw new Error(`${path}.autoTrain.minNewRuns must be a positive integer`);
			}
			minNewRuns = auto.minNewRuns;
		}
		autoTrain = {
			...(autoEnabled !== undefined ? { enabled: autoEnabled } : {}),
			...(minNewRuns !== undefined ? { minNewRuns } : {}),
		};
	}
	return {
		...(enabled !== undefined ? { enabled } : {}),
		...(model !== undefined ? { model } : {}),
		...(autoTrain !== undefined ? { autoTrain } : {}),
	};
}

function resolveLtrCliConfig(ctx: CommandContext): {
	readonly configPath: string;
	readonly memoryPath: string;
	readonly ltr: LtrSettings | undefined;
} {
	const env = process.env;
	const home = resolveAutoRAGHome(env);
	const explicitFlag = flagString(ctx.flags, "config");
	const explicitEnv = envString(env, "AUTORAG_CONFIG");
	const explicit = explicitFlag !== undefined || explicitEnv !== undefined;
	const primaryPath = explicitFlag ?? explicitEnv ?? join(home, DEFAULT_CONFIG_FILENAME);
	const legacyPath = explicit ? undefined : join(ctx.cwd, LEGACY_CONFIG_FILENAME);

	let activeConfigPath = resolve(primaryPath);
	let raw: Record<string, unknown> = {};
	if (existsSync(primaryPath)) {
		raw = readRawJsonObject(primaryPath);
	} else if (explicit) {
		throw new Error(`Config file not found: ${primaryPath}`);
	} else if (legacyPath !== undefined && existsSync(legacyPath)) {
		activeConfigPath = resolve(legacyPath);
		raw = readRawJsonObject(legacyPath);
	}

	const configOrigin = dirname(activeConfigPath);
	const fileWorkspace =
		typeof raw.workspacePath === "string" ? resolvePersistedPath(raw.workspacePath, configOrigin) : undefined;
	const workspacePath =
		flagString(ctx.flags, "workspace") ?? envString(env, "AUTORAG_WORKSPACE") ?? fileWorkspace ?? ctx.cwd;
	const fileMemory =
		typeof raw.memoryPath === "string" ? resolvePersistedPath(raw.memoryPath, workspacePath) : undefined;
	const memoryPath =
		flagString(ctx.flags, "memory-path") ??
		envString(env, "AUTORAG_MEMORY_PATH") ??
		fileMemory ??
		join(home, "memory.json");
	const ltr = raw.ltr === undefined ? undefined : parseLtrSection(raw.ltr, "ltr");
	return { configPath: activeConfigPath, memoryPath, ltr };
}

export async function runLtr(ctx: CommandContext): Promise<number> {
	const [subcommand, argument] = ctx.positionals;
	try {
		const config = resolveLtrCliConfig(ctx);
		const emit = (value: unknown, human: string): void => ctx.stdout(ctx.json ? JSON.stringify(value) : human);
		const directory = ltrDirectory(config.memoryPath);

		switch (subcommand) {
			case "status": {
				const status = getLtrStatus({ memoryPath: config.memoryPath, config: config.ltr });
				emit(status, formatStatus(status));
				return 0;
			}
			case "list": {
				const models = listLtrModels(directory);
				emit({ models }, models.length === 0 ? "No trained models." : models.map(formatModel).join("\n"));
				return 0;
			}
			case "train": {
				const { trainLtrModel } = await import("../../ltr/trainer.ts");
				const result = await trainLtrModel({ memoryPath: config.memoryPath });
				const summary = {
					status: result.status,
					...(result.reason !== undefined ? { reason: result.reason } : {}),
					...(result.model !== undefined ? { model: result.model } : {}),
					eligibleRuns: result.eligibleRuns,
					loggedRuns: result.loggedRuns,
				};
				emit(
					summary,
					`${result.status}: ${result.reason ?? ""}${result.model ? `\nmodel ${result.model.id}` : ""}`.trim(),
				);
				return result.status === "trained" ? 0 : 1;
			}
			case "enable":
			case "disable":
				return patchConfig(ctx, config.configPath, { enabled: subcommand === "enable" });
			case "use": {
				if (argument === undefined) return usageError(ctx, "use requires a model id or `latest`");
				if (argument !== "latest" && !listLtrModels(directory).some((model) => model.id === argument)) {
					throw new Error(`model ${argument} does not exist; run \`autorag ltr list\``);
				}
				return patchConfig(ctx, config.configPath, { model: argument });
			}
			case "auto-train": {
				if (argument !== "on" && argument !== "off") return usageError(ctx, "auto-train requires `on` or `off`");
				const raw = ctx.flags["min-new-runs"];
				const minNewRuns = typeof raw === "string" ? Number(raw) : undefined;
				return patchConfig(ctx, config.configPath, {
					autoTrain: { enabled: argument === "on", ...(minNewRuns !== undefined ? { minNewRuns } : {}) },
				});
			}
			case "delete": {
				if (argument === undefined) return usageError(ctx, "delete requires a model id");
				if (config.ltr?.model === argument) {
					throw new Error(`model ${argument} is pinned in the config; run \`autorag ltr use latest\` first`);
				}
				deleteLtrModel(directory, argument);
				emit({ deleted: argument }, `Deleted model ${argument}.`);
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

function usageError(ctx: CommandContext, message: string): number {
	ctx.stderr(
		renderError(new Error(message === USAGE ? USAGE : `${message}. ${USAGE}`), { json: ctx.json, debug: ctx.debug }),
	);
	return 2;
}

const CONFIG_LOCK_RETRY_MS = 10;
const CONFIG_LOCK_TIMEOUT_MS = 10_000;
const CONFIG_LOCK_STALE_MS = 30_000;

function patchConfig(ctx: CommandContext, configPath: string | undefined, patch: LtrPatch): number {
	if (configPath === undefined) throw new Error("no config file to update");
	const lock = acquireFileLock(`${configPath}.lock`, {
		timeoutMs: CONFIG_LOCK_TIMEOUT_MS,
		staleMs: CONFIG_LOCK_STALE_MS,
		retryMs: CONFIG_LOCK_RETRY_MS,
		timeoutError: () => new Error(`Timed out waiting to write config file: ${configPath}`),
	});
	try {
		const raw = readRawJsonObject(configPath);
		const current = raw.ltr === undefined ? undefined : parseLtrSection(raw.ltr, "ltr");
		const next = applyLtrPatch(current, patch);
		lock.assertOwned();
		writeFileAtomic(configPath, `${JSON.stringify({ ...raw, ltr: next }, null, 2)}\n`);
		ctx.stdout(ctx.json ? JSON.stringify({ ltr: next }) : `ltr: ${JSON.stringify(next)}`);
		return 0;
	} finally {
		lock.release();
	}
}

function formatModel(model: LtrModelMeta): string {
	const { holdout } = model;
	return `${model.id}  ${model.passedGate ? "passed" : "rejected"}  holdout ${holdout.queries} queries  MRR ${holdout.baseline.mrr.toFixed(3)} -> ${holdout.model.mrr.toFixed(3)}  nDCG@10 ${holdout.baseline.ndcg10.toFixed(3)} -> ${holdout.model.ndcg10.toFixed(3)}  trained on ${model.trainedOnRuns} runs`;
}

function formatStatus(status: LtrStatus): string {
	const serving =
		status.serving.status === "active"
			? `serving model ${status.serving.modelId}`
			: status.serving.status === "disabled"
				? "off"
				: `not serving: ${status.serving.reason}`;
	return [
		`ltr: ${status.enabled ? "enabled" : "disabled"} (${serving})`,
		`model selection: ${status.selection}`,
		`logged search runs: ${status.loggedRuns}`,
		`models: ${status.models.length}`,
		`auto-train: ${status.autoTrain.enabled ? `on, every ${status.autoTrain.minNewRuns} new runs${status.autoTrain.due ? " (retrain due)" : ""}` : "off"}`,
	].join("\n");
}
