import { join } from "node:path";
import { getAgentDir, ModelRuntime } from "@earendil-works/pi-coding-agent";
import { registerDecisionProviders } from "../../agent/decision-backends.ts";
import { refreshDazziCatalog } from "../../cloud/catalog-refresh.ts";
import { PROVIDER_ID as DAZZI_PROVIDER_ID, resolveBaseUrl } from "../../cloud/config.ts";
import { readDazziLoginToken } from "../../cloud/credential.ts";
import { DAZZI_DEFAULT_JEV_MODEL, listDazziDecisionModels } from "../../cloud/jev-backend.ts";
import { registerDazziProvider } from "../../cloud/provider.ts";
import {
	AIMLAPI_PROVIDER_ID,
	OPENROUTER_PROVIDER_ID,
	refreshOpenRouterCatalog,
	registerAimlapiProvider,
	registerOpenRouterDynamicCatalog,
	registerUpstageProvider,
	UPSTAGE_PROVIDER_ID,
} from "../../providers/index.ts";
import { renderError } from "../output.ts";
import type { CommandContext } from "./types.ts";

export interface ModelCatalogEntry {
	readonly provider: string;
	readonly id: string;
	readonly name: string;
	readonly api: string;
	readonly available: boolean;
}

export interface ModelCatalogOptions {
	readonly provider?: string;
	readonly available?: boolean;
	readonly decision?: boolean;
	readonly search?: string;
	readonly agentDir?: string;
}

export interface ModelsCommandDeps {
	listModels?: (options: ModelCatalogOptions) => Promise<readonly ModelCatalogEntry[]>;
}

async function listModelCatalog(options: ModelCatalogOptions): Promise<readonly ModelCatalogEntry[]> {
	const agentDir = options.agentDir ?? getAgentDir();
	const runtime = await ModelRuntime.create({
		authPath: join(agentDir, "auth.json"),
		modelsPath: join(agentDir, "models.json"),
		allowModelNetwork: false,
	});
	await registerDazziProvider(runtime);
	await registerOpenRouterDynamicCatalog(runtime);
	await registerUpstageProvider(runtime);
	await registerAimlapiProvider(runtime);
	if (options.decision !== true && (options.provider === undefined || options.provider === DAZZI_PROVIDER_ID)) {
		await refreshDazziCatalog(runtime, agentDir);
	}
	if (options.decision !== true && (options.provider === undefined || options.provider === OPENROUTER_PROVIDER_ID)) {
		await refreshOpenRouterCatalog(runtime);
	}
	for (const providerId of [UPSTAGE_PROVIDER_ID, AIMLAPI_PROVIDER_ID]) {
		if (
			options.decision !== true &&
			(options.provider === undefined || options.provider === providerId) &&
			runtime.hasConfiguredAuth(providerId)
		) {
			try {
				await runtime.refresh({
					allowNetwork: true,
					providers: [providerId],
					force: true,
					signal: AbortSignal.timeout(4_000),
				});
			} catch {
				undefined;
			}
		}
	}
	registerDecisionProviders(runtime);
	const key = (provider: string, id: string): string => `${provider}/${id}`;
	const type = options.decision === true ? "classifier" : "chat";
	let availableKeys = new Set<string>();
	try {
		availableKeys = new Set(
			(await runtime.getAvailableOfType(type, options.provider)).map((model) => key(model.provider, model.id)),
		);
	} catch {}
	const listed: { provider: string; id: string; name: string; api: string }[] = [
		...runtime.getModelsOfType(type, options.provider),
	];
	if (options.decision === true && (options.provider === undefined || options.provider === DAZZI_PROVIDER_ID)) {
		const token = readDazziLoginToken(agentDir);
		let hosted: { id: string; name: string }[] = [{ id: DAZZI_DEFAULT_JEV_MODEL, name: "Jev (Dazzi Models)" }];
		if (token !== undefined) {
			try {
				const served = await listDazziDecisionModels({
					baseUrl: resolveBaseUrl(process.env),
					apiKey: token,
					signal: AbortSignal.timeout(5_000),
				});
				if (served.length > 0) {
					hosted = served.map(({ id, description }) => ({ id, name: description?.split(/\.(?:\s|$)/u)[0] || id }));
				}
			} catch {}
		}
		for (const { id, name } of hosted) {
			listed.push({ provider: DAZZI_PROVIDER_ID, id, name, api: "jev" });
			if (token !== undefined) availableKeys.add(key(DAZZI_PROVIDER_ID, id));
		}
	}
	const searchNeedle = options.search?.trim().toLowerCase();
	const models = listed.filter((model) => {
		if (options.available === true && !availableKeys.has(key(model.provider, model.id))) return false;
		if (searchNeedle && searchNeedle.length > 0) {
			return (
				model.id.toLowerCase().includes(searchNeedle) ||
				model.name.toLowerCase().includes(searchNeedle) ||
				model.provider.toLowerCase().includes(searchNeedle)
			);
		}
		return true;
	});
	return models
		.map((model) => ({
			provider: model.provider,
			id: model.id,
			name: model.name,
			api: model.api,
			available: availableKeys.has(key(model.provider, model.id)),
		}))
		.sort((a, b) => a.provider.localeCompare(b.provider) || a.id.localeCompare(b.id));
}

function flagString(flags: CommandContext["flags"], name: string): string | undefined {
	const value = flags[name];
	return typeof value === "string" && value.length > 0 ? value : undefined;
}

async function runList(ctx: CommandContext, deps: ModelsCommandDeps): Promise<number> {
	const provider = flagString(ctx.flags, "provider");
	const search = flagString(ctx.flags, "search");
	const available = ctx.flags.available === true;
	const decision = ctx.flags.decision === true;
	const models = await (deps.listModels ?? listModelCatalog)({
		...(provider !== undefined ? { provider } : {}),
		...(search !== undefined ? { search } : {}),
		...(available ? { available: true } : {}),
		...(decision ? { decision: true } : {}),
	});
	if (ctx.json || ctx.flags.format === "json") {
		ctx.stdout(
			JSON.stringify(
				{
					ok: true,
					action: "list",
					...(provider !== undefined ? { provider } : {}),
					...(search !== undefined ? { search } : {}),
					...(decision ? { type: "decision" } : {}),
					count: models.length,
					models,
				},
				null,
				2,
			),
		);
		return 0;
	}
	ctx.stdout(`models: ${models.length} ${decision ? "decision " : ""}model(s)`);
	for (const model of models) {
		ctx.stdout(`${model.provider}/${model.id}  ${model.name}${model.available ? " (auth)" : ""}`);
	}
	return 0;
}

export async function runModels(ctx: CommandContext, deps: ModelsCommandDeps = {}): Promise<number> {
	const sub = ctx.positionals[0];
	try {
		if (sub === "list" || sub === "ls") {
			return await runList(ctx, deps);
		}
		throw new UsageError(
			"Usage: autorag models list [--provider <id>] [--search <query>] [--available] [--decision]",
		);
	} catch (error) {
		ctx.stderr(renderError(error, { json: ctx.json || ctx.flags.format === "json", debug: ctx.debug }));
		return error instanceof UsageError ? 2 : 1;
	}
}
class UsageError extends Error {}
