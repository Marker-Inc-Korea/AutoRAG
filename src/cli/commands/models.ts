import { join } from "node:path";
import { getAgentDir, ModelRuntime } from "@earendil-works/pi-coding-agent";
import { registerDecisionProviders } from "../../agent/decision-backends.ts";
import { refreshDazziCatalog } from "../../cloud/catalog-refresh.ts";
import { PROVIDER_ID as DAZZI_PROVIDER_ID, resolveBaseUrl } from "../../cloud/config.ts";
import { readDazziLoginToken } from "../../cloud/credential.ts";
import { DAZZI_DEFAULT_JEV_MODEL, listDazziDecisionModels } from "../../cloud/jev-backend.ts";
import { registerDazziProvider } from "../../cloud/provider.ts";
import {
	OPENROUTER_PROVIDER_ID,
	refreshOpenRouterCatalog,
	registerOpenRouterDynamicCatalog,
	registerUpstageProvider,
	UPSTAGE_PROVIDER_ID,
} from "../../providers/index.ts";
import { renderError } from "../output.ts";
import type { CommandContext } from "./types.ts";

/**
 * One chat model discovered through the pi model runtime (built-in catalog plus
 * `models.json`, custom, and extension providers). `available` reports whether
 * the provider has complete auth configuration, including stored `auth.json`
 * credentials (api-key or OAuth).
 */
export interface ModelCatalogEntry {
	readonly provider: string;
	readonly id: string;
	readonly name: string;
	readonly api: string;
	readonly available: boolean;
}

export interface ModelCatalogOptions {
	readonly provider?: string;
	/** Only list models whose provider has complete auth configuration. */
	readonly available?: boolean;
	/** List decision models (the `jev.backend`/`jev.model` candidates) instead of chat models. */
	readonly decision?: boolean;
	readonly search?: string;
	readonly agentDir?: string;
}

export interface ModelsCommandDeps {
	listModels?: (options: ModelCatalogOptions) => Promise<readonly ModelCatalogEntry[]>;
}

/**
 * Discover chat models through the pi model runtime rather than the static
 * pi-ai catalog, so `models.json`, custom/extension providers, and stored
 * credentials are honored. Pi's own catalog refresh is disabled; with a Dazzi
 * sign-in the hosted plan is asked for the chat models (and, with `--decision`,
 * the decision models) it serves now.
 */
async function listModelCatalog(options: ModelCatalogOptions): Promise<readonly ModelCatalogEntry[]> {
	const agentDir = options.agentDir ?? getAgentDir();
	const runtime = await ModelRuntime.create({
		authPath: join(agentDir, "auth.json"),
		modelsPath: join(agentDir, "models.json"),
		allowModelNetwork: false,
	});
	// Register the hosted Dazzi Models plan so `--provider dazzi` sees its
	// persisted catalog snapshot; the registration refresh is cache-only.
	await registerDazziProvider(runtime);
	await registerOpenRouterDynamicCatalog(runtime);
	await registerUpstageProvider(runtime);
	// The plan's list is the server's: read it again before listing chat models, as Pi's `/model` does for
	// every provider. Signed out or offline, the snapshot above is listed as is. Decision models are asked
	// for separately below.
	if (options.decision !== true && (options.provider === undefined || options.provider === DAZZI_PROVIDER_ID)) {
		await refreshDazziCatalog(runtime, agentDir);
	}
	if (options.decision !== true && (options.provider === undefined || options.provider === OPENROUTER_PROVIDER_ID)) {
		await refreshOpenRouterCatalog(runtime);
	}
	if (
		options.decision !== true &&
		(options.provider === undefined || options.provider === UPSTAGE_PROVIDER_ID) &&
		runtime.hasConfiguredAuth(UPSTAGE_PROVIDER_ID)
	) {
		try {
			await runtime.refresh({
				allowNetwork: true,
				providers: [UPSTAGE_PROVIDER_ID],
				force: true,
				signal: AbortSignal.timeout(4_000),
			});
		} catch {
			undefined;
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
	} catch {
		// Availability is best-effort; listing still works without it.
	}
	const listed: { provider: string; id: string; name: string; api: string }[] = [
		...runtime.getModelsOfType(type, options.provider),
	];
	// The hosted plan's decision models answer on its own endpoint, not through pi classifier models; it lists them
	// itself. Signed out, or when it cannot be asked, its default model is what `jev.backend: "dazzi"` gets.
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
			} catch {
				// Offline or a revoked key: the default model stays listed.
			}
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
