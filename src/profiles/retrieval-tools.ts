import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ToolDefinition } from "@earendil-works/pi-coding-agent";
import { AutoRAGAgent } from "../agent/agent.ts";
import { createLightFindSearchTool } from "../agent/lightfind-search-tool.ts";
import { toToolDefinition } from "../agent/pi-session.ts";
import { createSearchAllDocumentsTool } from "../agent/search-all-tool.ts";
import {
	createSingleDatasourceSearchTools,
	type SingleDatasourceToolSpec,
} from "../agent/search-single-datasource-tool.ts";
import { buildAgentOptions, type CliConfig } from "../cli/config.ts";

const MAX_INSTANCE_SCOPES = 8;

export interface RetrievalToolOptions {
	readonly searchAll?: boolean;
	readonly lightfind?: boolean;
	readonly datasources?: readonly string[];
}

export interface RetrievalToolkit {
	readonly tools: readonly ToolDefinition[];
	dispose(): Promise<void>;
}

export function hasRetrievalTools(options: RetrievalToolOptions | undefined): boolean {
	return (
		options !== undefined &&
		(options.searchAll === true || options.lightfind === true || (options.datasources?.length ?? 0) > 0)
	);
}

export async function createRetrievalToolkit(
	config: CliConfig,
	options: RetrievalToolOptions,
): Promise<RetrievalToolkit> {
	if (!hasRetrievalTools(options)) return { tools: [], dispose: async () => {} };

	const scratch = await mkdtemp(join(tmpdir(), "autorag-profile-retrieval-"));
	const { selfConfig: _selfConfig, ...agentOptions } = buildAgentOptions(config);
	const includeLightfind = options.lightfind ?? options.searchAll === true;
	const agent = new AutoRAGAgent({
		...agentOptions,
		memoryPath: join(scratch, "memory.json"),
		memoryEmbedder: false,
		webSearch: false,
		lightfind: includeLightfind ? agentOptions.lightfind : false,
		dupey: false,
	});
	try {
		const catalog = agent.listDatasources();
		const wanted = [...new Set(options.datasources ?? [])];
		const unknown = wanted.filter((id) => !catalog.some((entry) => entry.datasourceId === id));
		if (unknown.length > 0) {
			const known = catalog.map((entry) => entry.datasourceId).join(", ") || "none configured";
			throw new Error(`Unknown datasource id(s) for retrieval tools: ${unknown.join(", ")} (configured: ${known})`);
		}
		const specs: SingleDatasourceToolSpec[] = catalog
			.filter((entry) => wanted.includes(entry.datasourceId))
			.map((entry) => ({
				datasourceId: entry.datasourceId,
				description: entry.description,
				instanceScopes: entry.sourceScopes
					.filter((source) => source.split("/").filter((segment) => segment.length > 0).length === 2)
					.slice(0, MAX_INSTANCE_SCOPES),
			}));
		const tools = [
			...(options.searchAll === true ? [createSearchAllDocumentsTool(agent)] : []),
			...(includeLightfind ? [createLightFindSearchTool(agent)] : []),
			...createSingleDatasourceSearchTools(agent, specs),
		].map((tool) => toToolDefinition(tool));
		return {
			tools,
			dispose: async () => {
				await agent.stopLightfind().catch(() => undefined);
				await rm(scratch, { recursive: true, force: true });
			},
		};
	} catch (error) {
		await agent.stopLightfind().catch(() => undefined);
		await rm(scratch, { recursive: true, force: true });
		throw error;
	}
}
