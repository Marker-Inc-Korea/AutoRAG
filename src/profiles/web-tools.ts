import type { ToolDefinition } from "@earendil-works/pi-coding-agent";
import { EvidenceLedger } from "../agent/evidence-ledger.ts";
import { toToolDefinition } from "../agent/pi-session.ts";
import { createWebFetchTool, type WebFetchToolOptions } from "../agent/web-fetch-tool.ts";
import { createWebSearchTool, type WebSearchToolOptions } from "../agent/web-search-tool.ts";

export interface WebToolsOptions {
	readonly search?: WebSearchToolOptions | false;
	readonly fetch?: WebFetchToolOptions | false;
}

export function createWebTools(options: WebToolsOptions = {}): readonly ToolDefinition[] {
	const ledger = new EvidenceLedger();
	return [
		...(options.search === false ? [] : [toToolDefinition(createWebSearchTool(options.search ?? {}, ledger))]),
		...(options.fetch === false ? [] : [toToolDefinition(createWebFetchTool(options.fetch ?? {}, ledger))]),
	];
}
