import { join } from "node:path";

export const AUTORAG_DIRNAME = ".autorag";
export const DATASOURCES_DIRNAME = "datasources";
export const DISCRAWL_DATASOURCE_DIRNAME = "discrawl";

export const DISCRAWL_SOURCE_KIND = "discord" as const;

export function discrawlDatasourceRoot(workspaceRoot: string): string {
	return join(workspaceRoot, AUTORAG_DIRNAME, DATASOURCES_DIRNAME, DISCRAWL_DATASOURCE_DIRNAME);
}

export function discrawlConfigPath(workspaceRoot: string): string {
	return join(discrawlDatasourceRoot(workspaceRoot), "config.toml");
}

export function discrawlDatabasePath(workspaceRoot: string): string {
	return join(discrawlDatasourceRoot(workspaceRoot), "discrawl.db");
}

export function discrawlSourcePath(instanceId: string, messageId: string): string {
	return `/${DISCRAWL_SOURCE_KIND}/${instanceId}/chunks/${messageId}`;
}

export function parseDiscrawlSourcePath(
	source: string,
): { readonly instanceId: string; readonly messageId: string } | undefined {
	const match = /^\/discord\/([^/]+)\/chunks\/([^/]+)$/.exec(source);
	if (match === null) return undefined;
	const [, instanceId, messageId] = match;
	if (instanceId === undefined || messageId === undefined) return undefined;
	return { instanceId, messageId };
}
