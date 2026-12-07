import { join } from "node:path";

export const AUTORAG_DIRNAME = ".autorag";
export const DATASOURCES_DIRNAME = "datasources";
export const LAZYKATOK_DATASOURCE_DIRNAME = "lazykatok";

export const LAZYKATOK_SOURCE_KIND = "kakao" as const;

export function lazykatokDatasourceRoot(workspaceRoot: string): string {
	return join(workspaceRoot, AUTORAG_DIRNAME, DATASOURCES_DIRNAME, LAZYKATOK_DATASOURCE_DIRNAME);
}

export function lazykatokIndexPath(workspaceRoot: string): string {
	return join(lazykatokDatasourceRoot(workspaceRoot), "index");
}

export function lazykatokChunksPath(workspaceRoot: string): string {
	return join(lazykatokDatasourceRoot(workspaceRoot), "chunks");
}

export function lazykatokSyncPath(workspaceRoot: string): string {
	return join(lazykatokDatasourceRoot(workspaceRoot), "sync");
}

export function lazykatokSourcePath(instanceId: string, chunkId: string): string {
	return `/${LAZYKATOK_SOURCE_KIND}/${instanceId}/chunks/${chunkId}`;
}

export function parseLazykatokSourcePath(
	source: string,
): { readonly instanceId: string; readonly chunkId: string } | undefined {
	const match = /^\/kakao\/([^/]+)\/chunks\/([^/]+)$/.exec(source);
	if (match === null) return undefined;
	const [, instanceId, chunkId] = match;
	if (instanceId === undefined || chunkId === undefined) return undefined;
	return { instanceId, chunkId };
}
