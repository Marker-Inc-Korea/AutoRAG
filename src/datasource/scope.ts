import { compileVirtualPathScope, matchesVirtualPathScope, normalizeVirtualPath } from "../retrieval/scope.ts";
import type { RetrievalMethod, RetrievalResult } from "../retrieval/types.ts";

export type ResultsByMethod = Map<string, RetrievalResult[]>;

export const DATASOURCE_CHUNKS_SEGMENT = "chunks";

export function buildDatasourceInstanceSource(skillName: string, instanceId: string): string {
	return normalizeVirtualPath(`/${skillName}/${instanceId}`);
}

export function buildDatasourceChunkSource(skillName: string, instanceId: string, chunkId: string): string {
	return normalizeVirtualPath(`/${skillName}/${instanceId}/${DATASOURCE_CHUNKS_SEGMENT}/${chunkId}`);
}
export function datasourceSourcePath(skillName: string, instanceId: string, chunkId?: string): string {
	return chunkId === undefined
		? buildDatasourceInstanceSource(skillName, instanceId)
		: buildDatasourceChunkSource(skillName, instanceId, chunkId);
}

export function datasourceSourceHasFragment(source: string): boolean {
	return typeof source === "string" && source.includes("#");
}

export function isDatasourceSource(source: string): boolean {
	if (typeof source !== "string" || source.length === 0) return false;
	if (datasourceSourceHasFragment(source)) return false;
	const normalized = normalizeVirtualPath(source);
	return normalized !== "/";
}

export function matchesDatasourceScope(source: string, scope: string | undefined): boolean {
	if (datasourceSourceHasFragment(source)) return false;
	return matchesVirtualPathScope(source, scope);
}

export function datasourceChunkFilter(
	skillName: string,
	instanceId: string,
	scope: string | undefined,
): (chunkId: string) => boolean {
	const chunksRoot = buildDatasourceChunkSource(skillName, instanceId, "");
	if (datasourceSourceHasFragment(chunksRoot)) return () => false;
	if (scope === undefined) return (chunkId) => !datasourceSourceHasFragment(chunkId);
	const matches = compileVirtualPathScope(scope);
	const coversRoot = !scope.includes("*") && matches(chunksRoot);
	return (chunkId) => {
		if (datasourceSourceHasFragment(chunkId)) return false;
		if (/\s/u.test(chunkId)) return matches(buildDatasourceChunkSource(skillName, instanceId, chunkId));
		return coversRoot || matches(`${chunksRoot}/${chunkId}`);
	};
}

export function filterDatasourceScope(
	byMethod: ResultsByMethod,
	methods: readonly RetrievalMethod[],
	scope?: string,
): ResultsByMethod {
	const descriptors = new Map<string, RetrievalMethod>();
	for (const method of methods) {
		descriptors.set(method.describe().name, method);
	}

	const out: ResultsByMethod = new Map();
	for (const [name, results] of byMethod) {
		const method = descriptors.get(name);
		if (method === undefined) {
			out.set(name, results);
			continue;
		}
		const descriptor = method.describe();
		if (descriptor.datasourceId === undefined || !descriptor.capabilities.includes("scoped")) {
			out.set(name, results);
			continue;
		}
		const effectiveScope = method.normalizeScope !== undefined ? method.normalizeScope(scope) : scope;
		out.set(
			name,
			results.filter((result) => matchesDatasourceScope(result.source, effectiveScope)),
		);
	}
	return out;
}

export { matchesVirtualPathScope, normalizeVirtualPath } from "../retrieval/scope.ts";
