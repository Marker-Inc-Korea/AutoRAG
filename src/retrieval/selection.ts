import type { RetrievalMethod } from "./types.ts";

export interface DatasourceCatalogEntry {
	readonly datasourceId: string;
	readonly name: string;
	readonly type: string;
	readonly contentType?: string;
	readonly description: string;
	readonly tags: readonly string[];
	readonly capabilities: readonly string[];
	readonly status: "active" | "stub";
	readonly sourceScopes: readonly string[];
}

export interface RetrievalSelection {
	readonly datasourceIds?: readonly string[];
	readonly methods?: readonly string[];
	readonly local?: boolean;
}

export type RetrievalSelectionErrorCode = "unknown-method" | "unknown-datasource";

export class RetrievalSelectionError extends Error {
	readonly code: RetrievalSelectionErrorCode;

	constructor(code: RetrievalSelectionErrorCode, message: string) {
		super(message);
		this.name = "RetrievalSelectionError";
		this.code = code;
	}
}

export function resolveSelectedMethods(
	methods: readonly RetrievalMethod[],
	selection: RetrievalSelection,
	datasourceIds: readonly string[],
): RetrievalMethod[] {
	const byName = new Map<string, RetrievalMethod>();
	for (const method of methods) {
		const name = method.describe().name;
		if (!byName.has(name)) byName.set(name, method);
	}
	const knownIds = new Set(datasourceIds);

	if (selection.methods !== undefined) {
		for (const name of selection.methods) {
			if (!byName.has(name)) {
				throw new RetrievalSelectionError("unknown-method", `Unknown retrieval method "${name}" was selected.`);
			}
		}
	}

	const explicitDatasources = selection.datasourceIds !== undefined;
	if (selection.datasourceIds !== undefined) {
		for (const id of selection.datasourceIds) {
			if (knownIds.has(id)) continue;
			throw new RetrievalSelectionError(
				"unknown-datasource",
				`Datasource "${id}" is not configured and cannot be selected.`,
			);
		}
	}

	const selectedIds = selection.datasourceIds === undefined ? undefined : new Set(selection.datasourceIds);
	const includeLocal = explicitDatasources ? selection.local === true : selection.local !== false;
	const methodFilter = selection.methods === undefined ? undefined : new Set(selection.methods);

	const out: RetrievalMethod[] = [];
	for (const method of methods) {
		const descriptor = method.describe();
		if (descriptor.datasourceId !== undefined) {
			if (selectedIds !== undefined && !selectedIds.has(descriptor.datasourceId)) continue;
		} else if (!includeLocal) {
			continue;
		}
		if (methodFilter !== undefined && !methodFilter.has(descriptor.name)) continue;
		out.push(method);
	}
	return out;
}

export function derivedDatasourceIds(methods: readonly RetrievalMethod[]): string[] {
	const ids = new Set<string>();
	for (const method of methods) {
		const datasourceId = method.describe().datasourceId;
		if (datasourceId === undefined) continue;
		ids.add(datasourceId);
	}
	return [...ids];
}
