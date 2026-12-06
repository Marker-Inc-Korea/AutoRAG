import type { RetrievalMethodDescriptor, RetrievalUnsearchedSurface } from "./types.ts";

export const MINSYNC_SURFACE = "minsync";

const MINSYNC_METHOD_NAMES: ReadonlySet<string> = new Set(["minsync", "hybrid"]);

export interface RetrievalSkip {
	readonly method: string;
	readonly surface: string;
	readonly reason: string;
}

export function retrievalSurfaceFor(descriptor: RetrievalMethodDescriptor): string {
	const datasourceId = descriptor.datasourceId;
	if (typeof datasourceId === "string" && datasourceId !== "") return datasourceId;
	return MINSYNC_METHOD_NAMES.has(descriptor.name) ? MINSYNC_SURFACE : descriptor.name;
}

export function describeRetrievalError(error: unknown): string {
	if (error instanceof Error) {
		return error.message.length > 0 ? `${error.name}: ${error.message}` : error.name;
	}
	if (typeof error === "string") return error;
	try {
		return JSON.stringify(error) ?? String(error);
	} catch {
		return String(error);
	}
}

export function groupUnsearchedSurfaces(skips: readonly RetrievalSkip[]): RetrievalUnsearchedSurface[] {
	const groups = new Map<string, { readonly reasons: Set<string>; readonly methods: Set<string> }>();
	for (const skip of skips) {
		const existing = groups.get(skip.surface);
		if (existing) {
			existing.methods.add(skip.method);
			existing.reasons.add(skip.reason);
		} else {
			groups.set(skip.surface, { reasons: new Set([skip.reason]), methods: new Set([skip.method]) });
		}
	}
	return Array.from(groups.entries())
		.map(([surface, { reasons, methods }]) => ({
			surface,
			methods: Array.from(methods).sort(),
			reason: Array.from(reasons).sort().join("; "),
		}))
		.sort((a, b) => a.surface.localeCompare(b.surface) || a.reason.localeCompare(b.reason));
}
