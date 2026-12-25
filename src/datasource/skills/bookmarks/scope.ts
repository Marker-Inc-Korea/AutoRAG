import { sanitizeIdSegment } from "../../connector.ts";
import { datasourceSourceHasFragment, matchesDatasourceScope, normalizeVirtualPath } from "../../scope.ts";

export type ParsedBookmarkScope =
	| {
			readonly ok: true;
			readonly scope: string | undefined;
			readonly rawSegments?: readonly (readonly [number, string])[];
	  }
	| { readonly ok: false };

function escapeRegExp(literal: string): string {
	return literal.replace(/[.*+?^${}()|[\]\\]/gu, "\\$&");
}

function segmentGlobMatches(pattern: string, literal: string): boolean {
	if (pattern === "**" || pattern === "*") return true;
	if (!pattern.includes("*")) return pattern === literal;
	const regex = new RegExp(`^${escapeRegExp(pattern).replace(/\\\*/gu, "[^/]*")}$`, "u");
	return regex.test(literal);
}

export function parseBookmarkScope(
	scope: string | undefined,
	skillName: string,
	instanceId: string,
): ParsedBookmarkScope {
	if (scope === undefined) return { ok: true, scope: undefined };
	if (scope.includes("\0") || scope.includes("\\") || datasourceSourceHasFragment(scope)) return { ok: false };
	const normalized = normalizeVirtualPath(scope);
	if (normalized === "/") return { ok: true, scope: undefined };
	const segments = normalized.slice(1).split("/");
	if (segments.some((segment) => segment.length === 0 || segment === "." || segment === "..")) {
		return { ok: false };
	}

	let hierarchyStart: number;
	if (segments[0] === "**") {
		hierarchyStart = 1;
	} else if (
		segments.length > 2 &&
		segmentGlobMatches(segments[0]!, skillName) &&
		(segments[1] === "**" || segmentGlobMatches(segments[1]!, instanceId))
	) {
		hierarchyStart = 2;
	} else {
		return { ok: true, scope: normalized };
	}

	const rawSegments: Array<readonly [number, string]> = [];
	let seenDoubleStar = false;
	const mapped = segments.map((segment, index) => {
		if (index < hierarchyStart) return segment;
		if (segment === "**") seenDoubleStar = true;
		if (segment.includes("*")) return segment;
		const sanitized = sanitizeIdSegment(segment);
		if (!seenDoubleStar && sanitized !== segment) {
			rawSegments.push([index - hierarchyStart, segment]);
		}
		return sanitized;
	});
	const joined = `/${mapped.join("/")}`;
	const last = mapped[mapped.length - 1] ?? "";
	const parent = mapped[mapped.length - 2];
	const finalScope =
		!joined.includes("*") && mapped.length > 2 && parent !== "chunks" && /\.[^/.]+$/u.test(last)
			? `${joined}/**`
			: joined;
	return {
		ok: true,
		scope: finalScope,
		...(rawSegments.length > 0 ? { rawSegments } : {}),
	};
}

export function matchesRawBookmarkHierarchy(
	rawSegments: readonly (readonly [number, string])[] | undefined,
	metadata: Readonly<Record<string, unknown>>,
): boolean {
	if (rawSegments === undefined || rawSegments.length === 0) return true;
	if (
		typeof metadata.browser !== "string" ||
		typeof metadata.profile !== "string" ||
		!Array.isArray(metadata.folders)
	) {
		return true;
	}
	const rawHierarchy = [
		metadata.browser,
		metadata.profile,
		...metadata.folders.filter((entry): entry is string => typeof entry === "string"),
	];
	return rawSegments.every(([index, expected]) => rawHierarchy[index] === expected);
}

export function normalizeBookmarkScope(
	scope: string | undefined,
	skillName: string,
	instanceId: string,
): string | undefined {
	const parsed = parseBookmarkScope(scope, skillName, instanceId);
	return parsed.ok ? parsed.scope : "/#invalid-bookmark-scope";
}

export function bookmarkScopeCanMatchInstance(normalizedScope: string, instanceRoot: string): boolean {
	if (matchesDatasourceScope(normalizedScope, instanceRoot) || matchesDatasourceScope(instanceRoot, normalizedScope)) {
		return true;
	}
	const scopeSegments = normalizeVirtualPath(normalizedScope).slice(1).split("/");
	const rootSegments = normalizeVirtualPath(instanceRoot).slice(1).split("/");
	if (scopeSegments[0] === "**") return true;
	if (scopeSegments.length >= 2 && rootSegments.length >= 2) {
		return (
			segmentGlobMatches(scopeSegments[0]!, rootSegments[0]!) &&
			(scopeSegments[1] === "**" || segmentGlobMatches(scopeSegments[1]!, rootSegments[1]!))
		);
	}
	return false;
}
