import { createHash } from "node:crypto";
import type { ContentVersion, ContextVersion, Excerpt, ExcerptId, Project, SourceLocation } from "./types.ts";

function digest(value: string | Uint8Array): string {
	return createHash("sha256").update(value).digest("hex");
}

function locationValue(location: SourceLocation): readonly [string, number, number] {
	return [location.viewId, location.startLine, location.endLine];
}

export function createContentVersion(bytes: Uint8Array): ContentVersion {
	return digest(bytes);
}

export function createExcerptId(excerpt: Omit<Excerpt, "excerptId">): ExcerptId {
	return digest(
		JSON.stringify([1, excerpt.resourceId, excerpt.contentVersion, locationValue(excerpt.location), excerpt.text]),
	);
}

export function createContextVersion(input: Pick<Project, "label" | "profile" | "anchors">): ContextVersion {
	const anchors = input.anchors
		.map((anchor) =>
			JSON.stringify([
				anchor.resourceId,
				anchor.contentVersion,
				anchor.viewId,
				anchor.selection === undefined ? null : locationValue(anchor.selection),
			]),
		)
		.sort();
	return digest(
		JSON.stringify([
			1,
			input.label,
			input.profile.customer ?? null,
			input.profile.task ?? null,
			input.profile.period ?? null,
			[...(input.profile.identifiers ?? [])].sort(),
			anchors,
		]),
	);
}
