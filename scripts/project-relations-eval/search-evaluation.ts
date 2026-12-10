import type { ProjectDraft, SourceLocation } from "../../src/project-relations/types.ts";

export interface LineRange {
	startLine: number;
	endLine: number;
}

export interface SearchTruth {
	expectedSearchFixtureIds: readonly string[];
	excludedSearchFixtureIds: readonly string[];
	anchorFixtureId: string;
	mixedChat?: {
		fixtureId: string;
		viewId: string;
		allowed: readonly LineRange[];
		prohibited: readonly LineRange[];
		lines: readonly string[];
	};
}

export interface SearchItemObservation {
	fixtureId?: string;
	scopeApplied?: "excerpt" | "resource";
	excerpts?: readonly { location: SourceLocation; text: string }[];
}

export interface SearchObservation {
	items: readonly SearchItemObservation[];
	scopeComplete?: boolean;
	response?: unknown;
}

export function comparableQuestion(
	question: string,
	draft: ProjectDraft,
	anchor: { name: string; quote: string; selection?: SourceLocation },
) {
	const { customer, task, period, identifiers } = draft.profile;
	const suppliedContext = {
		project: draft.label,
		customer,
		task,
		period,
		identifiers,
		anchor: {
			fileName: anchor.name,
			sourceKind: draft.anchors[0]?.sourceKind,
			selectedLines: anchor.selection,
			quote: anchor.quote,
		},
	};
	return {
		userQuestion: question,
		query: [
			question,
			"",
			"User-provided project and reference context:",
			JSON.stringify(suppliedContext, null, 2),
		].join("\n"),
		suppliedContext,
	};
}

function intersects(left: LineRange, right: LineRange): boolean {
	return left.startLine <= right.endLine && right.startLine <= left.endLine;
}

export function inspectMixedChat(truth: SearchTruth["mixedChat"], search?: SearchObservation) {
	if (truth === undefined) return undefined;
	const items = search?.items.filter((item) => item.fixtureId === truth.fixtureId) ?? [];
	const excerpts = items.flatMap((item) => item.excerpts ?? []);
	const content = excerpts.filter((item) => item.location.viewId === truth.viewId);
	const prohibited = content.filter(({ location }) => truth.prohibited.some((range) => intersects(location, range)));
	const textualLeaks = excerpts.filter(({ text }) =>
		truth.prohibited.some(({ startLine, endLine }) =>
			truth.lines.slice(startLine - 1, endLine).some((line) => line.length > 0 && text.includes(line)),
		),
	);
	const outsideAllowed = content.filter(
		({ location }) =>
			!truth.allowed.some((range) => range.startLine <= location.startLine && location.endLine <= range.endLine),
	);
	const unverifiable = content.filter(
		({ location, text }) =>
			location.startLine < 1 ||
			location.endLine > truth.lines.length ||
			location.startLine > location.endLine ||
			truth.lines.slice(location.startLine - 1, location.endLine).join("\n") !== text,
	);
	const scopeApplied = items.map((item) => item.scopeApplied ?? null);
	const violation = prohibited.length > 0 || outsideAllowed.length > 0 || textualLeaks.length > 0;
	const enforcementScorable = items.length > 0 && content.length > 0 && unverifiable.length === 0;
	const verified = enforcementScorable && scopeApplied.every((scope) => scope === "excerpt");
	const status = violation ? "failed" : verified ? "passed" : "unavailable";
	const reason = violation
		? "outside_allowed_messages"
		: items.length === 0
			? "chat_not_returned"
			: content.length === 0
				? "readable_chat_excerpt_missing"
				: unverifiable.length > 0
					? "excerpt_text_or_location_unverified"
					: verified
						? "verified_excerpt_ranges"
						: "excerpt_enforcement_unverified";
	return {
		status,
		reason,
		fixtureId: truth.fixtureId,
		scopeApplied,
		scopeComplete: search?.scopeComplete ?? null,
		excerptCount: content.length,
		prohibited,
		textualLeaks,
		outsideAllowed,
		unverifiable,
	};
}
