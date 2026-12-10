import { z } from "zod";
import { decisionSchema } from "../../src/project-relations/relation-store.ts";
import type { OperationStats, Override, ProjectDraft, RelationsCommand } from "../../src/project-relations/types.ts";
import type { CorrectionResult, RunObservation } from "./metrics.ts";

const operation = z.object({
	ok: z.literal(true),
	schemaVersion: z.literal(1),
	command: z.string(),
	data: z.unknown(),
	diagnostics: z.array(z.unknown()),
	stats: z.object({
		durationMs: z.number().nonnegative(),
		retrievalCalls: z.int().nonnegative(),
		modelCalls: z.int().nonnegative(),
		usage: z
			.object({
				inputTokens: z.int().nonnegative().optional(),
				outputTokens: z.int().nonnegative().optional(),
				totalTokens: z.int().nonnegative().optional(),
			})
			.optional(),
	}),
});

export function parseRelationsResponse(stdout: string, command: RelationsCommand) {
	const parsed = operation.parse(JSON.parse(stdout));
	if (parsed.command !== command || parsed.data === undefined)
		throw new SyntaxError(`Invalid envelope for ${command}`);
	return parsed;
}

const buildData = z.looseObject({
	projectId: z.string().min(1),
	contextVersion: z.string().min(1),
	candidateCount: z.int().nonnegative(),
	decisionCount: z.int().nonnegative(),
	storedCount: z.int().nonnegative(),
	invalidEvidenceCount: z.int().nonnegative(),
	truncated: z.boolean(),
	decisions: z.array(decisionSchema),
});
const showData = z.looseObject({
	items: z.array(z.looseObject({ resource: z.looseObject({ locator: z.string().min(1) }) })),
	scopeComplete: z.boolean(),
});

interface Metadata {
	invoke(args: readonly string[]): Promise<string>;
	writeDraft(draft: ProjectDraft): string;
	fixtureOf(locator: string): string | undefined;
	readRegistered(
		projectId: string,
	): Promise<{ resources: readonly { resourceId: string; locator: string }[]; overrides: readonly Override[] }>;
}

export function improvedAdapter(metadata: Metadata) {
	return async (draft: ProjectDraft, query: string, correctionId: string): Promise<RunObservation> => {
		const stats: OperationStats[] = [];
		const raw: { command: RelationsCommand; data: unknown; diagnostics: unknown[]; stats: OperationStats }[] = [];
		const call = async (command: RelationsCommand, args: readonly string[]) => {
			const parsed = parseRelationsResponse(await metadata.invoke([...args, "--json"]), command);
			stats.push(parsed.stats);
			raw.push(parsed as (typeof raw)[number]);
			return parsed.data;
		};
		const added = z
			.object({ projectId: z.string().min(1) })
			.parse(
				await call("relations.project.add", ["relations", "project", "add", "--input", metadata.writeDraft(draft)]),
			);
		const target = ["--project", added.projectId];
		const build = async (rejudge = false) =>
			buildData.parse(
				await call("relations.build", ["relations", "build", ...target, ...(rejudge ? ["--rejudge"] : [])]),
			);
		const show = async (search?: string) =>
			showData.parse(
				await call("relations.show", [
					"relations",
					"show",
					...target,
					...(search === undefined ? [] : ["--query", search]),
				]),
			);
		const firstBuild = await build();
		const firstSearch = await show();
		const issues: NonNullable<RunObservation["issues"]>[number][] = [];
		let searchFailed = false;
		try {
			await show(query);
		} catch (error) {
			searchFailed = true;
			issues.push({
				kind:
					error instanceof SyntaxError || error instanceof z.ZodError
						? "response_parse_failure"
						: "execution_failure",
				detail: String(error),
			});
		}
		const uncorrectedStats = [...stats];
		const registered = await metadata.readRegistered(added.projectId);
		const fixtureId = (locator: string) => metadata.fixtureOf(locator) ?? `outside-fixtures:${locator}`;
		const mapping = new Map(
			registered.resources.map((resource) => [resource.resourceId, fixtureId(resource.locator)]),
		);
		const fromResourceId = (id: string) => {
			const fixture = mapping.get(id);
			if (fixture === undefined) throw new Error(`Decision resource not found in repository snapshot: ${id}`);
			return fixture;
		};
		const includedOf = (search: z.infer<typeof showData>) => [
			...new Set(search.items.map((item) => fixtureId(item.resource.locator))),
		];
		const included = includedOf(firstSearch);
		const byDecision = firstBuild.decisions.map(
			(decision) => [fromResourceId(decision.resourceId), decision.relation] as const,
		);
		const validCandidateList =
			firstBuild.candidateCount === firstBuild.decisionCount &&
			firstBuild.decisionCount === firstBuild.decisions.length &&
			firstBuild.storedCount === firstBuild.decisions.length &&
			new Set(byDecision.map(([id]) => id)).size === byDecision.length;
		const citations = firstBuild.decisions.flatMap((decision) =>
			decision.evidence.map((item) => ({
				fixtureId: item.status === "valid" ? fromResourceId(item.resourceId) : fromResourceId(decision.resourceId),
				status: item.status,
				...(item.status === "invalid" ? { reason: item.code } : {}),
			})),
		);
		const corrections: CorrectionResult[] = [];
		const resourceId = [...mapping].find(([, id]) => id === correctionId)?.[0];
		if (resourceId !== undefined) {
			try {
				const choose = async (choice: Override["state"]) =>
					call("relations.correct", [
						"relations",
						"correct",
						...target,
						"--resource",
						resourceId,
						"--state",
						choice,
					]);
				const verify = async (
					step: CorrectionResult["step"],
					expected: Override["state"],
					expectedIncluded: boolean,
				) => {
					const search = await show();
					const stored = await metadata.readRegistered(added.projectId);
					const effectiveOverride =
						stored.overrides.find((override) => override.resourceId === resourceId)?.state ?? "auto";
					const includedNow = includedOf(search).includes(correctionId);
					corrections.push({
						step,
						effectiveOverride,
						included: includedNow,
						passed: effectiveOverride === expected && includedNow === expectedIncluded,
					});
				};
				await choose("include");
				await verify("include", "include", true);
				await choose("exclude");
				await verify("exclude", "exclude", false);
				await choose("auto");
				await verify("auto", "auto", included.includes(correctionId));
				await choose("include");
				await build(true);
				await verify("rejudge_retains_include", "include", true);
			} catch (error) {
				issues.push({ kind: "correction_failed", detail: String(error) });
			}
		} else {
			issues.push({
				kind: "evaluation_data_unavailable",
				detail: "Correction fixture was not registered",
				fixtureId: correctionId,
			});
		}
		const sum = (get: (operation: OperationStats) => number) =>
			uncorrectedStats.reduce((total, op) => total + get(op), 0);
		const usage = Object.fromEntries(
			(["inputTokens", "outputTokens", "totalTokens"] as const).flatMap((field) => {
				const modelOperations = uncorrectedStats.filter((op) => op.modelCalls > 0);
				const values = modelOperations.map((op) => op.usage?.[field]);
				return values.length > 0 && values.every((value) => value !== undefined)
					? [[field, values.reduce((total, value) => total + value, 0)]]
					: [];
			}),
		);
		return {
			status: searchFailed ? "failed" : "complete",
			...(validCandidateList ? { candidates: byDecision.map(([id]) => id) } : {}),
			relations: Object.fromEntries(byDecision),
			included,
			citations,
			...(resourceId !== undefined ? { corrections } : {}),
			stats: {
				durationMs: sum((op) => op.durationMs),
				retrievalCalls: sum((op) => op.retrievalCalls),
				modelCalls: sum((op) => op.modelCalls),
				usage,
			},
			issues,
			details: {
				operations: raw,
				candidateSource: validCandidateList ? "complete decision batch" : "unavailable",
				scopeComplete: firstSearch.scopeComplete,
				correctionOperations: stats.slice(uncorrectedStats.length),
			},
		};
	};
}
