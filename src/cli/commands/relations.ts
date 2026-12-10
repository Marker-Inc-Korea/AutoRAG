import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { createAutoRAGLite } from "../../core.ts";
import type { LanguageTag } from "../../language.ts";
import { createDefaultParserRegistry } from "../../parser/defaults.ts";
import type { RelationsServices } from "../../project-relations/ports.ts";
import { createRelationsRepository } from "../../project-relations/repository.ts";
import { createProjectRetrieval } from "../../project-relations/retrieval/index.ts";
import {
	type AnchorInput,
	type BuildRelationsData,
	type OperationResult,
	type OperationStats,
	OVERRIDE_STATES,
	type Override,
	type OverrideState,
	type Project,
	type ProjectDraft,
	type ProjectProfile,
	type ProjectSearchData,
	RELATIONS_SCHEMA_VERSION,
	type RelationDiagnostic,
	type RelationsCommand,
	type RelationsSuccess,
	type SourceKind,
	type SourceLocation,
} from "../../project-relations/types.ts";
import { ConfigError, resolveConfigReadOnly } from "../config.ts";
import { renderError } from "../output.ts";
import { createConfiguredRelationsServices } from "../relations-runtime.ts";
import { abortOnSignal, SIGNAL_EXIT_CODES } from "../signal-abort.ts";
import type { CommandContext } from "./types.ts";

export interface RelationsCliDependencies {
	readonly services: RelationsServices;
	readonly resolveWorkspace: (ctx: CommandContext) => string;
}

export type RelationsDependencyLoader = (ctx: CommandContext) => Promise<RelationsCliDependencies>;

export class RelationsUsageError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "RelationsUsageError";
	}
}

const SOURCE_KINDS: readonly SourceKind[] = ["eml", "kakao_txt", "document"];

const RELATIONS_USAGE_HINT =
	"Usage: autorag relations project add --input FILE | project list | build --project ID | show --project ID | correct --project ID --resource ID --state include|exclude|auto";

export function resolveRelationsWorkspace(ctx: CommandContext): string {
	const config = resolveConfigReadOnly({ flags: ctx.flags, cwd: ctx.cwd });
	return resolve(ctx.cwd, config.workspacePath);
}

export async function loadDefaultRelationsDependencies(ctx: CommandContext): Promise<RelationsCliDependencies> {
	const lite = createAutoRAGLite({ flags: ctx.flags, cwd: ctx.cwd, readOnly: true });
	const workspacePath = resolve(ctx.cwd, lite.config.workspacePath);
	const config = { ...lite.config, workspacePath };
	const parsers = createDefaultParserRegistry({
		...(config.languages === undefined ? {} : { languages: config.languages as LanguageTag[] }),
		ocr: { enabled: false },
	});
	const services = await createConfiguredRelationsServices(config, {
		repositoryFactory: createRelationsRepository,
		retrieval: createProjectRetrieval({ engine: lite, parsers }),
	});
	return { services, resolveWorkspace: () => workspacePath };
}

export async function runRelations(
	ctx: CommandContext,
	loadDependencies: RelationsDependencyLoader = loadDefaultRelationsDependencies,
): Promise<number> {
	const stop = abortOnSignal();
	try {
		const request = parseRelationsRequest(ctx);
		const dependencies = await loadDependencies(ctx);
		const workspacePath = dependencies.resolveWorkspace(ctx);
		const options = { signal: stop.signal };
		const { services } = dependencies;
		switch (request.kind) {
			case "project.add": {
				const result = await services.addProject({ workspacePath, draft: request.draft }, options);
				return emit(ctx, "relations.project.add", result, renderProject);
			}
			case "project.list": {
				const result = await services.listProjects({ workspacePath }, options);
				return emit(ctx, "relations.project.list", result, renderProjectList);
			}
			case "build": {
				const result = await services.buildRelations(
					{
						workspacePath,
						projectId: request.projectId,
						...(request.query === undefined ? {} : { query: request.query }),
						...(request.limits === undefined ? {} : { limits: request.limits }),
						...(request.rejudge ? { rejudge: true } : {}),
					},
					options,
				);
				return emit(ctx, "relations.build", result, renderBuild);
			}
			case "show": {
				const result = await services.searchProject(
					{
						workspacePath,
						projectId: request.projectId,
						...(request.query === undefined ? {} : { query: request.query }),
						...(request.topK === undefined ? {} : { topK: request.topK }),
					},
					options,
				);
				return emit(ctx, "relations.show", result, renderSearch);
			}
			case "correct": {
				const result = await services.setOverride(
					{
						workspacePath,
						projectId: request.projectId,
						resourceId: request.resourceId,
						state: request.state,
					},
					options,
				);
				return emit(ctx, "relations.correct", result, renderOverride);
			}
		}
	} catch (error) {
		if (stop.received !== undefined) {
			ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
			return SIGNAL_EXIT_CODES[stop.received];
		}
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		return error instanceof RelationsUsageError || error instanceof ConfigError ? 2 : 1;
	} finally {
		stop.dispose();
	}
}

type RelationsRequest =
	| { readonly kind: "project.add"; readonly draft: ProjectDraft }
	| { readonly kind: "project.list" }
	| {
			readonly kind: "build";
			readonly projectId: string;
			readonly query?: string;
			readonly limits?: { maxCandidates?: number; maxAdditionalSearches?: number };
			readonly rejudge: boolean;
	  }
	| { readonly kind: "show"; readonly projectId: string; readonly query?: string; readonly topK?: number }
	| {
			readonly kind: "correct";
			readonly projectId: string;
			readonly resourceId: string;
			readonly state: OverrideState;
	  };

const ALLOWED_FLAGS: Readonly<Record<RelationsRequest["kind"], readonly string[]>> = {
	"project.add": ["input"],
	"project.list": [],
	build: ["project", "query", "max-candidates", "max-additional-searches", "rejudge"],
	show: ["project", "query", "top-k"],
	correct: ["project", "resource", "state"],
};

const RELATIONS_FLAGS = new Set([
	"input",
	"project",
	"query",
	"max-candidates",
	"max-additional-searches",
	"rejudge",
	"top-k",
	"resource",
	"state",
]);

export function parseRelationsRequest(ctx: CommandContext): RelationsRequest {
	const [first, second, ...rest] = ctx.positionals;
	const kind = requestKind(first, second);
	const extra = kind.startsWith("project.") ? rest : [second, ...rest].filter((value) => value !== undefined);
	if (extra.length > 0) throw new RelationsUsageError(`Unexpected argument: ${extra[0]}`);
	rejectForeignFlags(ctx, kind);
	switch (kind) {
		case "project.add":
			return { kind, draft: readDraft(ctx) };
		case "project.list":
			return { kind };
		case "build": {
			const query = optionalText(ctx, "query");
			const maxCandidates = optionalInteger(ctx, "max-candidates", 1, 100);
			const maxAdditionalSearches = optionalInteger(ctx, "max-additional-searches", 0, 1);
			const limits = {
				...(maxCandidates === undefined ? {} : { maxCandidates }),
				...(maxAdditionalSearches === undefined ? {} : { maxAdditionalSearches }),
			};
			return {
				kind,
				projectId: requiredText(ctx, "project"),
				...(query === undefined ? {} : { query }),
				...(Object.keys(limits).length === 0 ? {} : { limits }),
				rejudge: ctx.flags.rejudge === true,
			};
		}
		case "show": {
			const query = optionalText(ctx, "query");
			const topK = optionalInteger(ctx, "top-k", 1, Number.MAX_SAFE_INTEGER);
			return {
				kind,
				projectId: requiredText(ctx, "project"),
				...(query === undefined ? {} : { query }),
				...(topK === undefined ? {} : { topK }),
			};
		}
		case "correct": {
			const state = requiredText(ctx, "state");
			if (!(OVERRIDE_STATES as readonly string[]).includes(state)) {
				throw new RelationsUsageError(`--state must be one of ${OVERRIDE_STATES.join(", ")}`);
			}
			return {
				kind,
				projectId: requiredText(ctx, "project"),
				resourceId: requiredText(ctx, "resource"),
				state: state as OverrideState,
			};
		}
	}
}

function requestKind(first: string | undefined, second: string | undefined): RelationsRequest["kind"] {
	if (first === "project") {
		if (second === "add") return "project.add";
		if (second === "list") return "project.list";
		throw new RelationsUsageError(
			second === undefined
				? `Missing project subcommand. ${RELATIONS_USAGE_HINT}`
				: `Unknown project subcommand: ${second}`,
		);
	}
	if (first === "build" || first === "show" || first === "correct") return first;
	throw new RelationsUsageError(
		first === undefined
			? `Missing relations subcommand. ${RELATIONS_USAGE_HINT}`
			: `Unknown relations subcommand: ${first}`,
	);
}

function rejectForeignFlags(ctx: CommandContext, kind: RelationsRequest["kind"]): void {
	const allowed = new Set(ALLOWED_FLAGS[kind]);
	for (const [key, value] of Object.entries(ctx.flags)) {
		if (value === undefined || !RELATIONS_FLAGS.has(key) || allowed.has(key)) continue;
		throw new RelationsUsageError(`Flag --${key} is not accepted by relations ${kind.replace(".", " ")}`);
	}
}

function requiredText(ctx: CommandContext, key: string): string {
	const value = optionalText(ctx, key);
	if (value === undefined) throw new RelationsUsageError(`Missing required flag --${key}`);
	return value;
}

function optionalText(ctx: CommandContext, key: string): string | undefined {
	const value = ctx.flags[key];
	if (value === undefined) return undefined;
	if (typeof value !== "string" || value.trim().length === 0) {
		throw new RelationsUsageError(`Flag --${key} requires a non-empty value`);
	}
	return value;
}

function optionalInteger(ctx: CommandContext, key: string, minimum: number, maximum: number): number | undefined {
	const text = optionalText(ctx, key);
	if (text === undefined) return undefined;
	const range =
		maximum === Number.MAX_SAFE_INTEGER ? `an integer >= ${minimum}` : `an integer from ${minimum} to ${maximum}`;
	if (!/^\d+$/.test(text.trim())) throw new RelationsUsageError(`Flag --${key} must be ${range}`);
	const value = Number(text.trim());
	if (!Number.isSafeInteger(value) || value < minimum || value > maximum) {
		throw new RelationsUsageError(`Flag --${key} must be ${range}`);
	}
	return value;
}

function readDraft(ctx: CommandContext): ProjectDraft {
	const path = resolve(ctx.cwd, requiredText(ctx, "input"));
	let text: string;
	try {
		text = readFileSync(path, "utf8");
	} catch (error) {
		throw new RelationsUsageError(
			`Cannot read --input ${path}: ${error instanceof Error ? error.message : String(error)}`,
		);
	}
	let raw: unknown;
	try {
		raw = JSON.parse(text);
	} catch (error) {
		throw new RelationsUsageError(
			`--input ${path} is not valid JSON: ${error instanceof Error ? error.message : String(error)}`,
		);
	}
	return parseDraft(raw, path);
}

export function parseDraft(raw: unknown, origin: string): ProjectDraft {
	const at = (field: string): string => `${origin}: ${field}`;
	if (!isRecord(raw)) throw new RelationsUsageError(at("project draft must be a JSON object"));
	const label = raw.label;
	if (typeof label !== "string" || label.trim().length === 0) {
		throw new RelationsUsageError(at("label must be a non-empty string"));
	}
	const profile = parseProfile(raw.profile ?? {}, at);
	if (!Array.isArray(raw.anchors) || raw.anchors.length === 0) {
		throw new RelationsUsageError(at("anchors must be a non-empty array"));
	}
	const anchors = raw.anchors.map((anchor, index) => parseAnchor(anchor, `anchors[${index}]`, at));
	return { label, profile, anchors };
}

function parseProfile(raw: unknown, at: (field: string) => string): ProjectProfile {
	if (!isRecord(raw)) throw new RelationsUsageError(at("profile must be an object"));
	const profile: { -readonly [K in keyof ProjectProfile]: ProjectProfile[K] } = {};
	for (const key of ["customer", "task", "period"] as const) {
		const value = raw[key];
		if (value === undefined) continue;
		if (typeof value !== "string") throw new RelationsUsageError(at(`profile.${key} must be a string`));
		profile[key] = value;
	}
	if (raw.identifiers !== undefined) {
		if (!Array.isArray(raw.identifiers) || raw.identifiers.some((value) => typeof value !== "string")) {
			throw new RelationsUsageError(at("profile.identifiers must be an array of strings"));
		}
		profile.identifiers = raw.identifiers as string[];
	}
	return profile;
}

function parseAnchor(raw: unknown, field: string, at: (field: string) => string): AnchorInput {
	if (!isRecord(raw)) throw new RelationsUsageError(at(`${field} must be an object`));
	const sourceKind = raw.sourceKind;
	if (typeof sourceKind !== "string" || !(SOURCE_KINDS as readonly string[]).includes(sourceKind)) {
		throw new RelationsUsageError(at(`${field}.sourceKind must be one of ${SOURCE_KINDS.join(", ")}`));
	}
	const locator = raw.locator;
	if (typeof locator !== "string" || locator.trim().length === 0) {
		throw new RelationsUsageError(at(`${field}.locator must be a non-empty string`));
	}
	if (raw.selection === undefined) return { sourceKind: sourceKind as SourceKind, locator };
	return { sourceKind: sourceKind as SourceKind, locator, selection: parseSelection(raw.selection, field, at) };
}

function parseSelection(raw: unknown, field: string, at: (field: string) => string): SourceLocation {
	if (!isRecord(raw)) throw new RelationsUsageError(at(`${field}.selection must be an object`));
	const { viewId, startLine, endLine } = raw;
	if (typeof viewId !== "string" || viewId.trim().length === 0) {
		throw new RelationsUsageError(at(`${field}.selection.viewId must be a non-empty string`));
	}
	if (!Number.isSafeInteger(startLine) || (startLine as number) < 1) {
		throw new RelationsUsageError(at(`${field}.selection.startLine must be an integer >= 1`));
	}
	if (!Number.isSafeInteger(endLine) || (endLine as number) < (startLine as number)) {
		throw new RelationsUsageError(at(`${field}.selection.endLine must be an integer >= startLine`));
	}
	return { viewId, startLine: startLine as number, endLine: endLine as number };
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function emit<T>(
	ctx: CommandContext,
	command: RelationsCommand,
	result: OperationResult<T>,
	render: (data: T) => readonly string[],
): number {
	if (ctx.json) {
		const envelope: RelationsSuccess<T> = {
			ok: true,
			schemaVersion: RELATIONS_SCHEMA_VERSION,
			command,
			data: result.data,
			diagnostics: result.diagnostics,
			stats: result.stats,
		};
		ctx.stdout(JSON.stringify(envelope, null, 2));
		return 0;
	}
	ctx.stdout([...render(result.data), ...renderDiagnostics(result.diagnostics), renderStats(result.stats)].join("\n"));
	return 0;
}

function renderProject(project: Project): readonly string[] {
	return [
		`project added: ${project.label}`,
		`  id: ${project.projectId}`,
		`  anchors: ${project.anchors.length}`,
		`  context version: ${project.contextVersion}`,
	];
}

function renderProjectList(projects: readonly Project[]): readonly string[] {
	if (projects.length === 0) return ["projects: none"];
	return [
		`projects: ${projects.length}`,
		...projects.map(
			(project) =>
				`  ${project.projectId}  ${project.label}  anchors ${project.anchors.length}  updated ${project.updatedAt}`,
		),
	];
}

function renderBuild(data: BuildRelationsData): readonly string[] {
	return [
		`relations build: project ${data.projectId}`,
		`  candidates: ${data.candidateCount}${data.truncated ? " (truncated by limits)" : ""}`,
		`  decisions: ${data.decisionCount}`,
		`  stored: ${data.storedCount}`,
		`  invalid evidence: ${data.invalidEvidenceCount}`,
		...data.decisions.map(
			(decision) =>
				`  - ${decision.relation}  ${decision.resourceId}  confidence ${decision.modelConfidence}  evidence ${decision.validationStatus}`,
		),
	];
}

function renderSearch(data: ProjectSearchData): readonly string[] {
	const lines = [
		`relations show: project ${data.projectId}${data.query === undefined ? "" : ` query "${data.query}"`}`,
		`  items: ${data.items.length}`,
		`  excluded: ${data.excludedResourceIds.length}`,
		`  stale: ${data.staleResourceIds.length}`,
	];
	if (!data.scopeComplete) {
		lines.push(
			"  scope incomplete: results were filtered from a bounded global search; lower-ranked project sources may be missing",
		);
	}
	for (const item of data.items) {
		const relation = item.relation ?? "unjudged";
		lines.push(
			`  - [${relation}${item.override === "auto" ? "" : `, ${item.override}`}] ${item.resource.locator} (${item.freshness}, ${item.scopeApplied} scope)`,
		);
		for (const evidence of item.evidence) lines.push(`      evidence: "${evidence.quote}"`);
	}
	return lines;
}

function renderOverride(override: Override): readonly string[] {
	return [`correction saved: ${override.resourceId} -> ${override.state} (project ${override.projectId})`];
}

function renderDiagnostics(diagnostics: readonly RelationDiagnostic[]): readonly string[] {
	return diagnostics.map(
		(diagnostic) =>
			`  ${diagnostic.severity}: ${diagnostic.code}: ${diagnostic.message}${diagnostic.resourceId === undefined ? "" : ` (${diagnostic.resourceId})`}`,
	);
}

function renderStats(stats: OperationStats): string {
	const tokens = stats.usage?.totalTokens;
	return `  stats: ${Math.round(stats.durationMs)} ms, retrieval calls ${stats.retrievalCalls}, model calls ${stats.modelCalls}${tokens === undefined ? "" : `, tokens ${tokens}`}`;
}
