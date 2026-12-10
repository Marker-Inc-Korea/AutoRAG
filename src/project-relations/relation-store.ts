import { randomUUID } from "node:crypto";
import { closeSync, fsyncSync, lstatSync, mkdirSync, openSync, readFileSync, unlinkSync, writeFileSync } from "node:fs";
import { dirname, sep } from "node:path";
import { z } from "zod";
import { acquireFileLock, type FileLockHandle } from "../filesystem/file-lock.ts";
import { isRetryableRenameError, renameWithRetry } from "../mirror/atomic-write.ts";
import { resourceSchema, versionSchema } from "./resource-registry.ts";
import { type AutoDecision, type InvalidEvidence, type Project, RELATION_TYPES, type Resource } from "./types.ts";
import { createContextVersion } from "./versions.ts";

const SCHEMA_VERSION = 1;
const LOCK_WAIT_BUFFER = new Int32Array(new SharedArrayBuffer(Int32Array.BYTES_PER_ELEMENT));
const identifier = z.string().min(1);
const locationSchema = z
	.strictObject({
		viewId: identifier,
		startLine: z.int().positive(),
		endLine: z.int().positive(),
	})
	.refine((location) => location.startLine <= location.endLine, "Inverted source line range");

export const projectSchema = z.strictObject({
	projectId: identifier,
	label: identifier,
	profile: z.strictObject({
		customer: z.string().optional(),
		task: z.string().optional(),
		period: z.string().optional(),
		identifiers: z.array(z.string()).optional(),
	}),
	anchors: z
		.array(
			z.strictObject({
				resourceId: identifier,
				contentVersion: versionSchema,
				viewId: identifier,
				selection: locationSchema.optional(),
			}),
		)
		.min(1, "Project must have at least one anchor"),
	contextVersion: versionSchema,
	createdAt: identifier,
	updatedAt: identifier,
});

const evidenceSchema = z.discriminatedUnion("status", [
	z.strictObject({
		status: z.literal("valid"),
		excerptId: identifier,
		quote: z.string().refine((quote) => quote.trim().length > 0, "Empty valid quote"),
		resourceId: identifier,
		contentVersion: versionSchema,
		location: locationSchema,
	}),
	z.strictObject({
		status: z.literal("invalid"),
		excerptId: z.string(),
		quote: z.string(),
		code: z.custom<InvalidEvidence["code"]>(
			(code) =>
				code === "unknown_excerpt" ||
				code === "quote_not_found" ||
				code === "empty_quote" ||
				code === "version_mismatch" ||
				code === "resource_mismatch",
			"Unsupported invalid evidence code",
		),
		message: identifier,
	}),
]);

export const decisionSchema = z.strictObject({
	projectId: identifier,
	resourceId: identifier,
	relation: z.enum(RELATION_TYPES),
	modelConfidence: z.number().min(0).max(1),
	evidence: z.array(evidenceSchema),
	validationStatus: z.enum(["valid", "invalid", "not_applicable"]),
	contentVersion: versionSchema,
	contextVersion: versionSchema,
	judgedAt: identifier,
	model: z.strictObject({ provider: identifier, modelId: identifier }),
	diagnostics: z
		.array(
			z.strictObject({
				severity: z.enum(["info", "warning", "error"]),
				code: identifier,
				message: z.string(),
				resourceId: identifier.optional(),
			}),
		)
		.optional(),
});

const stateSchema = z.strictObject({
	schemaVersion: z.literal(SCHEMA_VERSION),
	revision: z.int().nonnegative(),
	projects: z.array(projectSchema),
	resources: z.array(resourceSchema),
	autoDecisions: z.array(decisionSchema),
	overrides: z.array(
		z.strictObject({
			projectId: identifier,
			resourceId: identifier,
			state: z.enum(["include", "exclude"]),
			updatedAt: identifier.optional(),
		}),
	),
});

export type RelationState = z.infer<typeof stateSchema>;

function isMissing(error: unknown): boolean {
	return error instanceof Error && "code" in error && error.code === "ENOENT";
}

export function relationKey(projectId: string, resourceId: string): string {
	return JSON.stringify([projectId, resourceId]);
}

export function requireRecord<T>(records: ReadonlyMap<string, T>, key: string, kind: string): T {
	const record = records.get(key);
	if (record === undefined) throw new Error(`Unknown ${kind}: ${key}`);
	return record;
}

function uniqueIndex<T>(records: readonly T[], key: (record: T) => string, kind: string): Map<string, T> {
	const index = new Map<string, T>();
	for (const record of records) {
		const id = key(record);
		if (index.has(id)) throw new Error(`Duplicate ${kind}: ${id}`);
		index.set(id, record);
	}
	return index;
}

export function validateProject(project: Project, resources: ReadonlyMap<string, Resource>, writing: boolean): void {
	for (const anchor of project.anchors) {
		const resource = requireRecord(resources, anchor.resourceId, "anchor resource");
		if (anchor.selection !== undefined && anchor.selection.viewId !== anchor.viewId) {
			throw new Error(`Anchor selection view mismatch for ${anchor.resourceId}`);
		}
		if (writing && resource.contentVersion !== anchor.contentVersion) {
			throw new Error(`Anchor content version mismatch for ${anchor.resourceId}`);
		}
	}
	if (createContextVersion(project) !== project.contextVersion) {
		throw new Error(`Project context version mismatch for ${project.projectId}`);
	}
}

export function validateDecision(
	decision: AutoDecision,
	resources: ReadonlyMap<string, Resource>,
	writing: boolean,
): void {
	const resource = requireRecord(resources, decision.resourceId, "decision resource");
	if (writing && resource.contentVersion !== decision.contentVersion) {
		throw new Error(`Decision content version mismatch for ${decision.resourceId}`);
	}
	let hasCandidateEvidence = false;
	let hasInvalidEvidence = false;
	for (const evidence of decision.evidence) {
		if (evidence.status === "invalid") {
			hasInvalidEvidence = true;
			continue;
		}
		const source = requireRecord(resources, evidence.resourceId, "evidence resource");
		if (evidence.resourceId === decision.resourceId) {
			if (evidence.contentVersion !== decision.contentVersion) {
				throw new Error(`Candidate evidence content version mismatch for ${evidence.resourceId}`);
			}
			hasCandidateEvidence = true;
		}
		if (writing && evidence.contentVersion !== source.contentVersion) {
			throw new Error(`Evidence content version mismatch for ${evidence.resourceId}`);
		}
	}
	const insufficient = decision.relation === "insufficient_evidence";
	if (
		(decision.validationStatus === "valid" &&
			(hasInvalidEvidence || decision.evidence.length === 0 || (!insufficient && !hasCandidateEvidence))) ||
		(decision.validationStatus === "not_applicable" && (!insufficient || decision.evidence.length !== 0))
	) {
		throw new Error(`Inconsistent validation status for ${decision.resourceId}`);
	}
}

function parseState(raw: string): RelationState {
	const decoded: unknown = JSON.parse(raw);
	const state = stateSchema.parse(decoded);
	const projects = uniqueIndex(state.projects, (item) => item.projectId, "project ID");
	const resources = uniqueIndex(state.resources, (item) => item.resourceId, "resource ID");
	uniqueIndex(state.resources, (item) => item.locator, "locator");
	uniqueIndex(state.autoDecisions, (item) => relationKey(item.projectId, item.resourceId), "decision");
	uniqueIndex(state.overrides, (item) => relationKey(item.projectId, item.resourceId), "override");

	for (const project of projects.values()) validateProject(project, resources, false);
	for (const decision of state.autoDecisions) {
		requireRecord(projects, decision.projectId, "decision project");
		validateDecision(decision, resources, false);
	}
	for (const override of state.overrides) {
		requireRecord(projects, override.projectId, "override project");
		requireRecord(resources, override.resourceId, "override resource");
	}
	return state;
}

function readState(path: string): RelationState {
	let raw: string;
	try {
		raw = readFileSync(path, "utf8");
	} catch (error) {
		if (!isMissing(error) || lstatSync(path, { throwIfNoEntry: false }) !== undefined) throw error;
		return {
			schemaVersion: SCHEMA_VERSION,
			revision: 0,
			projects: [],
			resources: [],
			autoDecisions: [],
			overrides: [],
		};
	}
	return parseState(raw);
}

function replaceState(path: string, state: RelationState, lock: FileLockHandle): void {
	const tmp = `${path}.${randomUUID()}.tmp`;
	const descriptor = openSync(tmp, "wx", 0o600);
	try {
		try {
			writeFileSync(descriptor, `${JSON.stringify(state)}\n`, "utf8");
			fsyncSync(descriptor);
		} finally {
			closeSync(descriptor);
		}
		lock.assertOwned();
		renameWithRetry(tmp, path);
	} catch (error) {
		try {
			unlinkSync(tmp);
		} catch (cleanupError) {
			if (!isMissing(cleanupError)) {
				throw new AggregateError(
					[error, cleanupError],
					`${String(error)}; temporary file cleanup: ${String(cleanupError)}`,
				);
			}
		}
		throw error;
	}
}

function lockState(lockPath: string): FileLockHandle {
	const deadline = Date.now() + 5_000;
	for (;;) {
		try {
			return acquireFileLock(lockPath, {
				timeoutMs: Math.max(0, deadline - Date.now()),
				staleMs: 30_000,
				timeoutError: () => new Error(`Timed out acquiring relation state lock: ${lockPath}`),
			});
		} catch (error) {
			if (
				process.platform !== "win32" ||
				Date.now() >= deadline ||
				!isRetryableRenameError(error) ||
				!(error instanceof Error) ||
				!("path" in error) ||
				typeof error.path !== "string" ||
				(error.path !== lockPath && !error.path.startsWith(lockPath + sep))
			) {
				throw error;
			}
			Atomics.wait(LOCK_WAIT_BUFFER, 0, 0, 10);
		}
	}
}

export class RelationStore {
	private readonly path: string;

	constructor(path: string) {
		this.path = path;
	}

	read(): RelationState {
		try {
			return readState(this.path);
		} catch (error) {
			throw this.stateError(error);
		}
	}

	update<T>(change: (state: RelationState) => T): T {
		try {
			mkdirSync(dirname(this.path), { recursive: true });
			const lock = lockState(`${this.path}.lock`);
			try {
				const state = readState(this.path);
				const result = change(state);
				state.revision = z
					.int()
					.nonnegative()
					.parse(state.revision + 1);
				replaceState(this.path, state, lock);
				return result;
			} finally {
				lock.release();
			}
		} catch (error) {
			throw this.stateError(error);
		}
	}

	private stateError(error: unknown): Error {
		return new Error(`Relation state at ${this.path}: ${String(error)}`, { cause: error });
	}
}
