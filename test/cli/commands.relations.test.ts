import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { type RelationsCliDependencies, runRelations } from "../../src/cli/commands/relations.ts";
import type { CommandContext } from "../../src/cli/commands/types.ts";
import type { RelationsServices } from "../../src/project-relations/ports.ts";
import type { OperationResult, ProjectSearchData } from "../../src/project-relations/types.ts";
import {
	addProjectInput,
	buildSuccess,
	excludedOverride,
	modelFailure,
	project,
} from "../project-relations/contract-examples.ts";

const stats = { durationMs: 1, retrievalCalls: 0, modelCalls: 0 };
const workspacePath = "/synthetic/project-relations";

let root: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-relations-cli-"));
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

function ok<T>(data: T): OperationResult<T> {
	return { data, diagnostics: [], stats };
}

interface Harness {
	readonly calls: { method: string; input: unknown }[];
	readonly stdout: string[];
	readonly stderr: string[];
	run(positionals: string[], flags?: CommandContext["flags"], json?: boolean): Promise<number>;
}

function harness(overrides: Partial<RelationsServices> = {}): Harness {
	const calls: { method: string; input: unknown }[] = [];
	const stdout: string[] = [];
	const stderr: string[] = [];
	const searchData: ProjectSearchData = {
		projectId: project.projectId,
		items: [],
		staleResourceIds: [],
		excludedResourceIds: [excludedOverride.resourceId],
		scopeComplete: true,
	};
	const services: RelationsServices = {
		async addProject(input) {
			calls.push({ method: "addProject", input });
			return ok(project);
		},
		async listProjects(input) {
			calls.push({ method: "listProjects", input });
			return ok([project]);
		},
		async buildRelations(input) {
			calls.push({ method: "buildRelations", input });
			return { data: buildSuccess.data, diagnostics: [], stats: buildSuccess.stats };
		},
		async searchProject(input) {
			calls.push({ method: "searchProject", input });
			return ok(searchData);
		},
		async setOverride(input) {
			calls.push({ method: "setOverride", input });
			return ok(excludedOverride);
		},
		...overrides,
	};
	const dependencies: RelationsCliDependencies = { services, resolveWorkspace: () => workspacePath };
	return {
		calls,
		stdout,
		stderr,
		run(positionals, flags = {}, json = true) {
			return runRelations(
				{
					positionals,
					flags,
					json,
					debug: false,
					cwd: root,
					stdout: (line) => stdout.push(line),
					stderr: (line) => stderr.push(line),
				},
				async () => dependencies,
			);
		},
	};
}

describe("runRelations service calls", () => {
	it("passes a parsed project draft to addProject", async () => {
		const draftPath = join(root, "draft.json");
		writeFileSync(draftPath, JSON.stringify(addProjectInput.draft));
		const h = harness();
		const code = await h.run(["project", "add"], { input: "draft.json" });
		expect(code).toBe(0);
		expect(h.calls).toEqual([{ method: "addProject", input: { workspacePath, draft: addProjectInput.draft } }]);
		const envelope = JSON.parse(h.stdout.join("\n"));
		expect(envelope).toMatchObject({ ok: true, schemaVersion: 1, command: "relations.project.add" });
		expect(envelope.data.projectId).toBe(project.projectId);
	});

	it("lists projects with the relations.project.list command id", async () => {
		const h = harness();
		expect(await h.run(["project", "list"])).toBe(0);
		expect(h.calls).toEqual([{ method: "listProjects", input: { workspacePath } }]);
		expect(JSON.parse(h.stdout.join("\n")).command).toBe("relations.project.list");
	});

	it("forwards build limits, query, and rejudge", async () => {
		const h = harness();
		const code = await h.run(["build"], {
			project: project.projectId,
			query: "booth estimate",
			"max-candidates": "5",
			"max-additional-searches": "0",
			rejudge: true,
		});
		expect(code).toBe(0);
		expect(h.calls[0]).toEqual({
			method: "buildRelations",
			input: {
				workspacePath,
				projectId: project.projectId,
				query: "booth estimate",
				limits: { maxCandidates: 5, maxAdditionalSearches: 0 },
				rejudge: true,
			},
		});
		expect(JSON.parse(h.stdout.join("\n"))).toEqual(buildSuccess);
	});

	it("omits query from show when none is given", async () => {
		const h = harness();
		expect(await h.run(["show"], { project: project.projectId })).toBe(0);
		expect(h.calls[0]).toEqual({ method: "searchProject", input: { workspacePath, projectId: project.projectId } });
		const envelope = JSON.parse(h.stdout.join("\n"));
		expect(envelope.command).toBe("relations.show");
		expect(envelope.data.excludedResourceIds).toEqual([excludedOverride.resourceId]);
	});

	it("stores a correction through setOverride", async () => {
		const h = harness();
		const code = await h.run(["correct"], {
			project: project.projectId,
			resource: excludedOverride.resourceId,
			state: "exclude",
		});
		expect(code).toBe(0);
		expect(h.calls[0]).toEqual({
			method: "setOverride",
			input: {
				workspacePath,
				projectId: project.projectId,
				resourceId: excludedOverride.resourceId,
				state: "exclude",
			},
		});
		expect(JSON.parse(h.stdout.join("\n")).data).toEqual(excludedOverride);
	});

	it("prints human output without JSON when --json is off", async () => {
		const h = harness();
		expect(await h.run(["project", "list"], {}, false)).toBe(0);
		expect(() => JSON.parse(h.stdout.join("\n"))).toThrow();
		expect(h.stdout.join("\n")).toContain(project.projectId);
	});
});

describe("runRelations errors", () => {
	it.each([
		[[], {}],
		[["bogus"], {}],
		[["project"], {}],
		[["build"], {}],
		[["build", "extra"], { project: "p" }],
		[["build"], { project: "p", "max-candidates": "0" }],
		[["build"], { project: "p", "max-candidates": "101" }],
		[["build"], { project: "p", "max-additional-searches": "2" }],
		[["show"], { project: "p", "top-k": "x" }],
		[["correct"], { project: "p", resource: "r", state: "maybe" }],
		[["correct"], { project: "p", resource: "r", state: "include", rejudge: true }],
		[["project", "add"], { input: "missing.json" }],
	] as const)("exits 2 without calling services for %j %j", async (positionals, flags) => {
		const h = harness();
		expect(await h.run([...positionals], { ...flags })).toBe(2);
		expect(h.calls).toEqual([]);
		expect(JSON.parse(h.stderr.join("\n")).ok).toBe(false);
	});

	it("exits 2 for an invalid project draft", async () => {
		writeFileSync(
			join(root, "draft.json"),
			JSON.stringify({ label: "x", anchors: [{ sourceKind: "pdf", locator: "a" }] }),
		);
		const h = harness();
		expect(await h.run(["project", "add"], { input: "draft.json" })).toBe(2);
		expect(h.calls).toEqual([]);
	});

	it("propagates a service error verbatim with exit 1", async () => {
		const h = harness({
			async buildRelations() {
				throw new Error(modelFailure.error);
			},
		});
		expect(await h.run(["build"], { project: project.projectId })).toBe(1);
		expect(JSON.parse(h.stderr.join("\n"))).toEqual(modelFailure);
		expect(h.stdout).toEqual([]);
	});
});
