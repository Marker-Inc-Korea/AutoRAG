import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { createRelationsRepository } from "../../src/project-relations/repository.ts";
import type { AutoDecision, InvalidEvidence } from "../../src/project-relations/types.ts";
import { createContextVersion } from "../../src/project-relations/versions.ts";
import { seedProject, useWorkspace, version } from "./repository-fixtures.ts";

describe("project relations repository", () => {
	const workspace = useWorkspace();

	it("upserts decisions by project and resource, preserving earlier decisions and overrides", async () => {
		const { workspacePath } = workspace();
		const { repository, project, anchor, member, shared, copy, decisions, decision, save } =
			await seedProject(workspacePath);
		expect(await save()).toEqual({ savedCount: 5 });
		const choice = await repository.setOverride({
			projectId: project.projectId,
			resourceId: member.resourceId,
			state: "exclude",
		});
		const revised = decision(member, "shared_reference");
		expect(await save([revised])).toEqual({ savedCount: 1 });
		const restarted = createRelationsRepository({ workspacePath });
		expect(await restarted.listProjects()).toEqual([project]);
		const snapshot = await restarted.readProjectSnapshot(project.projectId);
		expect(snapshot.autoDecisions).toEqual([revised, ...decisions.slice(1)]);
		expect(snapshot.overrides).toEqual([choice]);
		expect(snapshot.resources).toContainEqual(anchor);
		expect(snapshot.resources).toContainEqual(shared);
		expect(snapshot.resources).not.toContainEqual(copy);
	});

	it("rejects the entire batch on stale, duplicate, unknown, or inconsistent input", async () => {
		const { workspacePath, statePath } = workspace();
		const { repository, project, member, shared, anchor, decision, save } = await seedProject(workspacePath);
		const good = decision(member, "member");
		const baseline = readFileSync(statePath);
		const invalidDecisions: AutoDecision[] = [
			{ ...good, projectId: "other-project" },
			{ ...good, resourceId: "unknown" },
			{ ...good, contextVersion: version("old") },
			{ ...good, contentVersion: version("old") },
			{ ...good, modelConfidence: Number.POSITIVE_INFINITY },
			{ ...good, modelConfidence: Number.NaN },
			{ ...good, modelConfidence: 1.01 },
			{ ...good, modelConfidence: -0.01 },
			{ ...good, relation: "unknown" as AutoDecision["relation"] },
			{ ...good, validationStatus: "unknown" as AutoDecision["validationStatus"] },
			{ ...good, validationStatus: "not_applicable" },
			{ ...good, evidence: [] },
			{ ...good, evidence: [good.evidence[1]!] },
			{
				...good,
				evidence: [{ status: "invalid", code: "empty_quote", excerptId: "", quote: "", message: "fixture" }],
			},
		];
		for (const invalid of invalidDecisions) {
			await expect(save([decision(shared, "shared_reference"), invalid])).rejects.toThrow();
			expect(readFileSync(statePath)).toEqual(baseline);
		}
		await expect(save([good, good])).rejects.toThrow();
		await expect(save([good], version("different context"))).rejects.toThrow();
		await expect(
			repository.saveAutoDecisions({ ...project, projectId: "unknown", decisions: [good] }),
		).rejects.toThrow();
		expect(readFileSync(statePath)).toEqual(baseline);
		await repository.registerResource({
			locator: anchor.locator,
			sourceKind: anchor.sourceKind,
			contentVersion: version("changed anchor"),
		});
		await expect(save([good])).rejects.toThrow();
	});

	it("keeps manual corrections through new decisions and context or content changes", async () => {
		const { workspacePath } = workspace();
		const { repository, project, member, shared, copy, register, save, scope, decision } =
			await seedProject(workspacePath);
		const set = (resourceId: string, state: "include" | "exclude" | "auto") =>
			repository.setOverride({ projectId: project.projectId, resourceId, state });
		await save();
		await set(shared.resourceId, "include");
		await set(member.resourceId, "exclude");
		await save([decision(shared, "shared_reference"), decision(member, "member")]);
		const manualOnly = await register("manual.txt");
		await set(manualOnly.resourceId, "include");
		const revised = await register("guide.txt", "document", version("updated guide"));
		expect(revised.resourceId).toBe(shared.resourceId);
		const updated = { ...project, label: "Updated scope" };
		await repository.saveProject({ ...updated, contextVersion: createContextVersion(updated) });
		const snapshot = await repository.readProjectSnapshot(project.projectId);
		expect(snapshot.resources).toContainEqual(manualOnly);
		expect(snapshot.resources).not.toContainEqual(copy);
		expect(snapshot.autoDecisions.find((record) => record.resourceId === shared.resourceId)?.relation).toBe(
			"shared_reference",
		);
		expect(snapshot.overrides.map(({ resourceId, state }) => [resourceId, state])).toEqual([
			[shared.resourceId, "include"],
			[member.resourceId, "exclude"],
			[manualOnly.resourceId, "include"],
		]);
		const entries = (await scope()).entries;
		expect(entries.find((entry) => entry.resource.resourceId === shared.resourceId)).toMatchObject({
			included: true,
			override: "include",
			freshness: "stale",
			permittedEvidence: [],
		});
		expect(entries.find((entry) => entry.resource.resourceId === manualOnly.resourceId)).toMatchObject({
			included: true,
			override: "include",
			freshness: "unverified",
		});
		expect(await set(shared.resourceId, "auto")).toEqual({
			projectId: project.projectId,
			resourceId: shared.resourceId,
			state: "auto",
		});
		expect((await repository.readProjectSnapshot(project.projectId)).overrides).toHaveLength(2);
		expect((await scope()).entries.find((entry) => entry.resource.resourceId === shared.resourceId)?.included).toBe(
			false,
		);
		await expect(set("unknown", "include")).rejects.toThrow();
		await expect(
			repository.setOverride({ projectId: "unknown", resourceId: member.resourceId, state: "include" }),
		).rejects.toThrow();
	});

	it("supports workspace resource lookup and the revised decision diagnostics", async () => {
		const { workspacePath, repository } = workspace();
		const { project, member, copy, decision, save } = await seedProject(workspacePath);
		const diagnostic = {
			code: "relations-evidence-resource-mismatch",
			severity: "warning",
			message: "Fixture provenance inconsistency",
		} as const;
		const checked = {
			...decision(
				member,
				"member",
				[
					{
						status: "invalid",
						code: "resource_mismatch" as InvalidEvidence["code"],
						excerptId: "reference",
						quote: "quote",
						message: diagnostic.message,
					},
				],
				"invalid",
			),
			diagnostics: [diagnostic],
		};
		await save([checked]);
		expect(await repository.listResources()).toContainEqual(copy);
		const snapshot = await repository.readProjectSnapshot(project.projectId);
		expect(snapshot.resources).not.toContainEqual(copy);
		expect(snapshot.autoDecisions).toEqual([checked]);
	});

	it.each(["new-project", "existing-project"] as const)(
		"rejects a %s save without anchors and preserves state",
		async (mode) => {
			const { workspacePath, statePath, repository } = workspace();
			const { project, save } = await seedProject(workspacePath);
			await save();
			const before = readFileSync(statePath);
			const anchorless = {
				...project,
				projectId: mode === "new-project" ? "new-project" : project.projectId,
				anchors: [],
			};
			await expect(
				repository.saveProject({ ...anchorless, contextVersion: createContextVersion(anchorless) }),
			).rejects.toMatchObject({
				message: expect.stringContaining(statePath),
				cause: { issues: [expect.objectContaining({ code: "too_small", minimum: 1, path: ["anchors"] })] },
			});
			expect(readFileSync(statePath)).toEqual(before);
			expect(await repository.listProjects()).toEqual([project]);
		},
	);
	it("validates the lead's project identity and anchor references", async () => {
		const { workspacePath } = workspace();
		const { repository, project } = await seedProject(workspacePath);
		await expect(repository.readProjectSnapshot("unknown")).rejects.toThrow();
		await expect(repository.saveProject({ ...project, contextVersion: version("unrelated") })).rejects.toThrow();
		const dangling = { ...project, anchors: [{ ...project.anchors[0]!, resourceId: "unknown" }] };
		await expect(
			repository.saveProject({ ...dangling, contextVersion: createContextVersion(dangling) }),
		).rejects.toThrow();
		expect(await repository.listProjects()).toEqual([project]);
	});
});
