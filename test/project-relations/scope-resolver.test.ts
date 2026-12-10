import { describe, expect, it } from "vitest";
import type { ResourceObservation } from "../../src/project-relations/types.ts";
import { evidence, present, seedProject, useWorkspace, version } from "./repository-fixtures.ts";

describe("project scope", () => {
	const workspace = useWorkspace();

	it("automatically includes only validated member and shared resources and limits their evidence", async () => {
		const { workspacePath } = workspace();
		const { member, shared, other, insufficient, invalid, anchor, save, scope } = await seedProject(workspacePath);
		await save();
		const { entries } = await scope();
		expect(entries.filter((item) => item.included).map((item) => item.resource)).toEqual([member, shared]);
		for (const resource of [member, shared]) {
			expect(entries.find((item) => item.resource.resourceId === resource.resourceId)).toMatchObject({
				included: true,
				inclusionSource: "automatic",
				freshness: "current",
				permittedEvidence: [evidence(resource)],
			});
		}
		for (const resource of [other, insufficient, invalid, anchor]) {
			expect(entries.find((item) => item.resource.resourceId === resource.resourceId)).toMatchObject({
				included: false,
				permittedEvidence: [],
			});
		}
	});

	it("distinguishes changed, missing, unreadable, absent and unavailable views", async () => {
		const { workspacePath } = workspace();
		const { member, observations, save, scope } = await seedProject(workspacePath);
		await save();
		const resourceId = member.resourceId;
		const remaining = observations.filter((item) => item.resourceId !== resourceId);
		const cases: Array<[ResourceObservation | undefined, string, string?]> = [
			[undefined, "unverified", "resource_unobserved"],
			[present(member, []), "unverified", "resource_views_unverified"],
			[present(member, ["document:v2"]), "stale"],
			[{ ...present(member), contentVersion: version("edited") }, "stale"],
			[{ resourceId, status: "missing", message: "ENOENT fixture" }, "missing", "resource_missing"],
			[{ resourceId, status: "unreadable", message: "EACCES fixture" }, "unverified", "resource_unreadable"],
		];
		for (const [observation, freshness, code] of cases) {
			const { entries, diagnostics } = await scope(
				observation === undefined ? remaining : [...remaining, observation],
			);
			expect(entries.find((entry) => entry.resource.resourceId === resourceId)).toMatchObject({
				freshness,
				included: false,
				permittedEvidence: [],
			});
			if (code !== undefined) expect(diagnostics).toContainEqual(expect.objectContaining({ code, resourceId }));
		}
	});

	it("invalidates automatic scope on anchor and context changes and preserves explicit choices", async () => {
		const { workspacePath } = workspace();
		const { repository, project, member, shared, anchor, observations, save, scope } =
			await seedProject(workspacePath);
		await save();
		await repository.setOverride({ projectId: project.projectId, resourceId: member.resourceId, state: "include" });
		await repository.setOverride({ projectId: project.projectId, resourceId: shared.resourceId, state: "exclude" });
		const noAnchor = observations.filter((item) => item.resourceId !== anchor.resourceId);
		const cases = [
			{ inputs: noAnchor, freshness: "unverified", code: "anchor_unverified" },
			{ inputs: [...noAnchor, present(anchor, ["eml:v2"])], freshness: "stale", code: "anchor_stale" },
			{
				inputs: [...noAnchor, { ...present(anchor, ["eml:v1"]), contentVersion: version("updated anchor") }],
				freshness: "stale",
				code: "anchor_stale",
			},
			{ inputs: observations, context: version("different context"), freshness: "stale", code: "context_stale" },
		];
		for (const { inputs, context, freshness, code } of cases) {
			const { entries, diagnostics } = await scope(inputs, context);
			expect(entries.find((entry) => entry.resource.resourceId === member.resourceId)).toMatchObject({
				freshness,
				included: true,
				inclusionSource: "manual",
				permittedEvidence: [],
			});
			expect(entries.find((entry) => entry.resource.resourceId === shared.resourceId)).toMatchObject({
				freshness,
				included: false,
				inclusionSource: "manual",
				permittedEvidence: [],
			});
			expect(diagnostics).toContainEqual(expect.objectContaining({ code }));
		}
		const changed = observations.map((record) =>
			record.resourceId === member.resourceId
				? { ...present(member), contentVersion: version("edited member") }
				: record,
		);
		expect(
			(await scope(changed)).entries.find((entry) => entry.resource.resourceId === member.resourceId),
		).toMatchObject({
			freshness: "stale",
			included: true,
			permittedEvidence: [],
		});
		const current = (await scope()).entries;
		expect(current.find((entry) => entry.resource.resourceId === member.resourceId)?.permittedEvidence).toEqual([
			evidence(member),
		]);
		expect(current.find((entry) => entry.resource.resourceId === shared.resourceId)?.permittedEvidence).toEqual([]);
	});

	it("does not treat an unverified fallback context hash as current", async () => {
		const { workspacePath, repository } = workspace();
		const { project, observations, member, shared, save } = await seedProject(workspacePath);
		await save();
		await repository.setOverride({ projectId: project.projectId, resourceId: shared.resourceId, state: "include" });
		const result = await repository.resolveProjectScope({
			projectId: project.projectId,
			contextVersion: project.contextVersion,
			contextVerified: false,
			observations,
		});
		expect(result.diagnostics).toContainEqual(expect.objectContaining({ code: "context_unverified" }));
		expect(result.entries.find((item) => item.resource.resourceId === member.resourceId)).toMatchObject({
			included: false,
			freshness: "unverified",
			permittedEvidence: [],
		});
		expect(result.entries.find((item) => item.resource.resourceId === shared.resourceId)).toMatchObject({
			included: true,
			freshness: "unverified",
			permittedEvidence: [],
		});
	});

	it("requires current observations of every resource backing a valid verdict", async () => {
		const { workspacePath } = workspace();
		const { member, copy, observations, decision, save, scope } = await seedProject(workspacePath);
		await save([decision(member, "member", [evidence(member), evidence(copy)])]);
		const unseen = observations.filter((item) => item.resourceId !== copy.resourceId);
		expect(
			(await scope(unseen)).entries.find((entry) => entry.resource.resourceId === member.resourceId),
		).toMatchObject({
			freshness: "unverified",
			included: false,
			permittedEvidence: [],
		});
		expect((await scope()).entries.find((entry) => entry.resource.resourceId === member.resourceId)).toMatchObject({
			freshness: "current",
			included: true,
			permittedEvidence: [evidence(member)],
		});
	});
});
