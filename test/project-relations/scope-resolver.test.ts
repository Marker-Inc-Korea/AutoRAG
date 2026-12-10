import { describe, expect, it } from "vitest";
import { resolveScope } from "../../src/project-relations/scope-resolver.ts";
import type { ResourceObservation } from "../../src/project-relations/types.ts";
import { createContextVersion } from "../../src/project-relations/versions.ts";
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

	it.each([
		{ label: "false", flag: { contextVerified: false } },
		{ label: "omitted", flag: {} },
		{ label: "undefined", flag: { contextVerified: undefined } },
		{ label: "truthy non-boolean", flag: { contextVerified: 1 as unknown as boolean } },
	])("fails closed when context verification is $label", async ({ flag }) => {
		const { workspacePath, repository } = workspace();
		const { project, observations, member, shared, other, decision, save } = await seedProject(workspacePath);
		await save([decision(member, "member"), decision(shared, "shared_reference"), decision(other, "member")]);
		const input = { projectId: project.projectId, contextVersion: project.contextVersion, observations };
		const verified = await repository.resolveProjectScope({ ...input, contextVerified: true });
		for (const resource of [member, shared, other]) {
			expect(verified.entries.find((item) => item.resource.resourceId === resource.resourceId)).toMatchObject({
				included: true,
				inclusionSource: "automatic",
				freshness: "current",
				permittedEvidence: [evidence(resource)],
			});
		}

		await repository.setOverride({ projectId: project.projectId, resourceId: shared.resourceId, state: "include" });
		await repository.setOverride({ projectId: project.projectId, resourceId: other.resourceId, state: "exclude" });
		const result = await repository.resolveProjectScope({ ...input, ...flag });
		expect(result.diagnostics).toContainEqual(expect.objectContaining({ code: "context_unverified" }));
		expect(result.entries.find((item) => item.resource.resourceId === member.resourceId)).toMatchObject({
			included: false,
			inclusionSource: "none",
			freshness: "unverified",
			permittedEvidence: [],
		});
		expect(result.entries.find((item) => item.resource.resourceId === shared.resourceId)).toMatchObject({
			included: true,
			inclusionSource: "manual",
			freshness: "unverified",
			permittedEvidence: [],
		});
		expect(result.entries.find((item) => item.resource.resourceId === other.resourceId)).toMatchObject({
			included: false,
			inclusionSource: "manual",
			freshness: "unverified",
			permittedEvidence: [],
		});
	});

	it("keeps an anchorless snapshot unverified even with matching observations and explicit verification", async () => {
		const { workspacePath, repository } = workspace();
		const { project, member, shared, observations, decision, save } = await seedProject(workspacePath);
		await save([
			decision(member, "member", [evidence(member)]),
			decision(shared, "shared_reference", [evidence(shared)]),
		]);
		await repository.setOverride({ projectId: project.projectId, resourceId: shared.resourceId, state: "include" });
		const snapshot = await repository.readProjectSnapshot(project.projectId);
		const anchorless = { ...snapshot.project, anchors: [] };
		const contextVersion = createContextVersion(anchorless);
		const result = resolveScope(
			{
				...snapshot,
				project: { ...anchorless, contextVersion },
				resources: [member, shared],
				autoDecisions: snapshot.autoDecisions.map((item) => ({ ...item, contextVersion })),
			},
			contextVersion,
			observations,
			true,
		);
		expect(result.diagnostics).toContainEqual(expect.objectContaining({ code: "context_unverified" }));
		expect(result.entries).toEqual([
			expect.objectContaining({
				resource: member,
				included: false,
				inclusionSource: "none",
				freshness: "unverified",
				permittedEvidence: [],
			}),
			expect.objectContaining({
				resource: shared,
				included: true,
				inclusionSource: "manual",
				freshness: "unverified",
				permittedEvidence: [],
			}),
		]);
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
