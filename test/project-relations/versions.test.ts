import { describe, expect, it } from "vitest";
import type { Project } from "../../src/project-relations/types.ts";
import {
	createContentVersion,
	createContextVersion,
	createExcerptId,
	observeProjectContext,
} from "../../src/project-relations/versions.ts";
import {
	anchorExcerpt,
	anchorResource,
	autoDecisions,
	buildSuccess,
	judgeInput,
	project,
} from "./contract-examples.ts";

describe("project relation versions", () => {
	it("observes changed anchor bytes without losing project identity", () => {
		const current = createContentVersion(Buffer.from("new anchor"));
		const context = observeProjectContext(project, [
			{ resourceId: anchorResource.resourceId, status: "present", contentVersion: current, viewIds: ["eml:v1"] },
		]);
		expect(context.contextVerified).toBe(true);
		expect(context.contextVersion).not.toBe(project.contextVersion);
		expect(context.anchors[0]?.contentVersion).toBe(current);
	});

	it("does not claim current context when anchor observation or readable view is unavailable", () => {
		for (const observations of [
			[],
			[
				{
					resourceId: anchorResource.resourceId,
					status: "present" as const,
					contentVersion: anchorResource.contentVersion,
					viewIds: ["eml:v2"],
				},
			],
		]) {
			const context = observeProjectContext(project, observations);
			expect(context.contextVerified).toBe(false);
			expect(context.diagnostics[0]?.code).toBe("relations-context-unverified");
		}
	});
	it("hashes raw bytes without text or line ending normalization", () => {
		expect(createContentVersion(Buffer.from("abc"))).toBe(
			"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
		);
		expect(createContentVersion(Buffer.from("a\r\nb"))).not.toBe(createContentVersion(Buffer.from("a\nb")));
	});

	it("keeps context stable across anchor and identifier order", () => {
		const basis: Pick<Project, "label" | "profile" | "anchors"> = {
			...project,
			profile: { ...project.profile, identifiers: ["B", "A"] },
			anchors: [...project.anchors, { ...project.anchors[0]!, resourceId: "another-anchor" }],
		};
		expect(createContextVersion(basis)).toBe(
			createContextVersion({
				...basis,
				profile: { ...basis.profile, identifiers: ["A", "B"] },
				anchors: [...basis.anchors].reverse(),
			}),
		);
	});

	it("invalidates context on profile, anchor version, view, and selection changes", () => {
		const anchor = project.anchors[0]!;
		const variants: Pick<Project, "label" | "profile" | "anchors">[] = [
			{ ...project, profile: { ...project.profile, task: "Promotional video" } },
			{ ...project, anchors: [{ ...anchor, contentVersion: createContentVersion(Buffer.from("changed")) }] },
			{ ...project, anchors: [{ ...anchor, viewId: "eml:v2" }] },
			{ ...project, anchors: [{ ...anchor, selection: { viewId: anchor.viewId, startLine: 1, endLine: 2 } }] },
		];
		for (const value of variants) expect(createContextVersion(value)).not.toBe(project.contextVersion);
	});

	it("binds an excerpt identity to resource, bytes, view, range, and text", () => {
		expect(createExcerptId(anchorExcerpt)).toBe(anchorExcerpt.excerptId);
		const variants = [
			{ ...anchorExcerpt, resourceId: "different-resource" },
			{ ...anchorExcerpt, contentVersion: createContentVersion(Buffer.from("changed")) },
			{ ...anchorExcerpt, location: { ...anchorExcerpt.location, viewId: "eml:v2" } },
			{ ...anchorExcerpt, location: { ...anchorExcerpt.location, endLine: 2 } },
			{ ...anchorExcerpt, text: `${anchorExcerpt.text} ` },
		];
		for (const value of variants) expect(createExcerptId(value)).not.toBe(anchorExcerpt.excerptId);
	});

	it("keeps example evidence resolvable after JSON serialization", () => {
		const encoded = JSON.parse(JSON.stringify(buildSuccess)) as typeof buildSuccess;
		const excerpts = new Map(
			[anchorExcerpt, ...judgeInput.candidates.flatMap((item) => item.excerpts)].map((entry) => [
				entry.excerptId,
				entry,
			]),
		);
		for (const decision of encoded.data.decisions) {
			expect(decision.contextVersion).toBe(project.contextVersion);
			for (const evidence of decision.evidence) {
				expect(evidence.status).toBe("valid");
				const excerpt = excerpts.get(evidence.excerptId);
				expect(excerpt).toBeDefined();
				expect(excerpt?.text.includes(evidence.quote)).toBe(true);
			}
		}
		expect(encoded.data.decisions).toHaveLength(autoDecisions.length);
		expect(judgeInput.anchorExcerpts[0]?.resourceId).toBe(anchorResource.resourceId);
	});
});
