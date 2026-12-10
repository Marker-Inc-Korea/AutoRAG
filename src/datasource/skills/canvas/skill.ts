import { createHash } from "node:crypto";
import { statSync } from "node:fs";
import type { RetrievalMethod, RetrievalOptions, RetrievalResult } from "../../../retrieval/types.ts";
import { datasourceChunkStorePath } from "../../chunk-store.ts";
import type { ConnectorSkillOptions } from "../../connector-skill.ts";
import { ConnectorDatasourceSkill } from "../../connector-skill.ts";
import { matchesDatasourceScope } from "../../scope.ts";
import { assignmentRange, remaining } from "./assignments.ts";
import { CanvasClient, type CanvasConfig } from "./client.ts";
import { CanvasConnector, type Evidence } from "./connector.ts";
import { grading } from "./policy.ts";

function symbolicTerms(text: string): string[] {
	return (
		text
			.normalize("NFKC")
			.toLowerCase()
			.replace(/\b([a-z])[-\s]+(?:plus\b|플러스)/g, "$1+")
			.replace(/\b([a-z])\s+([+#])/g, "$1$2")
			.replace(/([+#])[\s‐‑–-]*(?:트리|trees?\b)/gi, "$1tree")
			.match(/\b[a-z][a-z0-9]*(?:\++|#)(?:tree)?/g) ?? []
	);
}

export class CanvasSkill extends ConnectorDatasourceSkill {
	private readonly config: CanvasConfig;
	private readonly cachePath?: string;
	private cacheModified?: number;
	constructor(config: CanvasConfig, options: Omit<ConnectorSkillOptions, "connector"> = {}) {
		const cacheContext = [
			options.skillName ?? "canvas",
			options.instanceId ?? "default",
			config.baseUrl,
			config.courseIds,
			process.env[config.tokenEnv ?? "CANVAS_TOKEN"],
		];
		const storeInstanceId = createHash("sha256").update(JSON.stringify(cacheContext)).digest("hex");
		super(
			{
				skillName: "canvas",
				skillType: "canvas-lms",
				description:
					"Student Canvas LMS. Use 'weekly', 'next_week', 'this_and_next_week' or 'all_pending' for live pending online assignments, 'grading' for cited course policies, or topic words for lecture file contents.",
				capabilities: ["lexical", "scoped", "api"],
				defaultTags: ["canvas", "education"],
				contentType: "course",
				manifestDescription:
					"Use weekly, next_week, this_and_next_week or all_pending for live personal deadlines; topic words for course materials; grading for course policies.",
			},
			{ ...options, storeInstanceId, connector: new CanvasConnector(config) },
		);
		this.config = config;
		if (options.workspaceRoot)
			this.cachePath = datasourceChunkStorePath(options.workspaceRoot, "canvas", storeInstanceId);
	}

	override async index(options?: Parameters<ConnectorDatasourceSkill["index"]>[0]) {
		const result = await super.index(options);
		if (!result.ok) this.store.replaceDocuments([]);
		return result;
	}
	override retrievalMethods(): readonly RetrievalMethod[] {
		const [base] = super.retrievalMethods();
		if (!base) throw new Error("Missing connector retrieval method");
		return [{ describe: () => base.describe(), retrieve: (query, options) => this.searchCanvas(query, options) }];
	}

	private async searchCanvas(query: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		const client = new CanvasClient(this.config, options.signal);
		const courses = await client.courseIds();
		const name = this.definition.skillName;
		const root = `/${name}/${this.instanceId}/courses/`;
		const hit = (source: string, score: number, content: string, data: Record<string, unknown>) => ({
			id: source,
			source,
			score,
			content,
			metadata: { ...data, method: `${name}-lexical`, datasourceId: name, instanceId: this.instanceId },
		});
		const range = assignmentRange(query);
		if (range) {
			const ids = courses.filter((id) => matchesDatasourceScope(`${root + id}/assignments`, options.scope));
			if (!ids.length && options.scope) return [];
			const report = await remaining(client, ids, Date.now(), range);
			const source = ids.length === 1 ? `${root + ids[0]}/assignments` : `${root}${range}`;
			return [
				hit(source, 1, JSON.stringify(report), { kind: range === "weekly" ? "weekly" : "assignments", ...report }),
			];
		}
		if (!courses.length) return [];
		if (this.cachePath) {
			const modified = statSync(this.cachePath, { throwIfNoEntry: false })?.mtimeMs;
			if (modified !== undefined && modified !== this.cacheModified && this.store.load())
				this.cacheModified = modified;
		}
		const scoped = this.store
			.chunks()
			.filter((c) => c.metadata.origin === client.origin && courses.includes(String(c.metadata.courseId)));
		const named = query.match(/([\p{L}\d]+)\s*(?:수업|과목|강의)(?:에서|의|에서의)/u)?.[1];
		const availablePolicies = scoped.filter((c) => c.metadata.kind === "policy");
		const namedPolicies = named
			? availablePolicies.filter((c) => String(c.metadata.course).replace(/\s/g, "").includes(named))
			: [];
		const policies = namedPolicies.length ? namedPolicies : availablePolicies;
		if (!policies.length) throw new Error("Refresh the Canvas datasource for the selected courses first");
		const policyQuery = /^grading$|출석|중간|기말|평가\s*기준|성적\s*비율|grading|attendance/i.test(query);
		if (policyQuery) {
			const results = [];
			for (const chunk of policies) {
				const meta = chunk.metadata;
				const source = `${root + meta.courseId}/policy`;
				if (!matchesDatasourceScope(source, options.scope)) continue;
				const data = { ...meta, activeCourseCount: courses.length, ...grading(meta.evidence as Evidence[]) };
				results.push(hit(source, 1, JSON.stringify(data), data));
			}
			return results;
		}
		const requiredTerms = symbolicTerms(query);
		const policyIds = new Set(policies.map((c) => c.metadata.courseId));
		const allowed = new Set(
			scoped.filter((c) => c.metadata.kind === "file" && policyIds.has(c.metadata.courseId)).map((c) => c.chunkId),
		);
		const phrases = /[가-힣]/.test(query)
			? (query.toLowerCase().match(/\b[a-z][a-z\d-]+(?:[ \t]+[a-z][a-z\d-]+)+\b/g) ?? [])
			: [];
		const results = [];
		for (const { chunk, score } of this.store.search(query, this.store.chunks().length)) {
			if (!allowed.has(chunk.chunkId)) continue;
			if (requiredTerms.length) {
				const found = symbolicTerms(chunk.content);
				if (!requiredTerms.every((term) => found.includes(term) || found.includes(`${term}tree`))) continue;
			}
			const m = chunk.metadata;
			const source = `${root + m.courseId}/files/${m.fileId}/${chunk.chunkId}`;
			if (!matchesDatasourceScope(source, options.scope)) continue;
			const policy = policies.find((p) => p.metadata.courseId === m.courseId);
			results.push(
				hit(
					source,
					phrases.some((phrase) => chunk.content.toLowerCase().includes(phrase)) ? score * 2 : score,
					chunk.content,
					{
						...m,
						refreshedAt: policy?.metadata.refreshedAt,
						issues: policy?.metadata.issues,
					},
				),
			);
		}
		for (const c of policies) {
			const m = c.metadata;
			const source = `${root + m.courseId}/coverage`;
			if (Array.isArray(m.issues) && m.issues.length && matchesDatasourceScope(source, options.scope))
				results.push(
					hit(source, 0.01, JSON.stringify(m.issues), {
						kind: "coverage",
						courseId: m.courseId,
						issues: m.issues,
					}),
				);
		}
		return results;
	}
}
