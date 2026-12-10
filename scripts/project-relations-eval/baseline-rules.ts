import { readFileSync } from "node:fs";
import { basename, dirname } from "node:path";
import type { ProjectDraft, RelationType } from "../../src/project-relations/types.ts";
import type { RunObservation } from "./metrics.ts";

export interface EvaluationSource {
	fixtureId: string;
	path: string;
	sourceKind: ProjectDraft["anchors"][number]["sourceKind"];
}

export function evaluateRules(
	project: ProjectDraft,
	sources: readonly EvaluationSource[],
	anchor: EvaluationSource,
): RunObservation {
	const start = performance.now();
	const candidates: string[] = [];
	const included: string[] = [];
	const relations: Record<string, RelationType> = {};
	const label = project.label.toLocaleLowerCase("en-US").replaceAll("-", " ");
	for (const source of sources) {
		if (source.fixtureId === anchor.fixtureId) continue;
		const raw = readFileSync(source.path, "utf8");
		const title = source.sourceKind === "eml" ? /^Subject:[^\r\n]*/imu.exec(raw)?.[0] : raw.split(/\r?\n/u, 1)[0];
		const matches = [basename(source.path), title ?? ""].some((value) =>
			value.toLocaleLowerCase("en-US").replaceAll("-", " ").includes(label),
		);
		if (!matches && dirname(source.path) !== dirname(anchor.path)) continue;
		candidates.push(source.fixtureId);
		relations[source.fixtureId] = matches ? "member" : "insufficient_evidence";
		if (matches) included.push(source.fixtureId);
	}
	return {
		status: "complete",
		candidates,
		relations,
		included,
		durationMs: performance.now() - start,
		stats: { retrievalCalls: 0, modelCalls: 0 },
	};
}
