import { validateJudgeBatch } from "../../src/project-relations/evidence.ts";
import { createQwenRelationJudge } from "../../src/project-relations/qwen.ts";
import { judgeInput, modelDecisions } from "../../test/project-relations/contract-examples.ts";

try {
	const result = await createQwenRelationJudge()(judgeInput);
	const checked = validateJudgeBatch(judgeInput, result, new Date().toISOString());
	const expected = new Map(modelDecisions.map((decision) => [decision.resourceId, decision.relation]));
	const passed = checked.every(
		(decision) => decision.relation === expected.get(decision.resourceId) && decision.validationStatus !== "invalid",
	);
	console.log(
		JSON.stringify(
			{
				live: true,
				passed,
				model: result.model,
				modelCalls: result.modelCalls,
				durationMs: result.durationMs,
				usage: result.usage,
				decisions: checked.map((decision) => ({
					resourceId: decision.resourceId,
					relation: decision.relation,
					validationStatus: decision.validationStatus,
					citations: decision.evidence.length,
				})),
			},
			null,
			2,
		),
	);
	if (!passed) process.exitCode = 1;
} catch (error) {
	const key = process.env.QWEN_API_KEY;
	const message = error instanceof Error ? error.message : String(error);
	console.error(key ? message.replaceAll(key, "[redacted]") : message);
	process.exitCode = 1;
}
