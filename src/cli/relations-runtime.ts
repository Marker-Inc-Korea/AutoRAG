import { randomUUID } from "node:crypto";
import { isAbsolute } from "node:path";
import type {
	ProjectRetrieval,
	RelationJudge,
	RelationsRepositoryFactory,
	RelationsServices,
} from "../project-relations/ports.ts";
import { createQwenRelationJudge, type QwenJudgeOptions } from "../project-relations/qwen.ts";
import { createRelationsServices } from "../project-relations/service.ts";
import type { CliConfig } from "./config.ts";

export interface RelationsRuntimeBindings {
	readonly repositoryFactory: RelationsRepositoryFactory;
	readonly retrieval: ProjectRetrieval;
	readonly judge?: RelationJudge;
	readonly qwen?: QwenJudgeOptions;
}

export async function createConfiguredRelationsServices(
	config: CliConfig,
	bindings: RelationsRuntimeBindings,
): Promise<RelationsServices> {
	if (!isAbsolute(config.workspacePath))
		throw new Error(`Relations workspace must be absolute: ${config.workspacePath}`);
	return createRelationsServices({
		repositoryFactory: bindings.repositoryFactory,
		retrieval: bindings.retrieval,
		judge: bindings.judge ?? createQwenRelationJudge(bindings.qwen),
		now: () => new Date().toISOString(),
		createProjectId: randomUUID,
	});
}
