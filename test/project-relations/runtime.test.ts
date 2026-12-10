import { describe, expect, it, vi } from "vitest";
import type { CliConfig } from "../../src/cli/config.ts";
import { createConfiguredRelationsServices } from "../../src/cli/relations-runtime.ts";
import type { ProjectRetrieval, RelationsRepository } from "../../src/project-relations/ports.ts";

const config: CliConfig = {
	searchPaths: ["/synthetic"],
	workspacePath: "/synthetic",
	memoryPath: "/synthetic/memory.json",
};

function bindings() {
	const repository = {
		registerResource: vi.fn(),
		listResources: vi.fn(),
		saveProject: vi.fn(),
		listProjects: vi.fn().mockResolvedValue([]),
		readProjectSnapshot: vi.fn(),
		saveAutoDecisions: vi.fn(),
		setOverride: vi.fn(),
		resolveProjectScope: vi.fn(),
	} satisfies RelationsRepository;
	const retrieval = {
		observeResources: vi.fn(),
		prepareAnchors: vi.fn(),
		collectProjectCandidates: vi.fn(),
		searchProject: vi.fn(),
	} satisfies ProjectRetrieval;
	return { repository, repositoryFactory: vi.fn().mockReturnValue(repository), retrieval, qwen: { env: {} } };
}

describe("configured relations services", () => {
	it("creates services and lists projects without resolving model credentials", async () => {
		const deps = bindings();
		const services = await createConfiguredRelationsServices(config, deps);
		expect(deps.repositoryFactory).not.toHaveBeenCalled();
		const result = await services.listProjects({ workspacePath: config.workspacePath });
		expect(result.data).toEqual([]);
		expect(result.stats.modelCalls).toBe(0);
		expect(deps.repositoryFactory).toHaveBeenCalledWith({ workspacePath: "/synthetic" });
	});

	it("rejects unresolved relative workspace configuration", async () => {
		await expect(createConfiguredRelationsServices({ ...config, workspacePath: "." }, bindings())).rejects.toThrow();
	});
});
