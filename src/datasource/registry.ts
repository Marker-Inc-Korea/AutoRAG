import type { RetrievalMethod } from "../retrieval/types.ts";
import { buildDatasourceInstanceSource } from "./scope.ts";
import type { DatasourceInstance, DatasourceSkill, DatasourceSkillDescriptor, PollingMetadata } from "./types.ts";

export interface RegisteredDatasourceSkill {
	readonly skill: DatasourceSkill;
	readonly descriptor: DatasourceSkillDescriptor;
}

export class DatasourceSkillRegistry {
	private readonly skills = new Map<string, RegisteredDatasourceSkill>();

	register(skill: DatasourceSkill): void {
		const descriptor = skill.describe();
		const id = descriptor.name;
		if (id.length === 0) {
			throw new Error("Cannot register a datasource skill with an empty name");
		}
		if (this.skills.has(id)) {
			throw new Error(`Datasource skill "${id}" is already registered`);
		}
		this.skills.set(id, { skill, descriptor });
	}

	list(): readonly RegisteredDatasourceSkill[] {
		return Array.from(this.skills.values());
	}

	byTag(tag: string): readonly RegisteredDatasourceSkill[] {
		return this.list().filter((entry) => entry.descriptor.tags.includes(tag));
	}

	get(id: string): RegisteredDatasourceSkill | undefined {
		return this.skills.get(id);
	}

	resolveInstances(): readonly DatasourceInstance[] {
		const out: DatasourceInstance[] = [];
		for (const { skill, descriptor } of this.skills.values()) {
			const instanceIds = descriptor.instances ?? [];
			const polling = safePolling(skill);
			for (const id of instanceIds) {
				out.push({
					id,
					skill,
					descriptor,
					sourcePath: buildDatasourceInstanceSource(descriptor.name, id),
					polling,
				});
			}
		}
		return out;
	}

	retrievalMethods(): readonly RetrievalMethod[] {
		const out: RetrievalMethod[] = [];
		for (const { skill } of this.skills.values()) {
			out.push(...skill.retrievalMethods());
		}
		return out;
	}
}

function safePolling(skill: DatasourceSkill): PollingMetadata | undefined {
	try {
		return skill.polling();
	} catch {
		return undefined;
	}
}
