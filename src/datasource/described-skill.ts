import type { RetrievalMethod } from "../retrieval/types.ts";
import type {
	DatasourceGrepHit,
	DatasourceGrepOptions,
	DatasourceIndexOptions,
	DatasourceIndexResult,
	DatasourcePreview,
	DatasourcePreviewOptions,
	DatasourceSkill,
	DatasourceSkillDescriptor,
	DatasourceSkillManifest,
	PollingMetadata,
	SearchFilterSpec,
	SourceDescription,
} from "./types.ts";

export class DescribedDatasourceSkill implements DatasourceSkill {
	private readonly skill: DatasourceSkill;
	private readonly description: string;
	readonly grep?: (pattern: string, options?: DatasourceGrepOptions) => Promise<readonly DatasourceGrepHit[]>;
	readonly preview?: (source: string, options?: DatasourcePreviewOptions) => Promise<DatasourcePreview | null>;

	constructor(skill: DatasourceSkill, description: string) {
		this.skill = skill;
		this.description = description;
		if (typeof skill.grep === "function") {
			this.grep = (pattern, options) => this.skill.grep!(pattern, options);
		}
		if (typeof skill.preview === "function") {
			this.preview = (source, options) => this.skill.preview!(source, options);
		}
	}

	close(): void {
		(this.skill as { close?(): void }).close?.();
	}

	describe(): DatasourceSkillDescriptor {
		return { ...this.skill.describe(), description: this.description };
	}

	polling(): PollingMetadata {
		return this.skill.polling();
	}

	index(options?: DatasourceIndexOptions): Promise<DatasourceIndexResult> {
		return this.skill.index(options);
	}

	retrievalMethods(): readonly RetrievalMethod[] {
		return this.skill.retrievalMethods();
	}

	searchFilters(): Promise<readonly SearchFilterSpec[]> {
		return this.skill.searchFilters?.() ?? Promise.resolve([]);
	}

	describeSources(): readonly SourceDescription[] {
		return this.skill.describeSources();
	}

	skillManifest(): DatasourceSkillManifest {
		const manifest = this.skill.skillManifest();
		return {
			...manifest,
			description: this.description,
			content: `${manifest.content}\n\n## Operator description\n\n${this.description}`,
		};
	}
}
