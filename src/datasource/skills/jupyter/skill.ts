import {
	ConnectorDatasourceSkill,
	type ConnectorSkillDefinition,
	type ConnectorSkillOptions,
} from "../../connector-skill.ts";
import { JupyterConnector, type JupyterConnectorOptions } from "./connector.ts";

export const JUPYTER_SKILL_DEFINITION: ConnectorSkillDefinition = {
	skillName: "jupyter",
	skillType: "jupyter-notebooks",
	description: "Jupyter Server notebooks datasource",
	capabilities: ["notebooks", "api", "polling"],
	defaultTags: ["jupyter", "notebook"],
	contentType: "notebook-cell",
	manifestDescription:
		"Search notebook cells (Markdown, code, and saved text outputs) read from the configured Jupyter Server folder. Use for questions about experiments, analysis results, and tables kept in notebooks.",
	manifestNotes: [
		"Each result is one notebook cell. Its metadata carries the server-relative `path`, the 1-based `cellIndex` (empty cells are counted), and `cellType`; cite them so the user can open the exact cell.",
		"Code cells are never executed; only outputs already saved in the notebook are indexed.",
	],
};

export interface JupyterSkillOptions extends Omit<ConnectorSkillOptions, "connector"> {
	readonly connector?: JupyterConnector;
	readonly connectorOptions?: JupyterConnectorOptions;
}

export class JupyterSkill extends ConnectorDatasourceSkill {
	constructor(options: JupyterSkillOptions = {}) {
		const { connector, connectorOptions, ...rest } = options;
		super(JUPYTER_SKILL_DEFINITION, {
			...rest,
			connector: connector ?? new JupyterConnector(connectorOptions ?? {}),
		});
	}
}
