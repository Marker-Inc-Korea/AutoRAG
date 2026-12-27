import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import { Type } from "typebox";
import type { RuntimeSurface } from "./runtime-surface.ts";

export const INSPECT_RUNTIME_STATE_TOOL_NAME = "inspect_runtime_state";

export type RuntimeStateSection = "all" | "indexing" | "datasources" | "features" | "surface";

export interface RuntimeDatasourceInfo {
	readonly id: string;
	readonly type: string;
	readonly description: string;
}

export interface RuntimeStateSnapshot {
	readonly surface: RuntimeSurface;
	readonly appName: string;
	readonly configPath: string | null;
	readonly workspacePath: string;
	readonly model: string | null;
	readonly permissionMode: string;
	readonly indexing: {
		readonly searchPaths: readonly string[];
		readonly excludePaths: readonly string[];
		readonly minSyncConfigured: boolean;
		readonly lightfindEnabled: boolean;
		readonly dupeyEnabled: boolean;
	};
	readonly datasources: {
		readonly configured: readonly RuntimeDatasourceInfo[];
	};
	readonly features: {
		readonly webSearchEnabled: boolean;
		readonly rerankEnabled: boolean;
		readonly imageGenerationEnabled: boolean;
		readonly pastChatsMemoryEnabled: boolean;
		readonly messagingConfigured: boolean;
		readonly selfConfigEnabled: boolean;
	};
	readonly hostExtra?: Readonly<Record<string, unknown>>;
}

export interface InspectRuntimeStateDetails {
	readonly section: RuntimeStateSection;
	readonly surface: RuntimeSurface;
}

const inspectRuntimeStateSchema = Type.Object({
	section: Type.Optional(
		Type.Union(
			[
				Type.Literal("all"),
				Type.Literal("indexing"),
				Type.Literal("datasources"),
				Type.Literal("features"),
				Type.Literal("surface"),
			],
			{
				description:
					"Which slice of live runtime state to inspect (default: 'all'). Use when asked about current folders, connected datasources, enabled features, model, or runtime mode.",
			},
		),
	),
});

function selectSection(snapshot: RuntimeStateSnapshot, section: RuntimeStateSection): Record<string, unknown> {
	if (section === "all") {
		return {
			section,
			...snapshot,
		};
	}
	if (section === "surface") {
		return {
			section,
			surface: snapshot.surface,
			appName: snapshot.appName,
			configPath: snapshot.configPath,
			workspacePath: snapshot.workspacePath,
			model: snapshot.model,
			permissionMode: snapshot.permissionMode,
			...(snapshot.hostExtra !== undefined ? { hostExtra: snapshot.hostExtra } : {}),
		};
	}
	if (section === "indexing") {
		return {
			section,
			surface: snapshot.surface,
			indexing: snapshot.indexing,
		};
	}
	if (section === "datasources") {
		return {
			section,
			surface: snapshot.surface,
			datasources: snapshot.datasources,
			...(snapshot.hostExtra !== undefined ? { hostExtra: snapshot.hostExtra } : {}),
		};
	}
	return {
		section,
		surface: snapshot.surface,
		features: snapshot.features,
		...(snapshot.hostExtra !== undefined ? { hostExtra: snapshot.hostExtra } : {}),
	};
}

export function createInspectRuntimeStateTool(
	readSnapshot: () => Promise<RuntimeStateSnapshot> | RuntimeStateSnapshot,
): AgentTool<typeof inspectRuntimeStateSchema, InspectRuntimeStateDetails> {
	return {
		name: INSPECT_RUNTIME_STATE_TOOL_NAME,
		label: "Inspect Runtime State",
		description:
			"Read-only live snapshot of the current AutoRAG/Dazzi runtime state: active surface (tui/cli/mcp/dazzi/sdk), indexed search folders, excluded paths, connected datasources, active model, and enabled features. Always call this before answering questions about current setup, connected apps, or capabilities.",
		parameters: inspectRuntimeStateSchema,
		async execute(_toolCallId, params): Promise<AgentToolResult<InspectRuntimeStateDetails>> {
			const section: RuntimeStateSection = params.section ?? "all";
			const snapshot = await readSnapshot();
			const payload = selectSection(snapshot, section);
			return {
				content: [{ type: "text", text: JSON.stringify(payload, null, 2) }],
				details: {
					section,
					surface: snapshot.surface,
				},
			};
		},
	};
}
