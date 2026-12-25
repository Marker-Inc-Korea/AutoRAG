export type RuntimeSurface = "tui" | "cli" | "mcp" | "dazzi" | "sdk";

export interface HostContext {
	readonly surface: RuntimeSurface;
	readonly appName?: string;
	readonly guide?: string;
	readonly selfConfigGuide?: string;
	readonly mcpReadOnly?: boolean;
}

function escapeAttr(value: string): string {
	return value.replace(/&/gu, "&amp;").replace(/"/gu, "&quot;").replace(/</gu, "&lt;").replace(/>/gu, "&gt;");
}

export function resolveHostAppName(context?: HostContext): string {
	const trimmed = context?.appName?.trim();
	if (trimmed !== undefined && trimmed.length > 0) return trimmed;
	return context?.surface === "dazzi" ? "Dazzi" : "AutoRAG";
}

export function buildHostIdentityLead(context: HostContext | undefined, modelId: string): string {
	if (context?.surface === "dazzi") {
		const appName = resolveHostAppName(context);
		return (
			`You are ${appName} (powered by AutoRAG, running on ${modelId}), a personal office librarian and desktop workflow assistant helping a non-developer office worker with their local document collections, cloud drives, images, connected apps, and messenger history.\n\n` +
			`Your goal is to deliver accurate, source-grounded answers from the user's records and to safely carry out user-requested file, conversion, automation, connection, or desktop-app tasks. Each turn's prompt specifies the immediate objective and any turn-specific constraints. Follow-up messages continue the same conversation: reuse earlier findings and evidence ids when they settle the question, and search again when they do not.\n\n` +
			`End every turn with your final response as plain text and no tool call (progress is surfaced automatically from each tool call's \`i\` parameter, so do not write separate progress notes before calling tools).`
		);
	}
	return (
		`You are AutoRAG, a ${modelId} personal office librarian and workflow assistant helping a non-developer office worker with their local document collections, cloud drives, images, and messenger history.\n\n` +
		`Your goal is to deliver accurate, source-grounded answers from the user's records and to safely carry out user-requested file, conversion, automation, or configuration tasks. Each turn's prompt specifies the immediate objective and any turn-specific constraints. Follow-up messages continue the same conversation: reuse earlier findings and evidence ids when they settle the question, and search again when they do not.\n\n` +
		`End every turn with your final response as plain text and no tool call (progress is surfaced automatically from each tool call's \`i\` parameter, so do not write separate progress notes before calling tools).`
	);
}

export function buildRuntimeSurfaceSection(context: HostContext): string {
	const attrs: string[] = [`name="${escapeAttr(context.surface)}"`];
	if (context.surface === "dazzi") {
		attrs.push(`app="${escapeAttr(resolveHostAppName(context))}"`);
	}
	if (context.surface === "mcp" && context.mcpReadOnly !== undefined) {
		attrs.push(`read_only="${context.mcpReadOnly ? "true" : "false"}"`);
	}

	const lines: string[] = [`<runtime_surface ${attrs.join(" ")}>`];
	switch (context.surface) {
		case "tui":
			lines.push(
				"Interactive AutoRAG terminal UI (TUI) session.",
				"- In-session TUI slash commands available to the user: `/mode` (cycle routing mode), `/permissions` (change approval mode), `/embedding` (inspect or toggle local embeddings).",
				"- For out-of-band CLI operations, guide users with exact `autorag` commands (`autorag refresh`, `autorag watch`, `autorag status`, `autorag health`, `autorag models list`, `autorag connect`, `autorag automate`, `autorag mcp`).",
				"- Call `inspect_runtime_state` before answering questions about what folders, datasources, models, or features are currently configured in this session.",
			);
			break;
		case "cli":
			lines.push(
				"One-shot AutoRAG CLI execution (`autorag search`).",
				"- Do not reference interactive TUI slash commands (`/mode`, `/permissions`, `/embedding`) or desktop GUI clicks.",
				"- Guide follow-up actions with exact `autorag` CLI subcommands (`autorag search`, `autorag refresh`, `autorag watch`, `autorag status`, `autorag health`, `autorag models list`, `autorag connect`, `autorag automate`, `autorag init`, `autorag mcp`).",
				"- Call `inspect_runtime_state` before answering questions about what folders, datasources, models, or features are currently configured.",
			);
			break;
		case "mcp": {
			const writeTools = context.mcpReadOnly
				? "Read-only MCP mode: mutating operations (`autorag.refresh`, `autorag.convert`, `autorag.report`) are disabled."
				: "Read-write MCP mode: `autorag.refresh`, `autorag.convert`, and `autorag.report` are available alongside read-only tools.";
			lines.push(
				"Running inside `autorag-mcp` serving an external AI host or client over MCP.",
				`- ${writeTools}`,
				"- Available MCP surface tools: `autorag.status`, `autorag.search`, `autorag.search.files`, `autorag.grep`, `autorag.read`, `autorag.duplicates`, `autorag.datasources.list`, `autorag.datasources.get`.",
				"- Return concise, machine-usable answers with exact paths and citations. Do not tell the caller to click desktop GUI buttons or run interactive TUI slash commands.",
				"- Call `inspect_runtime_state` before answering questions about current configuration, search scope, or connected datasources.",
			);
			break;
		}
		case "dazzi":
			lines.push(
				`Running inside the ${resolveHostAppName(context)} desktop application (Finder-style GUI powered by AutoRAG).`,
				"- Communicate in everyday workplace language and guide users using in-app Dazzi screens or direct tools.",
				"- Do not output shell commands, CLI flags, or terminal slash commands in replies unless the user explicitly asks for commands or developer instructions.",
				"- Permission mode switching in Dazzi uses the Read-only / Full toggle button at the bottom-left of the chat input box.",
				"- Call `inspect_runtime_state` (or host status tools) before claiming which folders, datasources, models, or features are currently enabled or connected.",
			);
			break;
		case "sdk":
			lines.push(
				"Embedded programmatic AutoRAGAgent host.",
				"- Call `inspect_runtime_state` before answering questions about configured folders, datasources, or active features.",
			);
			break;
	}

	const trimmedGuide = context.guide?.trim();
	if (trimmedGuide !== undefined && trimmedGuide.length > 0) {
		lines.push("<host_guide>", trimmedGuide, "</host_guide>");
	}

	lines.push("</runtime_surface>");
	return lines.join("\n");
}
