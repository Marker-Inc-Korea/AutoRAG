import { describe, expect, it } from "vitest";
import { buildReadOnlyPromptAddendum } from "../../src/agent/permission-gate.ts";
import { INSPECT_RUNTIME_STATE_TOOL_NAME } from "../../src/agent/runtime-status-tool.ts";
import { buildRuntimeSurfaceSection, type HostContext } from "../../src/agent/runtime-surface.ts";
import { buildSelfConfigPrompt } from "../../src/agent/self-config.ts";
import { buildSystemPrompt } from "../../src/agent/system-prompt.ts";

describe("runtime-surface", () => {
	it("emits surface tags and TUI slash-command tokens for tui surface", () => {
		const section = buildRuntimeSurfaceSection({ surface: "tui" });
		expect(section).toContain('<runtime_surface name="tui">');
		expect(section).toContain("</runtime_surface>");
		expect(section).toContain("/mode");
		expect(section).toContain("/permissions");
		expect(section).toContain("/embedding");
	});

	it("emits CLI subcommand tokens for cli surface", () => {
		const section = buildRuntimeSurfaceSection({ surface: "cli" });
		expect(section).toContain('<runtime_surface name="cli">');
		expect(section).toContain("autorag refresh");
		expect(section).toContain("autorag health");
		expect(section).toContain("autorag status");
	});

	it("emits MCP tool tokens and read_only attribute for mcp surface", () => {
		const readOnly = buildRuntimeSurfaceSection({ surface: "mcp", mcpReadOnly: true });
		expect(readOnly).toContain('<runtime_surface name="mcp" read_only="true">');
		expect(readOnly).toContain("autorag.status");
		expect(readOnly).toContain("autorag.search");

		const writable = buildRuntimeSurfaceSection({ surface: "mcp", mcpReadOnly: false });
		expect(writable).toContain('<runtime_surface name="mcp" read_only="false">');
		expect(writable).toContain("autorag.refresh");
	});

	it("emits Dazzi app attribute and structured host_guide tag for dazzi surface", () => {
		const context: HostContext = {
			surface: "dazzi",
			appName: "Dazzi",
			guide: "<dazzi_guide>CUSTOM_GUIDE_TOKEN</dazzi_guide>",
		};
		const section = buildRuntimeSurfaceSection(context);
		expect(section).toContain('<runtime_surface name="dazzi" app="Dazzi">');
		expect(section).toContain("<host_guide>");
		expect(section).toContain("CUSTOM_GUIDE_TOKEN");
		expect(section).toContain("</host_guide>");
	});

	it("wires hostContext and inspect_runtime_state into buildSystemPrompt", () => {
		const prompt = buildSystemPrompt({
			toolNames: ["search_all_documents", INSPECT_RUNTIME_STATE_TOOL_NAME],
			modelId: "test-model",
			hostContext: { surface: "dazzi", appName: "Dazzi", guide: "DAZZI_HOST_MARKER" },
		});
		expect(prompt).toContain('<runtime_surface name="dazzi" app="Dazzi">');
		expect(prompt).toContain("DAZZI_HOST_MARKER");
		expect(prompt).toContain(`\`${INSPECT_RUNTIME_STATE_TOOL_NAME}\``);
	});

	it("adapts buildSelfConfigPrompt for dazzi vs cli surfaces", () => {
		const base = {
			query: "connect discord",
			configPath: "/tmp/config.json",
			agentDir: "/tmp/agent",
			skill: { name: "autorag-setup", location: "/tmp/SKILL.md", content: "SKILL_BODY" },
			automations: true,
		};

		const cliPrompt = buildSelfConfigPrompt({ ...base, hostContext: { surface: "cli" } });
		expect(cliPrompt).toContain("autorag health --json --config /tmp/config.json");
		expect(cliPrompt).toContain("autorag models list --available --config /tmp/config.json");

		const dazziPrompt = buildSelfConfigPrompt({
			...base,
			hostContext: {
				surface: "dazzi",
				appName: "Dazzi",
				selfConfigGuide: "DAZZI_SELF_CONFIG_TOKEN",
			},
		});
		expect(dazziPrompt).toContain("<host_self_config_guide>");
		expect(dazziPrompt).toContain("DAZZI_SELF_CONFIG_TOKEN");
		expect(dazziPrompt).not.toContain("autorag health --json --config");
		expect(dazziPrompt).not.toContain("autorag models list --available --config");
	});

	it("emits surface-appropriate read-only permission switch tokens", () => {
		const tui = buildReadOnlyPromptAddendum("tui");
		expect(tui).toContain("/permissions full");
		expect(tui).toContain("Shift+Tab");

		const cli = buildReadOnlyPromptAddendum("cli");
		expect(cli).toContain("--permission-mode full");
		expect(cli).not.toContain("/permissions full");

		const dazzi = buildReadOnlyPromptAddendum("dazzi");
		expect(dazzi).not.toContain("/permissions full");
		expect(dazzi).not.toContain("--permission-mode full");
		expect(dazzi).not.toContain("Shift+Tab");
	});
});
