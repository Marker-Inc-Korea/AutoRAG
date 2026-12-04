import { randomUUID } from "node:crypto";
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fauxAssistantMessage, fauxToolCall } from "@earendil-works/pi-ai";
import { registerFauxProvider } from "@earendil-works/pi-ai/compat";
import type { ExtensionUIContext } from "@earendil-works/pi-coding-agent";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import type { PermissionMode } from "../../src/agent/permission-gate.ts";
import { registerChannelKind, unregisterChannelKind } from "../../src/messaging/registry.ts";
import { assertEnvName } from "../../src/messaging/support.ts";
import { baselineJev } from "../helpers/baseline-jev.ts";

/**
 * A real pi session hosted the way the TUI and the app host it: a model calls `send_message`, the permission gate
 * puts the message to the user through the session's UI, and only an approval lets it reach the channel.
 */

let root: string;
const delivered: string[] = [];

beforeEach(() => {
	root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-send-approval-")));
	registerChannelKind<{ kind: "echo"; tokenEnv: string }>({
		kind: "echo",
		validate: (raw, path) => ({ kind: "echo", tokenEnv: assertEnvName(raw.tokenEnv, `${path}.tokenEnv`) }),
		create: (id) => ({
			id,
			kind: "echo",
			addressing: "fixed",
			describe: () => "echo test channel",
			async send(message) {
				delivered.push(message.text);
				return { destination: "echo-room", ids: ["e1"] };
			},
		}),
	});
});

afterEach(() => {
	unregisterChannelKind("echo");
	delivered.length = 0;
	rmSync(root, { recursive: true, force: true });
});

interface Dialog {
	readonly title: string;
	readonly options: readonly string[];
}

async function sendThroughSession(mode: PermissionMode, answer: string | undefined) {
	const registration = registerFauxProvider({ api: `faux-send-${randomUUID()}`, models: [{ id: "send" }] });
	registration.setResponses([
		fauxAssistantMessage("fast answer", { stopReason: "stop" }),
		fauxAssistantMessage([fauxToolCall("send_message", { channel: "ops", text: "deploy finished" })], {
			stopReason: "toolUse",
		}),
		fauxAssistantMessage("done", { stopReason: "stop" }),
	]);
	const agentDir = join(root, "agent");
	mkdirSync(agentDir, { recursive: true });
	const model = registration.getModel();
	writeFileSync(
		join(agentDir, "settings.json"),
		JSON.stringify({ defaultProvider: model.provider, defaultModel: model.id }),
	);
	const agent = new AutoRAGAgent({
		model,
		apiKey: "unused",
		searchPaths: [root],
		workspacePath: root,
		memoryPath: join(root, "memory.json"),
		minSync: { autoInstall: false },
		jikji: false,
		webSearch: false,
		piAgentDir: agentDir,
		piSessionDir: join(root, "sessions"),
		permissionMode: mode,
		jev: baselineJev(),
		messaging: { channels: { ops: { kind: "echo", tokenEnv: "T" } } } as never,
	});
	const dialogs: Dialog[] = [];
	const noop = () => undefined;
	const hosted = await agent.createPiInteractiveRuntime();
	try {
		await hosted.runtime.session.bindExtensions({
			uiContext: {
				select: async (title: string, options: string[]) => {
					dialogs.push({ title, options });
					return answer;
				},
				confirm: async () => false,
				input: async () => undefined,
				notify: noop,
				onTerminalInput: () => noop,
				setStatus: noop,
				setWorkingMessage: noop,
				setWorkingVisible: noop,
				setWorkingIndicator: noop,
				setHiddenThinkingLabel: noop,
				setWidget: noop,
				setFooter: noop,
				setHeader: noop,
				setTitle: noop,
				theme: { fg: (_color: string, text: string) => text },
			} as unknown as ExtensionUIContext,
		});
		await hosted.runtime.session.prompt("tell the ops channel the deploy finished", { source: "interactive" });
		await agent.waitForIdle();
	} finally {
		await hosted.dispose();
		registration.unregister();
	}
	return { dialogs };
}

describe("send_message approval in a hosted pi session", () => {
	for (const mode of ["readonly", "full"] as const) {
		it(`delivers only after the user allows it (${mode})`, async () => {
			const { dialogs } = await sendThroughSession(mode, "Allow once");
			expect(dialogs).toHaveLength(1);
			expect(dialogs[0]?.title).toContain("deploy finished");
			expect(dialogs[0]?.title).toContain("channel: ops");
			expect(delivered).toEqual(["deploy finished"]);
		});

		it(`delivers nothing when the user denies it (${mode})`, async () => {
			const { dialogs } = await sendThroughSession(mode, "Deny");
			expect(dialogs).toHaveLength(1);
			expect(delivered).toEqual([]);
		});

		it(`delivers nothing when the dialog is dismissed (${mode})`, async () => {
			await sendThroughSession(mode, undefined);
			expect(delivered).toEqual([]);
		});
	}
});
