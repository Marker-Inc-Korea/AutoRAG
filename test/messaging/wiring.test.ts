import { randomUUID } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { type FauxProviderRegistration, fauxAssistantMessage, fauxToolCall } from "@earendil-works/pi-ai";
import { registerFauxProvider } from "@earendil-works/pi-ai/compat";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { buildSystemPrompt } from "../../src/agent/system-prompt.ts";
import { buildAgentOptions, ConfigError, resolveConfig } from "../../src/cli/config.ts";
import { GMAIL_KEYCHAIN_SERVICE, memorySecretStore } from "../../src/messaging/gmail/tokens.ts";
import { registerChannelKind, unregisterChannelKind } from "../../src/messaging/registry.ts";
import { assertEnvName } from "../../src/messaging/support.ts";
import { MessagingConfigError } from "../../src/messaging/types.ts";
import { baselineJev } from "../helpers/baseline-jev.ts";

let root: string;
const registrations: FauxProviderRegistration[] = [];
const sent: { channel: string; text: string; to?: readonly string[] }[] = [];

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-messaging-wiring-"));
	registerChannelKind<{ kind: "echo"; tokenEnv: string }>({
		kind: "echo",
		validate(raw, path) {
			return { kind: "echo", tokenEnv: assertEnvName(raw.tokenEnv, `${path}.tokenEnv`) };
		},
		create: (id) => ({
			id,
			kind: "echo",
			addressing: "fixed",
			describe: () => "echo test channel; needs nothing (this part is for the model)",
			whereTo: () => "the echo room",
			async send(message) {
				sent.push({ channel: id, text: message.text });
				return { destination: "echo-room", ids: ["e1"] };
			},
		}),
	});
});

afterEach(() => {
	unregisterChannelKind("echo");
	sent.length = 0;
	for (const registration of registrations.splice(0)) registration.unregister();
	rmSync(root, { recursive: true, force: true });
});

function configFile(messaging: unknown): string {
	const path = join(root, "config.json");
	writeFileSync(path, JSON.stringify({ searchPaths: [root], messaging }));
	return path;
}

const resolve = (messaging: unknown) =>
	resolveConfig({ flags: { config: configFile(messaging) }, cwd: root, env: { HOME: root } });

describe("messaging config", () => {
	it("has no messaging option when the section is absent", () => {
		const config = resolve(undefined);
		expect(config.messaging).toBeUndefined();
		expect(buildAgentOptions(config).messaging).toBeUndefined();
	});

	it("validates the section on load and hands it to the agent", () => {
		const config = resolve({ channels: { ops: { kind: "echo", tokenEnv: "OPS_TOKEN" } } });
		expect(buildAgentOptions(config).messaging).toEqual({
			channels: { ops: { kind: "echo", tokenEnv: "OPS_TOKEN" } },
		});
	});

	it("reports a bad section as a config error naming the path, never the value", () => {
		const attempt = () => resolve({ channels: { ops: { kind: "echo", tokenEnv: "123:SECRET-TOKEN" } } });
		expect(attempt).toThrow(ConfigError);
		expect(attempt).toThrow(/messaging\.channels\.ops\.tokenEnv/);
		expect(attempt).not.toThrow(/SECRET-TOKEN/);
	});

	it("exports the config error as a MessagingConfigError underneath", () => {
		expect(() => resolve({ nope: 1 })).toThrow(/messaging\.nope/);
		expect(new MessagingConfigError("x")).toBeInstanceOf(Error);
	});
});

function agentWith(
	messaging: unknown,
	registration: FauxProviderRegistration,
	permissionMode: "full" | "readonly" = "full",
	extra: Record<string, unknown> = {},
) {
	return new AutoRAGAgent({
		model: registration.getModel(),
		searchPaths: [root],
		workspacePath: root,
		memoryPath: join(root, "memory.json"),
		minSync: { autoInstall: false },
		jikji: false,
		webSearch: false,
		jev: baselineJev(),
		permissionMode,
		...extra,
		...(messaging === undefined ? {} : { messaging: messaging as never }),
	});
}

function faux(): FauxProviderRegistration {
	const registration = registerFauxProvider({ api: `faux-${randomUUID()}`, models: [{ id: "msg" }] });
	registrations.push(registration);
	return registration;
}

const toolNames = (agent: AutoRAGAgent): string[] =>
	(agent as unknown as { tools: { name: string }[] }).tools.map((t) => t.name);

describe("agent registration", () => {
	it("registers send_message only when a channel is configured", () => {
		expect(toolNames(agentWith(undefined, faux()))).not.toContain("send_message");
		expect(toolNames(agentWith({ channels: {} }, faux()))).not.toContain("send_message");
		const agent = agentWith({ channels: { ops: { kind: "echo", tokenEnv: "T" } } }, faux());
		expect(toolNames(agent)).toContain("send_message");
	});

	it("drops a caller tool that reuses the name, because the agent owns it", () => {
		const agent = new AutoRAGAgent({
			model: faux().getModel(),
			searchPaths: [root],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			jikji: false,
			webSearch: false,
			jev: baselineJev(),
			messaging: { channels: { ops: { kind: "echo", tokenEnv: "T" } } } as never,
			tools: [
				{
					name: "send_message",
					label: "x",
					description: "x",
					parameters: {} as never,
					execute: async () => ({ content: [], details: {} }),
				},
			],
		});
		expect((agent as unknown as { droppedCallerToolNames: string[] }).droppedCallerToolNames).toContain(
			"send_message",
		);
	});

	it("sends through a headless session when the host supplies approveSend and the person says yes", async () => {
		const seen: unknown[] = [];
		const registration = faux();
		registration.setResponses([
			fauxAssistantMessage([fauxToolCall("send_message", { channel: "ops", text: "deploy finished" })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage("sent", { stopReason: "stop" }),
			fauxAssistantMessage("sent", { stopReason: "stop" }),
		]);
		const agent = agentWith({ channels: { ops: { kind: "echo", tokenEnv: "T" } } }, registration, "readonly", {
			approveSend: async (request: unknown) => {
				seen.push(request);
				return { approved: true };
			},
		});
		await agent.searchDocuments("tell the ops channel the deploy finished");
		// The person sees where it goes (whereTo), not the model's usage notes (describe).
		expect(seen).toEqual([{ channel: "ops", destination: "the echo room", text: "deploy finished" }]);
		expect(sent).toEqual([{ channel: "ops", text: "deploy finished" }]);
	});

	it("does not send when the host's approveSend says no", async () => {
		const registration = faux();
		registration.setResponses([
			fauxAssistantMessage([fauxToolCall("send_message", { channel: "ops", text: "deploy finished" })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage("ok, not sent", { stopReason: "stop" }),
			fauxAssistantMessage("ok, not sent", { stopReason: "stop" }),
		]);
		const agent = agentWith({ channels: { ops: { kind: "echo", tokenEnv: "T" } } }, registration, "full", {
			approveSend: async () => ({ approved: false, note: "hold off" }),
		});
		await agent.searchDocuments("tell the ops channel the deploy finished");
		expect(sent).toEqual([]);
	});

	it("reads a channel's login from the host's messagingSecrets instead of the OS store", async () => {
		const registration = faux();
		registration.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("send_message", {
						channel: "mail",
						to: ["minji@example.com"],
						subject: "Q3",
						text: "numbers",
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage("sent", { stopReason: "stop" }),
			fauxAssistantMessage("sent", { stopReason: "stop" }),
		]);
		const store = memorySecretStore();
		await store.set(
			GMAIL_KEYCHAIN_SERVICE,
			"me@gmail.com",
			JSON.stringify({
				version: 1,
				email: "me@gmail.com",
				clientId: "client",
				clientSecret: "secret",
				refreshToken: "refresh",
				accessToken: "host-token",
				expiresAt: Date.now() + 3_600_000,
				scopes: [],
			}),
		);
		const gmailCalls: { url: string; authorization: string | null }[] = [];
		const asked: unknown[] = [];
		const realFetch = globalThis.fetch;
		vi.stubGlobal("fetch", async (input: string | URL | Request, init?: RequestInit) => {
			const url = String(input);
			if (!url.startsWith("https://gmail.googleapis.com/")) return realFetch(input, init);
			gmailCalls.push({ url, authorization: new Headers(init?.headers).get("authorization") });
			return new Response(JSON.stringify({ id: "m1", labelIds: ["SENT"] }), { status: 200 });
		});
		try {
			const agent = agentWith(
				{ channels: { mail: { kind: "gmail", account: "me@gmail.com" } } },
				registration,
				"readonly",
				{
					approveSend: async (request: unknown) => {
						asked.push(request);
						return { approved: true };
					},
					messagingSecrets: store,
				},
			);
			await agent.searchDocuments("email Minji the numbers");
		} finally {
			vi.unstubAllGlobals();
		}
		expect(gmailCalls).toEqual([
			{ url: "https://gmail.googleapis.com/gmail/v1/users/me/messages/send", authorization: "Bearer host-token" },
		]);
		// The card gets where the message goes as data, so the host can say it in the person's language.
		expect(asked).toMatchObject([
			{ channel: "mail", where: { kind: "gmail", account: "me@gmail.com", mode: "send" } },
		]);
	});

	it("does not send through a real pi session that has nobody to ask, even in full mode", async () => {
		for (const mode of ["full", "readonly"] as const) {
			sent.length = 0;
			const registration = faux();
			registration.setResponses([
				fauxAssistantMessage([fauxToolCall("send_message", { channel: "ops", text: "deploy finished" })], {
					stopReason: "toolUse",
				}),
				fauxAssistantMessage("not sent", { stopReason: "stop" }),
				fauxAssistantMessage("not sent", { stopReason: "stop" }),
			]);
			const agent = agentWith({ channels: { ops: { kind: "echo", tokenEnv: "T" } } }, registration, mode);
			await agent.searchDocuments("tell the ops channel the deploy finished");
			expect(sent, mode).toEqual([]);
		}
	});
});

describe("system prompt", () => {
	const base = { toolNames: ["bash", "send_message"] };

	it("lists the tool and states the sending rules when send_message is registered", () => {
		const prompt = buildSystemPrompt(base);
		expect(prompt).toContain("`send_message`");
		expect(prompt).toMatch(/only when the user asks/i);
		expect(prompt).toMatch(/never retry|do not (send|retry)/i);
	});

	it("says nothing about sending when the tool is absent", () => {
		expect(buildSystemPrompt({ toolNames: ["bash"] })).not.toContain("send_message");
	});
});

describe("config wiring with readonly/full modes", () => {
	const messaging = { channels: { ops: { kind: "echo", tokenEnv: "T" } } };
	const resolveWith = (opts: { flags?: Record<string, string>; env?: Record<string, string> }) =>
		resolveConfig({
			flags: { config: configFile(messaging), ...opts.flags },
			cwd: root,
			env: { HOME: root, ...opts.env },
		});

	it("defaults to readonly so sends require approval (or block without a UI) by default", () => {
		const config = resolveWith({});
		expect(config.permissionMode).toBe("readonly");
		const opts = buildAgentOptions(config);
		expect(opts.messaging).toBeDefined();
		expect(opts.permissionMode).toBe("readonly");
	});

	it("forwards messaging and full mode when the user opts into full via flag or environment", () => {
		const byFlag = resolveWith({ flags: { "permission-mode": "full" } });
		expect(buildAgentOptions(byFlag).messaging).toBeDefined();
		expect(buildAgentOptions(byFlag).permissionMode).toBe("full");
		const byEnv = resolveWith({ env: { AUTORAG_PERMISSION_MODE: "full" } });
		expect(buildAgentOptions(byEnv).messaging).toBeDefined();
		expect(buildAgentOptions(byEnv).permissionMode).toBe("full");
	});
});
