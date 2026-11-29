import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { buildAgentOptions, ConfigError, resolveConfig } from "../../src/cli/config.ts";
import { buildChannels, normalizeMessagingConfig } from "../../src/messaging/index.ts";

let root: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-himalaya-config-"));
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

const mail = { kind: "himalaya", account: "gmail" };

function load(messaging: unknown) {
	const path = join(root, "config.json");
	writeFileSync(path, JSON.stringify({ searchPaths: [root], messaging }));
	return resolveConfig({ flags: { config: path }, cwd: root, env: { HOME: root } });
}

describe("himalaya in config.json", () => {
	it("is a built-in kind: the config loads and reaches the agent options", () => {
		const options = buildAgentOptions(load({ channels: { mail } }));
		expect(options.messaging?.channels.mail).toMatchObject({ kind: "himalaya", account: "gmail", mode: "send" });
	});

	it("builds a recipient channel from the loaded config", () => {
		const channels = buildChannels(normalizeMessagingConfig({ channels: { mail } }), { env: {}, fetch });
		expect(channels.get("mail")?.addressing).toBe("recipient");
	});

	it("is the only email kind: AgentMail is gone", () => {
		const attempt = () => load({ channels: { mail: { kind: "agentmail", apiKeyEnv: "X", inboxId: "a@b.co" } } });
		expect(attempt).toThrow(ConfigError);
		expect(attempt).toThrow(/is not a channel kind; use one of: himalaya/);
	});

	it("rejects a secret placed in the config as a config error that never echoes it", () => {
		const attempt = () => load({ channels: { mail: { ...mail, password: "not-a-real-credential" } } });
		expect(attempt).toThrow(ConfigError);
		expect(attempt).toThrow(/messaging\.channels\.mail\.password is not a recognized field/);
		expect(attempt).not.toThrow(/not-a-real-credential/);
	});
});
