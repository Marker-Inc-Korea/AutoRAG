import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { ConfigError, normalizePrivacyConfig, resolveConfig } from "../../src/cli/config.ts";
import { configureSecretRedaction, secretRedactionEnabled } from "../../src/privacy/index.ts";

let root: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-privacy-config-"));
});

afterEach(() => {
	configureSecretRedaction(undefined);
	rmSync(root, { recursive: true, force: true });
});

function resolveFrom(extra: Record<string, unknown>) {
	const path = join(root, "config.json");
	mkdirSync(root, { recursive: true });
	writeFileSync(
		path,
		JSON.stringify({ searchPaths: ["."], workspacePath: root, memoryPath: join(root, "memory.json"), ...extra }),
	);
	return resolveConfig({ flags: { config: path }, cwd: root, env: {} });
}

describe("privacy config", () => {
	it("stays undefined, and masking keeps its defaults, when the key is absent", () => {
		const config = resolveFrom({});
		expect(config.privacy).toBeUndefined();
		expect(secretRedactionEnabled({}, "default")).toBe(false);
		expect(secretRedactionEnabled({}, "mcp")).toBe(true);
	});

	it("turns masking on for the CLI surface from the file", () => {
		const config = resolveFrom({ privacy: { redactSecrets: true } });
		expect(config.privacy).toEqual({ redactSecrets: true });
		expect(secretRedactionEnabled({}, "default")).toBe(true);
		expect(secretRedactionEnabled({}, "mcp")).toBe(true);
	});

	it("lets the user turn masking off for the MCP server", () => {
		resolveFrom({ privacy: { redactSecretsMcp: false } });
		expect(secretRedactionEnabled({}, "mcp")).toBe(false);
		expect(secretRedactionEnabled({}, "default")).toBe(false);
	});

	it("drops a setting that is removed from the file when the config is resolved again", () => {
		resolveFrom({ privacy: { redactSecrets: true, redactSecretsMcp: false } });
		resolveFrom({});
		expect(secretRedactionEnabled({}, "default")).toBe(false);
		expect(secretRedactionEnabled({}, "mcp")).toBe(true);
	});

	it("rejects anything but an object of two booleans", () => {
		expect(() => normalizePrivacyConfig(true)).toThrow(ConfigError);
		expect(() => normalizePrivacyConfig([])).toThrow(/must be an object/);
		expect(() => normalizePrivacyConfig({ redactSecrets: "yes" })).toThrow(
			/privacy.redactSecrets must be true or false/,
		);
		expect(() => normalizePrivacyConfig({ redact: true })).toThrow(/privacy.redact is not a recognized field/);
		expect(() => resolveFrom({ privacy: { redactSecretsMcp: 1 } })).toThrow(ConfigError);
		expect(normalizePrivacyConfig({})).toEqual({});
	});
});
