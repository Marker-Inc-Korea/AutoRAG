import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { ConfigError, normalizePrivacyConfig, resolveConfig } from "../../src/cli/config.ts";
import { configureSecretRedaction, enabledPiiRules, secretRedactionEnabled } from "../../src/privacy/index.ts";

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
		const config = resolveFrom({ privacy: { redact: true } });
		expect(config.privacy).toEqual({ redact: true });
		expect(secretRedactionEnabled({}, "default")).toBe(true);
		expect(secretRedactionEnabled({}, "mcp")).toBe(true);
	});

	it("lets the user turn masking off for the MCP server", () => {
		resolveFrom({ privacy: { redactMcp: false } });
		expect(secretRedactionEnabled({}, "mcp")).toBe(false);
		expect(secretRedactionEnabled({}, "default")).toBe(false);
	});

	it("drops a setting that is removed from the file when the config is resolved again", () => {
		resolveFrom({ privacy: { redact: true, redactMcp: false } });
		resolveFrom({});
		expect(secretRedactionEnabled({}, "default")).toBe(false);
		expect(secretRedactionEnabled({}, "mcp")).toBe(true);
	});

	it("rejects anything but an object of two booleans", () => {
		expect(() => normalizePrivacyConfig(true)).toThrow(ConfigError);
		expect(() => normalizePrivacyConfig([])).toThrow(/must be an object/);
		expect(() => normalizePrivacyConfig({ redact: "yes" })).toThrow(/privacy.redact must be true or false/);
		expect(() => normalizePrivacyConfig({ redactSecrets: true })).toThrow(
			/privacy.redactSecrets is not a recognized field/,
		);
		expect(() => resolveFrom({ privacy: { redactMcp: 1 } })).toThrow(ConfigError);
		expect(normalizePrivacyConfig({})).toEqual({});
	});

	it("keeps PII masking off unless privacy.pii is set, and accepts true or a list of rule ids", () => {
		resolveFrom({ privacy: { redact: true } });
		expect(enabledPiiRules({})).toEqual([]);
		expect(resolveFrom({ privacy: { pii: true } }).privacy).toEqual({ pii: true });
		expect(enabledPiiRules({})).toEqual(["kr-rrn", "kr-bizno", "kr-phone", "email"]);
		expect(secretRedactionEnabled({}, "default")).toBe(false);
		resolveFrom({ privacy: { pii: ["kr-phone"] } });
		expect(enabledPiiRules({})).toEqual(["kr-phone"]);
		resolveFrom({});
		expect(enabledPiiRules({})).toEqual([]);
	});

	it("rejects an AUTORAG_REDACT_PII list with an unknown rule id instead of falling back", () => {
		resolveFrom({});
		const resolve = (value: string) =>
			resolveConfig({ flags: { config: join(root, "config.json") }, cwd: root, env: { AUTORAG_REDACT_PII: value } });
		expect(() => resolve("kr-rrn,emali")).toThrow(ConfigError);
		expect(() => resolve("kr-rrn,emali")).toThrow(/unknown rule "emali"/);
		expect(resolve("kr-rrn,email").privacy).toBeUndefined();
		expect(resolve("off").privacy).toBeUndefined();
	});

	it("rejects a privacy.pii that is not a boolean or a list of known rule ids", () => {
		expect(() => normalizePrivacyConfig({ pii: "kr-rrn" })).toThrow(ConfigError);
		expect(() => normalizePrivacyConfig({ pii: ["kr-rrn", "passport"] })).toThrow(/unknown rule "passport"/);
		expect(() => resolveFrom({ privacy: { pii: [1] } })).toThrow(ConfigError);
	});
});
