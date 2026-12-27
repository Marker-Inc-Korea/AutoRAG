import { afterEach, describe, expect, it } from "vitest";
import {
	configureSecretRedaction,
	DEFAULT_PII_MODE,
	DEFAULT_REDACT_SECRETS,
	DEFAULT_REDACT_SECRETS_MCP,
	piiRedactionEnabled,
	resolvedPiiMode,
	secretRedactionEnabled,
	setSecretRedactionSurface,
} from "../../src/privacy/index.ts";

afterEach(() => {
	configureSecretRedaction(undefined);
	setSecretRedactionSurface("default");
});

describe("secret redaction switch", () => {
	it("is off by default and on for the MCP surface", () => {
		expect(DEFAULT_REDACT_SECRETS).toBe(false);
		expect(DEFAULT_REDACT_SECRETS_MCP).toBe(true);
		expect(secretRedactionEnabled({}, "default")).toBe(false);
		expect(secretRedactionEnabled({}, "mcp")).toBe(true);
		expect(secretRedactionEnabled({})).toBe(false);
	});

	it("follows the surface the process runs as", () => {
		setSecretRedactionSurface("mcp");
		expect(secretRedactionEnabled({})).toBe(true);
		setSecretRedactionSurface("default");
		expect(secretRedactionEnabled({})).toBe(false);
	});

	it("takes each surface's own config key, and the keys do not leak into each other", () => {
		configureSecretRedaction({ redact: true });
		expect(secretRedactionEnabled({}, "default")).toBe(true);
		expect(secretRedactionEnabled({}, "mcp")).toBe(true);
		configureSecretRedaction({ redactMcp: false });
		expect(secretRedactionEnabled({}, "default")).toBe(false);
		expect(secretRedactionEnabled({}, "mcp")).toBe(false);
		configureSecretRedaction({ redact: true, redactMcp: false });
		expect(secretRedactionEnabled({}, "default")).toBe(true);
		expect(secretRedactionEnabled({}, "mcp")).toBe(false);
	});

	it("restores the defaults when the config no longer sets anything", () => {
		configureSecretRedaction({ redact: true, redactMcp: false });
		configureSecretRedaction(undefined);
		expect(secretRedactionEnabled({}, "default")).toBe(false);
		expect(secretRedactionEnabled({}, "mcp")).toBe(true);
	});

	it("lets AUTORAG_REDACT_SECRETS override the config in both directions", () => {
		configureSecretRedaction({ redact: false, redactMcp: true });
		for (const on of ["1", "true", "on", " ON "]) {
			expect(secretRedactionEnabled({ AUTORAG_REDACT_SECRETS: on }, "default"), on).toBe(true);
		}
		for (const off of ["0", "false", "off", "OFF"]) {
			expect(secretRedactionEnabled({ AUTORAG_REDACT_SECRETS: off }, "mcp"), off).toBe(false);
		}
		// An unrecognised value is not an override.
		expect(secretRedactionEnabled({ AUTORAG_REDACT_SECRETS: "maybe" }, "default")).toBe(false);
		expect(secretRedactionEnabled({ AUTORAG_REDACT_SECRETS: "maybe" }, "mcp")).toBe(true);
	});
});

describe("three-tier PII redaction mode", () => {
	it("defaults to remote-only (local false, remote true)", () => {
		expect(DEFAULT_PII_MODE).toBe("remote");
		expect(resolvedPiiMode({})).toBe("remote");
		expect(piiRedactionEnabled({}, "local")).toBe(false);
		expect(piiRedactionEnabled({}, "remote")).toBe(true);
	});

	it("supports off (allow all), remote (remote only), and all (local + remote) from config", () => {
		configureSecretRedaction({ piiMode: "off" });
		expect(resolvedPiiMode({})).toBe("off");
		expect(piiRedactionEnabled({}, "local")).toBe(false);
		expect(piiRedactionEnabled({}, "remote")).toBe(false);

		configureSecretRedaction({ piiMode: "remote" });
		expect(resolvedPiiMode({})).toBe("remote");
		expect(piiRedactionEnabled({}, "local")).toBe(false);
		expect(piiRedactionEnabled({}, "remote")).toBe(true);

		configureSecretRedaction({ piiMode: "all" });
		expect(resolvedPiiMode({})).toBe("all");
		expect(piiRedactionEnabled({}, "local")).toBe(true);
		expect(piiRedactionEnabled({}, "remote")).toBe(true);

		configureSecretRedaction(undefined);
		expect(resolvedPiiMode({})).toBe("remote");
	});

	it("lets AUTORAG_PII_MODE override config in every direction and ignores invalid values", () => {
		configureSecretRedaction({ piiMode: "remote" });
		expect(piiRedactionEnabled({ AUTORAG_PII_MODE: "all" }, "local")).toBe(true);
		expect(piiRedactionEnabled({ AUTORAG_PII_MODE: "ALL" }, "remote")).toBe(true);
		expect(piiRedactionEnabled({ AUTORAG_PII_MODE: "off" }, "remote")).toBe(false);
		expect(piiRedactionEnabled({ AUTORAG_PII_MODE: " off " }, "local")).toBe(false);
		expect(piiRedactionEnabled({ AUTORAG_PII_MODE: "invalid" }, "local")).toBe(false);
		expect(piiRedactionEnabled({ AUTORAG_PII_MODE: "invalid" }, "remote")).toBe(true);
	});
});
