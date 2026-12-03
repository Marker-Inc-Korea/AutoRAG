import { afterEach, describe, expect, it } from "vitest";
import {
	configureSecretRedaction,
	DEFAULT_REDACT_SECRETS,
	DEFAULT_REDACT_SECRETS_MCP,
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
		configureSecretRedaction({ redactSecrets: true });
		expect(secretRedactionEnabled({}, "default")).toBe(true);
		expect(secretRedactionEnabled({}, "mcp")).toBe(true);
		configureSecretRedaction({ redactSecretsMcp: false });
		expect(secretRedactionEnabled({}, "default")).toBe(false);
		expect(secretRedactionEnabled({}, "mcp")).toBe(false);
		configureSecretRedaction({ redactSecrets: true, redactSecretsMcp: false });
		expect(secretRedactionEnabled({}, "default")).toBe(true);
		expect(secretRedactionEnabled({}, "mcp")).toBe(false);
	});

	it("restores the defaults when the config no longer sets anything", () => {
		configureSecretRedaction({ redactSecrets: true, redactSecretsMcp: false });
		configureSecretRedaction(undefined);
		expect(secretRedactionEnabled({}, "default")).toBe(false);
		expect(secretRedactionEnabled({}, "mcp")).toBe(true);
	});

	it("lets AUTORAG_REDACT_SECRETS override the config in both directions", () => {
		configureSecretRedaction({ redactSecrets: false, redactSecretsMcp: true });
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
