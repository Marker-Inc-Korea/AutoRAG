import { afterEach, describe, expect, it } from "vitest";
import {
	configureSecretRedaction,
	DEFAULT_REDACT_SECRETS,
	DEFAULT_REDACT_SECRETS_MCP,
	enabledPiiRules,
	PII_RULE_IDS,
	redact,
	redactionEnabled,
	secretRedactionEnabled,
	setSecretRedactionSurface,
	unknownPiiEnvRules,
	withRedactionTally,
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

describe("redaction findings tally", () => {
	it("counts by rule id inside its own scope, never the values", () => {
		configureSecretRedaction({ pii: true });
		const tally: Record<string, number> = {};
		withRedactionTally(tally, () => {
			redact("850314-1036308 and 010-2246-6025", {}, "default");
			redact("791102-2983769", {}, "default");
			redact("nothing to mask here", {}, "default");
		});
		redact("010-2246-6025", {}, "default");
		expect(tally).toEqual({ "kr-rrn": 2, "kr-phone": 1 });
		expect(JSON.stringify(tally)).not.toContain("850314");
	});

	it("keeps two overlapping searches apart", async () => {
		configureSecretRedaction({ pii: true });
		const first: Record<string, number> = {};
		const second: Record<string, number> = {};
		let releaseFirst = (): void => {};
		const gate = new Promise<void>((resolve) => {
			releaseFirst = resolve;
		});
		const a = withRedactionTally(first, async () => {
			redact("kim.minsu@example.com", {}, "default");
			await gate;
			redact("lee@example.com", {}, "default");
		});
		const b = withRedactionTally(second, async () => {
			redact("010-2246-6025", {}, "default");
			releaseFirst();
		});
		await Promise.all([a, b]);
		expect(first).toEqual({ email: 2 });
		expect(second).toEqual({ "kr-phone": 1 });
	});

	it("stays empty while masking is off", () => {
		const tally: Record<string, number> = {};
		withRedactionTally(tally, () => redact("850314-1036308", {}, "default"));
		expect(tally).toEqual({});
	});
});

describe("PII redaction switch", () => {
	const text = "850314-1036308 010-2246-6025 kim.minsu@example.com";

	it("is off by default on every surface", () => {
		expect(enabledPiiRules({})).toEqual([]);
		expect(redactionEnabled({}, "default")).toBe(false);
		expect(redact(text, {}, "default")).toBe(text);
		expect(redact(text, {}, "mcp")).toBe(text);
	});

	it("turns every rule on with true and only the listed rules with a list", () => {
		configureSecretRedaction({ pii: true });
		expect(enabledPiiRules({})).toEqual(PII_RULE_IDS);
		expect(redact(text, {}, "default")).toBe("[REDACTED:kr-rrn] [REDACTED:kr-phone] [REDACTED:email]");
		configureSecretRedaction({ pii: ["email", "kr-rrn"] });
		expect(enabledPiiRules({})).toEqual(["kr-rrn", "email"]);
		expect(redact(text, {}, "default")).toBe("[REDACTED:kr-rrn] 010-2246-6025 [REDACTED:email]");
		configureSecretRedaction({ pii: [] });
		expect(redactionEnabled({}, "default")).toBe(false);
	});

	it("is independent of the secret switch on both surfaces", () => {
		configureSecretRedaction({ redact: true });
		expect(redact(text, {}, "default")).toBe(text);
		configureSecretRedaction({ redact: false, redactMcp: false, pii: ["kr-phone"] });
		expect(secretRedactionEnabled({}, "mcp")).toBe(false);
		expect(redactionEnabled({}, "mcp")).toBe(true);
		expect(redact(text, {}, "mcp")).toBe("850314-1036308 [REDACTED:kr-phone] kim.minsu@example.com");
	});

	it("lets AUTORAG_REDACT_PII override the config in both directions", () => {
		configureSecretRedaction({ pii: ["email"] });
		expect(enabledPiiRules({ AUTORAG_REDACT_PII: "1" })).toEqual(PII_RULE_IDS);
		expect(enabledPiiRules({ AUTORAG_REDACT_PII: " OFF " })).toEqual([]);
		expect(enabledPiiRules({ AUTORAG_REDACT_PII: "kr-phone, kr-rrn" })).toEqual(["kr-rrn", "kr-phone"]);
		expect(enabledPiiRules({ AUTORAG_REDACT_PII: "kr-phone,passport" })).toEqual(PII_RULE_IDS);
		expect(unknownPiiEnvRules({ AUTORAG_REDACT_PII: "kr-phone,passport" })).toEqual(["passport"]);
		expect(unknownPiiEnvRules({ AUTORAG_REDACT_PII: "on" })).toEqual([]);
		expect(enabledPiiRules({ AUTORAG_REDACT_PII: "" })).toEqual(["email"]);
	});
});
