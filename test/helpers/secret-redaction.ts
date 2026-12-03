import { afterEach, beforeEach } from "vitest";
import { configureSecretRedaction } from "../../src/privacy/index.ts";

/**
 * Masking is off by default (it is on only for the MCP server), so a test of what masking does turns it on.
 * Call at the top of a test file or describe block; the defaults come back after each test.
 */
export function useSecretRedaction(): void {
	beforeEach(() => configureSecretRedaction({ redactSecrets: true }));
	afterEach(() => configureSecretRedaction(undefined));
}
