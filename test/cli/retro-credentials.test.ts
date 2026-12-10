import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Api, Model } from "@earendil-works/pi-ai";
import { fauxAssistantMessage } from "@earendil-works/pi-ai";
import { registerFauxProvider } from "@earendil-works/pi-ai/compat";
import { ModelRuntime } from "@earendil-works/pi-coding-agent";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
	createModelRetroCompleter,
	missingRetroCredentialMessage,
	RetroCredentialError,
	retroModelTarget,
} from "../../src/cli/commands/retro.ts";
import { type CliConfig, resolveAgentModelDetailed } from "../../src/cli/config.ts";

let root: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-retro-credentials-"));
	vi.stubEnv("OPENAI_API_KEY", "");
});

afterEach(() => {
	vi.unstubAllEnvs();
	vi.restoreAllMocks();
	rmSync(root, { recursive: true, force: true });
});

function config(): CliConfig {
	return {
		searchPaths: ["."],
		workspacePath: root,
		memoryPath: join(root, "memory.json"),
		minSync: { autoInstall: false },
		model: { provider: "openai", id: "gpt-6-luna" },
	};
}

async function runtime(): Promise<ModelRuntime> {
	return ModelRuntime.create({
		authPath: join(root, "auth.json"),
		modelsPath: join(root, "models.json"),
		allowModelNetwork: false,
	});
}

describe("retro model credentials", () => {
	it("keeps the stored credential error and refuses to build a completer without a credential", async () => {
		const pi = await runtime();
		const storedError = `token refresh failed: HTTP 401 reading ${join(root, "auth.json")}`;
		vi.spyOn(pi, "getAuth").mockRejectedValue(new Error(storedError));

		const resolved = await resolveAgentModelDetailed(config(), { runtime: pi, agentDir: root, env: {} });

		expect(resolved.role.auth).toEqual({ present: false, source: "none", envName: "OPENAI_API_KEY" });
		expect(resolved.storedAuthError).toBe(storedError);
		expect(() => retroModelTarget(resolved)).toThrow(RetroCredentialError);
		const message = missingRetroCredentialMessage(resolved, join(root, "auth.json"));
		expect(message).toContain(storedError);
		expect(message).toContain("OPENAI_API_KEY");
		expect(message).toContain(join(root, "auth.json"));
		expect(message).toContain("--evidence-only");
	});

	it("forwards headers-only stored auth to the retro target", async () => {
		const pi = await runtime();
		const headers = { authorization: "Bearer stored-token" };
		vi.spyOn(pi, "getAuth").mockResolvedValue({ auth: { headers } } as Awaited<ReturnType<ModelRuntime["getAuth"]>>);

		const resolved = await resolveAgentModelDetailed(config(), { runtime: pi, agentDir: root, env: {} });
		const target = retroModelTarget(resolved);

		expect(resolved.role.auth.source).toBe("pi_auth");
		expect(target.apiKey).toBeUndefined();
		expect(target.headers).toEqual(headers);
	});

	it("sends the target headers with the summary request", async () => {
		const registration = registerFauxProvider({
			api: "faux-retro-headers",
			models: [{ id: "retro-model", contextWindow: 64_000, maxTokens: 1024 }],
		});
		let seenHeaders: unknown;
		registration.setResponses([
			(_context, options) => {
				seenHeaders = options?.headers;
				return fauxAssistantMessage('{"highlights": []}');
			},
		]);
		try {
			const headers = { authorization: "Bearer stored-token" };
			const complete = createModelRetroCompleter({ model: registration.getModel() as Model<Api>, headers });
			await complete("prompt");
			expect(seenHeaders).toEqual(headers);
		} finally {
			registration.unregister();
		}
	});
});
