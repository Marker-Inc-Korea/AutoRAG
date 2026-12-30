import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
	DEFAULT_VISUAL_VLM_MODEL_REF,
	resolveVisualParseSyncOptions,
	type VisualParseAgentOptions,
} from "../../src/agent/visual-parse-runtime.ts";
import { buildStoreEntry, mapServerModels } from "../../src/cloud/models.ts";
import type { PageRenderer } from "../../src/parser/page-render.ts";
import type { VisualPageGate } from "../../src/parser/visual-gate.ts";

const LOGIN_TOKEN = "dz_login_token_0123456789";

let root: string;
let agentDir: string;

const gate: VisualPageGate = {
	fingerprint: "gate:v1",
	judge: async () => ({ route: "plain", visuallyRich: false, probability: 0, model: "m", backend: "b" }),
};
const renderer: PageRenderer = { fingerprint: "r:v1", supports: () => false, renderPages: async () => [] };

function catalogEntry(id: string, input: Array<"text" | "image">) {
	return {
		id,
		name: id,
		context_window: 100_000,
		max_output_tokens: 4_096,
		input_modalities: input,
		reasoning: false,
		pricing: { input: 1, output: 2, cache_read: 0, cache_write: 0 },
	};
}

/** Seed what `/login` leaves behind: the Dazzi credential and the persisted catalog snapshot. */
function signInWithCatalog(entries: ReturnType<typeof catalogEntry>[]): void {
	writeFileSync(
		join(agentDir, "auth.json"),
		JSON.stringify({ dazzi: { type: "oauth", access: LOGIN_TOKEN, refresh: "", expires: Number.MAX_SAFE_INTEGER } }),
	);
	const models = mapServerModels({ object: "list", data: entries });
	writeFileSync(
		join(agentDir, "models-store.json"),
		JSON.stringify({ dazzi: buildStoreEntry(models, "dazzi", "https://api.dazziapp.com/v1") }),
	);
}

function resolve(visualParse: VisualParseAgentOptions) {
	return resolveVisualParseSyncOptions({
		visualParse: { gate, renderer, ...visualParse },
		workspaceRoot: root,
		languages: ["en"],
		agentDir,
		env: {},
	});
}

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-visual-runtime-"));
	agentDir = join(root, "agent");
	mkdirSync(agentDir, { recursive: true });
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

describe("visualParse VLM model resolution", () => {
	it("defaults to dazzi / default when a VLM extractor names no model", async () => {
		expect(DEFAULT_VISUAL_VLM_MODEL_REF).toEqual({ provider: "dazzi", id: "default" });
		signInWithCatalog([catalogEntry("default", ["text", "image"])]);
		const options = await resolve({ extractor: { kind: "vlm" } });
		expect(options?.vlmExtractor?.modelId).toBe("dazzi/default");
	});

	it("falls back to the first vision-capable Dazzi catalog model when an older snapshot lacks default", async () => {
		signInWithCatalog([
			catalogEntry("amazon/ergo-1.0-ultrafast", ["text"]),
			catalogEntry("deepseek/deepseek-v4.1-flash-eco", ["text", "image"]),
		]);
		const options = await resolve({ extractor: { kind: "vlm" } });
		expect(options?.vlmExtractor?.modelId).toBe("dazzi/deepseek/deepseek-v4.1-flash-eco");
	});

	it("defaults the OCR-by-VLM engine to the same model", async () => {
		signInWithCatalog([catalogEntry("default", ["text", "image"])]);
		const options = await resolve({ extractor: { kind: "ocr" }, ocr: { engine: "vlm" } });
		expect(options?.ocrExtractor?.modelId).toBe("dazzi/default");
	});

	it("names the Dazzi sign-in when the default model is used while signed out", async () => {
		await expect(resolve({ extractor: { kind: "vlm" } })).rejects.toThrow(/\/login/u);
	});

	it("rejects a catalog model that cannot read images, naming it", async () => {
		signInWithCatalog([catalogEntry("default", ["text"])]);
		await expect(resolve({ extractor: { kind: "vlm" } })).rejects.toThrow(/vision-capable.*default/su);
	});

	it("uses any other vision model named in the config, from the Dazzi catalog or a custom endpoint", async () => {
		signInWithCatalog([
			catalogEntry("default", ["text", "image"]),
			catalogEntry("anthropic/claude-haiku-5.5", ["text", "image"]),
		]);
		const fromCatalog = await resolve({
			extractor: { kind: "vlm", model: { provider: "dazzi", id: "anthropic/claude-haiku-5.5" } },
		});
		expect(fromCatalog?.vlmExtractor?.modelId).toBe("dazzi/anthropic/claude-haiku-5.5");

		const custom = await resolve({
			extractor: {
				kind: "vlm",
				model: {
					provider: "my-vllm",
					id: "qwen3-vl",
					baseUrl: "http://127.0.0.1:8000/v1",
					apiKeyEnv: "MY_VLLM_KEY",
					input: ["text", "image"],
				},
			},
		});
		expect(custom?.vlmExtractor?.modelId).toBe("my-vllm/qwen3-vl");
	});

	it("rejects an explicitly named model that is text-only", async () => {
		await expect(
			resolve({
				extractor: {
					kind: "vlm",
					model: { provider: "my-vllm", id: "text-only", baseUrl: "http://127.0.0.1:8000/v1", input: ["text"] },
				},
			}),
		).rejects.toThrow(/vision-capable/u);
	});
});
