import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
	buildAgentOptions,
	type CliConfig,
	ConfigError,
	normalizeVisualParseConfig,
	resolveConfig,
} from "../../src/cli/config.ts";

let root: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-config-visual-parse-"));
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

function baseConfig(visualParse?: CliConfig["visualParse"]): CliConfig {
	return {
		searchPaths: ["."],
		workspacePath: root,
		memoryPath: join(root, "memory.json"),
		minSync: { autoInstall: false },
		...(visualParse === undefined ? {} : { visualParse }),
	};
}

describe("visualParse CLI config", () => {
	it("normalizes a full VLM visualParse config including top-level threshold and concurrency", () => {
		const normalized = normalizeVisualParseConfig({
			enabled: true,
			threshold: 0.65,
			concurrency: 8,
			gateConcurrency: 12,
			ocrConcurrency: 2,
			fileConcurrency: 3,
			extractor: {
				kind: "vlm",
				model: { provider: "openrouter", id: "google/gemini-3.5-flash-lite", name: "Gemini 3.5 Flash Lite" },
				timeoutMs: 45_000,
			},
			maxPagesPerFile: 40,
			maxWidthPx: 1280,
		});
		expect(normalized).toEqual({
			enabled: true,
			threshold: 0.65,
			concurrency: 8,
			gateConcurrency: 12,
			ocrConcurrency: 2,
			fileConcurrency: 3,
			extractor: {
				kind: "vlm",
				model: { provider: "openrouter", id: "google/gemini-3.5-flash-lite", name: "Gemini 3.5 Flash Lite" },
				timeoutMs: 45_000,
			},
			maxPagesPerFile: 40,
			maxWidthPx: 1280,
		});
	});

	it("accepts a VLM extractor with no model (the runtime default applies) and still requires one for the OCR API", () => {
		expect(normalizeVisualParseConfig({ extractor: { kind: "vlm" } })).toEqual({ extractor: { kind: "vlm" } });
		expect(normalizeVisualParseConfig({ ocr: { engine: "vlm" } })).toEqual({ ocr: { engine: "vlm" } });
		expect(() => normalizeVisualParseConfig({ ocr: { engine: "api" } })).toThrow(ConfigError);
	});

	it("normalizes an OCR visualParse config without requiring a VLM model", () => {
		const normalized = normalizeVisualParseConfig({
			enabled: true,
			extractor: { kind: "ocr", languages: ["ko", "en"] },
		});
		expect(normalized).toEqual({
			enabled: true,
			extractor: { kind: "ocr", languages: ["ko", "en"] },
		});
	});

	it("normalizes independent visualParse.ocr settings (local engines, official remote OCR API, VLM OCR, and false)", () => {
		const officialApiOcr = normalizeVisualParseConfig({
			enabled: true,
			ocr: {
				engine: "api",
				model: { provider: "nvidia", id: "nvidia/nemotron-parse", name: "NVIDIA Nemotron Parse" },
			},
		});
		expect(officialApiOcr).toEqual({
			enabled: true,
			ocr: {
				engine: "api",
				model: { provider: "nvidia", id: "nvidia/nemotron-parse", name: "NVIDIA Nemotron Parse" },
			},
		});
		expect(() => normalizeVisualParseConfig({ enabled: true, ocr: { engine: "api" } })).toThrow(ConfigError);

		const remoteOcr = normalizeVisualParseConfig({
			enabled: true,
			extractor: {
				kind: "vlm",
				model: { provider: "openrouter", id: "google/gemini-3.5-flash-lite" },
			},
			ocr: {
				engine: "vlm",
				model: { provider: "openrouter", id: "qwen/qwen3-vl-8b-instruct", name: "Qwen3 VL 8B" },
			},
		});
		expect(remoteOcr).toEqual({
			enabled: true,
			extractor: {
				kind: "vlm",
				model: { provider: "openrouter", id: "google/gemini-3.5-flash-lite" },
			},
			ocr: {
				engine: "vlm",
				model: { provider: "openrouter", id: "qwen/qwen3-vl-8b-instruct", name: "Qwen3 VL 8B" },
			},
		});
		expect(normalizeVisualParseConfig({ enabled: true, ocr: { engine: "kordoc" } })).toEqual({
			enabled: true,
			ocr: { engine: "kordoc" },
		});
		expect(normalizeVisualParseConfig({ enabled: true, ocr: false })).toEqual({
			enabled: true,
			ocr: false,
		});
		expect(() => normalizeVisualParseConfig({ enabled: true, ocr: { engine: "magic" } })).toThrow(ConfigError);
	});

	it("accepts false and disabled objects", () => {
		expect(normalizeVisualParseConfig(false)).toBe(false);
		expect(normalizeVisualParseConfig({ enabled: false })).toEqual({ enabled: false });
	});

	it("rejects invalid thresholds and unknown extractor kinds", () => {
		expect(() => normalizeVisualParseConfig({ enabled: true, gate: { threshold: 1.5 } })).toThrow(ConfigError);
		expect(() => normalizeVisualParseConfig({ enabled: true, gate: { threshold: 0 } })).toThrow(ConfigError);
		expect(() => normalizeVisualParseConfig({ enabled: true, extractor: { kind: "magic" } })).toThrow(ConfigError);
		expect(() => normalizeVisualParseConfig({ enabled: true, maxPagesPerFile: 0 })).toThrow(ConfigError);
	});

	it("keeps embeddedImages as an opt-in boolean and forwards it through buildAgentOptions", () => {
		expect(normalizeVisualParseConfig({ embeddedImages: true })).toEqual({ embeddedImages: true });
		expect(normalizeVisualParseConfig({ embeddedImages: false })).toEqual({ embeddedImages: false });
		expect(normalizeVisualParseConfig({ enabled: true })).toEqual({ enabled: true });
		expect(() => normalizeVisualParseConfig({ embeddedImages: "true" })).toThrow(ConfigError);
		expect(() => normalizeVisualParseConfig({ embeddedImages: 1 })).toThrow(ConfigError);
		expect(buildAgentOptions(baseConfig({ embeddedImages: true })).visualParse).toMatchObject({
			embeddedImages: true,
		});
		expect(buildAgentOptions(baseConfig({ embeddedImages: false })).visualParse).toMatchObject({
			embeddedImages: false,
		});
		expect(buildAgentOptions(baseConfig({ enabled: true })).visualParse).not.toHaveProperty("embeddedImages");
	});

	it("resolves visualParse from config.json and forwards it through buildAgentOptions", () => {
		const configPath = join(root, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [root],
				workspacePath: root,
				memoryPath: join(root, "memory.json"),
				visualParse: {
					enabled: true,
					gate: { backend: "openrouter", model: "typesafe/jev-1.14", threshold: 0.6 },
					extractor: {
						kind: "vlm",
						model: { provider: "openrouter", id: "google/gemini-3.5-flash-lite" },
					},
				},
			}),
		);
		const resolved = resolveConfig({ flags: { config: configPath } });
		expect(resolved.visualParse).toMatchObject({
			enabled: true,
			gate: { backend: "openrouter", model: "typesafe/jev-1.14", threshold: 0.6 },
			extractor: {
				kind: "vlm",
				model: { provider: "openrouter", id: "google/gemini-3.5-flash-lite" },
			},
		});
		const opts = buildAgentOptions(resolved);
		expect(opts.visualParse).toMatchObject({
			enabled: true,
			gate: { backend: "openrouter", model: "typesafe/jev-1.14", threshold: 0.6 },
		});
		expect(buildAgentOptions(baseConfig(false)).visualParse).toBe(false);
	});
});
