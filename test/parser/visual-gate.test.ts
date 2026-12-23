import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ClassifierContext, ClassifierModel, ClassifierResult } from "@earendil-works/pi-ai";
import { describe, expect, it, onTestFinished, vi } from "vitest";
import {
	BIVIA_DEFAULT_MODEL,
	BIVIA_PROVIDER_ID,
	type DecisionModelRuntime,
} from "../../src/agent/decision-backends.ts";
import { DazziJevBackend, toNativeBody } from "../../src/cloud/jev-backend.ts";
import {
	createVisualPageGate,
	DEFAULT_VISUAL_GATE_THRESHOLD,
	isVisionDecisionModel,
	resolveVisualGateBackend,
	VISION_DECISION_PROVIDER_DEFAULT_MODELS,
} from "../../src/parser/visual-gate.ts";
import { useSecretRedaction } from "../helpers/secret-redaction.ts";

function fakeClassifierModel(
	provider: string,
	id: string,
	input: Array<"text" | "image"> = ["text", "image"],
): ClassifierModel<"typesafe-system-one"> {
	return {
		type: "classifier",
		id,
		name: id,
		api: "typesafe-system-one",
		provider,
		baseUrl: "https://example.invalid/v1",
		input,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 64000,
	};
}

useSecretRedaction();

describe("visual page 3-way decision gate (vlm / ocr / plain)", () => {
	const samplePng = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

	it("routes visually rich chart/diagram pages to 'vlm'", async () => {
		const classify = vi.fn(
			async (
				_model: ClassifierModel<"typesafe-system-one">,
				context: ClassifierContext,
			): Promise<ClassifierResult> => {
				expect(context.images).toHaveLength(1);
				expect(context.images?.[0]).toEqual({
					type: "image",
					mimeType: "image/png",
					data: Buffer.from(samplePng).toString("base64"),
				});
				expect(String(context.state)).toContain("Revenue Q1-Q4");
				expect(context.questions.parse_route?.type).toBe("choice");
				return {
					api: "typesafe-system-one",
					provider: BIVIA_PROVIDER_ID,
					model: BIVIA_DEFAULT_MODEL,
					stopReason: "stop",
					timestamp: Date.now(),
					answers: {
						parse_route: {
							type: "choice",
							choice: "vlm",
							probabilities: { vlm: 0.94, ocr: 0.04, plain: 0.02 },
							confidence: 0.94,
						},
					},
				};
			},
		);
		const runtime: DecisionModelRuntime = {
			getModelsOfType: () => [fakeClassifierModel(BIVIA_PROVIDER_ID, BIVIA_DEFAULT_MODEL)],
			classify,
		};

		const gate = createVisualPageGate({
			backend: BIVIA_PROVIDER_ID,
			model: BIVIA_DEFAULT_MODEL,
			runtime,
		});
		const verdict = await gate.judge({
			virtualPath: "/docs/report.pdf",
			page: 3,
			image: { data: samplePng, mimeType: "image/png" },
			extractedText: "Revenue Q1-Q4",
		});

		expect(verdict).toEqual({
			route: "vlm",
			visuallyRich: true,
			probability: 0.94,
			probabilities: { vlm: 0.94, ocr: 0.04, plain: 0.02 },
			model: BIVIA_DEFAULT_MODEL,
			backend: BIVIA_PROVIDER_ID,
		});
		expect(classify).toHaveBeenCalledTimes(1);
		expect(gate.fingerprint).toContain(BIVIA_PROVIDER_ID);
		expect(gate.fingerprint).toContain(BIVIA_DEFAULT_MODEL);
	});

	it("redacts secrets in the base-parser text before it reaches the decision model", async () => {
		const token = `ghp_${"a1B2c3D4e5F6g7H8i9J0kLmNoPqRsTuVwXyZ"}`;
		let state = "";
		const classify = vi.fn(async (_model: ClassifierModel<"typesafe-system-one">, context: ClassifierContext) => {
			state = String(context.state);
			return {
				api: "typesafe-system-one" as const,
				provider: BIVIA_PROVIDER_ID,
				model: BIVIA_DEFAULT_MODEL,
				stopReason: "stop" as const,
				timestamp: Date.now(),
				answers: {
					parse_route: {
						type: "choice" as const,
						choice: "plain",
						probabilities: { vlm: 0.1, ocr: 0.1, plain: 0.8 },
						confidence: 0.8,
					},
				},
			} satisfies ClassifierResult;
		});
		const runtime: DecisionModelRuntime = {
			getModelsOfType: () => [fakeClassifierModel(BIVIA_PROVIDER_ID, BIVIA_DEFAULT_MODEL)],
			classify,
		};
		const gate = createVisualPageGate({ backend: BIVIA_PROVIDER_ID, model: BIVIA_DEFAULT_MODEL, runtime });
		await gate.judge({
			virtualPath: "/docs/ops.pdf",
			page: 1,
			image: { data: samplePng, mimeType: "image/png" },
			extractedText: `GITHUB_TOKEN=${token}\nYour verification code is 482916\nRevenue Q1-Q4`,
		});
		expect(state).not.toContain(token);
		expect(state).not.toContain("482916");
		expect(state).toContain("[REDACTED:");
		expect(state).toContain("Revenue Q1-Q4");
	});

	it("routes scanned/handwritten/missing-text pages to 'ocr'", async () => {
		const runtime: DecisionModelRuntime = {
			getModelsOfType: () => [fakeClassifierModel("openrouter", "typesafe/jev-1.13")],
			classify: async () => ({
				api: "typesafe-system-one",
				provider: "openrouter",
				model: "typesafe/jev-1.13",
				stopReason: "stop",
				timestamp: Date.now(),
				answers: {
					parse_route: {
						type: "choice",
						choice: "ocr",
						probabilities: { vlm: 0.02, ocr: 0.96, plain: 0.02 },
						confidence: 0.96,
					},
				},
			}),
		};

		const gate = createVisualPageGate({
			backend: "openrouter",
			model: "typesafe/jev-1.13",
			runtime,
		});
		const verdict = await gate.judge({
			virtualPath: "/docs/scan.pdf",
			page: 1,
			image: { data: samplePng, mimeType: "image/png" },
			extractedText: "",
		});

		expect(verdict.route).toBe("ocr");
		expect(verdict.visuallyRich).toBe(true);
		expect(verdict.probability).toBe(0.96);
	});

	it("routes ordinary prose or decorative-only pages to 'plain'", async () => {
		const runtime: DecisionModelRuntime = {
			getModelsOfType: () => [fakeClassifierModel("openrouter", "typesafe/jev-1.13")],
			classify: async () => ({
				api: "typesafe-system-one",
				provider: "openrouter",
				model: "typesafe/jev-1.13",
				stopReason: "stop",
				timestamp: Date.now(),
				answers: {
					parse_route: {
						type: "choice",
						choice: "plain",
						probabilities: { vlm: 0.01, ocr: 0.06, plain: 0.93 },
						confidence: 0.93,
					},
				},
			}),
		};

		const gate = createVisualPageGate({
			backend: "openrouter",
			model: "typesafe/jev-1.13",
			threshold: 0.6,
			runtime,
		});
		const verdict = await gate.judge({
			virtualPath: "/docs/contract.pdf",
			page: 1,
			image: { data: samplePng, mimeType: "image/png" },
			extractedText: "Standard agreement clauses.",
		});

		expect(verdict.route).toBe("plain");
		expect(verdict.visuallyRich).toBe(false);
		expect(verdict.probability).toBe(0.93);
	});

	it("rejects a text-only classifier model loudly instead of silently dropping the image", async () => {
		const runtime: DecisionModelRuntime = {
			getModelsOfType: () => [fakeClassifierModel("openrouter", "upstage/solar-decide", ["text"])],
			classify: vi.fn(),
		};

		const gate = createVisualPageGate({
			backend: "openrouter",
			model: "upstage/solar-decide",
			runtime,
		});

		await expect(
			gate.judge({
				virtualPath: "/docs/chart.pdf",
				page: 1,
				image: { data: samplePng, mimeType: "image/png" },
			}),
		).rejects.toThrow(/image|vision/i);
	});

	it("sends multimodal image_url state with 3-way choice question when using the hosted dazzi backend", async () => {
		let capturedBody: Record<string, unknown> | undefined;
		const fetchImpl = vi.fn(async (_url: string | URL | Request, init?: RequestInit) => {
			capturedBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
			return new Response(
				JSON.stringify({
					model: "jev-1.13",
					answers: {
						parse_route: {
							type: "choice",
							choice: "vlm",
							probabilities: { vlm: 0.91, ocr: 0.05, plain: 0.04 },
							confidence: 0.91,
						},
					},
					usage: { input_tokens: 400, output_tokens: 10 },
				}),
				{ status: 200, headers: { "Content-Type": "application/json" } },
			);
		}) as unknown as typeof fetch;

		const gate = createVisualPageGate({
			backend: "dazzi",
			model: "jev-1.13",
			dazzi: { apiKey: "tok_test", baseUrl: "https://api.dazziapp.com", fetchImpl },
		});
		const verdict = await gate.judge({
			virtualPath: "/docs/deck.pdf",
			page: 2,
			image: { data: samplePng, mimeType: "image/png" },
			extractedText: "Quarterly metrics",
		});

		expect(verdict.route).toBe("vlm");
		expect(verdict.visuallyRich).toBe(true);
		expect(verdict.probability).toBe(0.91);
		expect(Array.isArray(capturedBody?.state)).toBe(true);
		const parts = capturedBody?.state as unknown[];
		expect(parts[0]).toEqual({
			type: "image_url",
			image_url: { url: `data:image/png;base64,${Buffer.from(samplePng).toString("base64")}` },
		});
		expect(typeof parts[1]).toBe("string");
	});

	it("preserves multimodal image_url state arrays in DazziJevBackend and toNativeBody", () => {
		const multimodalState = [
			{ type: "image_url", image_url: { url: "data:image/png;base64,iVBORw0KGgo=" } },
			"Extracted text",
		];
		const body = toNativeBody(
			multimodalState as unknown as string,
			[{ id: "q", type: "choice", question: "route?", options: ["vlm", "ocr", "plain"] }],
			"jev-1.13",
		);
		expect(body.state).toEqual(multimodalState);
		expect(DazziJevBackend).toBeDefined();
	});

	it("resolves vision decision backend defaults keeping Jev as default while supporting bivia, openrouter, openai, typesafe, cloudflare, and dazzi", () => {
		expect(DEFAULT_VISUAL_GATE_THRESHOLD).toBe(0.6);
		expect(VISION_DECISION_PROVIDER_DEFAULT_MODELS[BIVIA_PROVIDER_ID]).toBe(BIVIA_DEFAULT_MODEL);
		expect(VISION_DECISION_PROVIDER_DEFAULT_MODELS.openrouter).toBe("typesafe/jev-1.13");
		expect(VISION_DECISION_PROVIDER_DEFAULT_MODELS.dazzi).toBe("~typesafe/jev-latest");
		expect(isVisionDecisionModel(fakeClassifierModel("bivia", "dec-1", ["text", "image"]))).toBe(true);
		expect(isVisionDecisionModel(fakeClassifierModel("opencode", "jev-1.13", ["text"]))).toBe(false);

		// pi-ai falls back to process.env for a key the given env lacks, and a Dazzi login is read from the
		// agent dir: blank the developer's own keys and point at an empty agent dir.
		for (const name of [
			"OPENROUTER_API_KEY",
			"OPENAI_API_KEY",
			"TYPESAFE_API_KEY",
			"CLOUDFLARE_API_KEY",
			"BIVIA_API_KEY",
		])
			vi.stubEnv(name, "");
		const agentDir = mkdtempSync(join(tmpdir(), "autorag-visual-gate-agent-"));
		onTestFinished(() => {
			vi.unstubAllEnvs();
			rmSync(agentDir, { recursive: true, force: true });
		});

		const defaultJev = resolveVisualGateBackend({
			agentDir,
			env: { OPENROUTER_API_KEY: "or-key", BIVIA_API_KEY: "test-bivia-key" },
		});
		expect(defaultJev).toEqual({ backend: "openrouter", model: "typesafe/jev-1.13" });

		const biviaOnly = resolveVisualGateBackend({
			agentDir,
			env: { BIVIA_API_KEY: "test-bivia-key" },
		});
		expect(biviaOnly).toEqual({ backend: "bivia", model: "dec-1" });

		const inherited = resolveVisualGateBackend({
			inheritedJev: { backend: "openrouter", model: "typesafe/jev-1.14" },
			env: { OPENROUTER_API_KEY: "or-key" },
		});
		expect(inherited).toEqual({ backend: "openrouter", model: "typesafe/jev-1.14" });
	});
});
