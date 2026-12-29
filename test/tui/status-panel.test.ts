import { describe, expect, it } from "vitest";
import { type StatusModel, statusBody } from "../../src/tui/status-panel.ts";
import { overflowing, plain } from "./panel-harness.ts";

const model: StatusModel = {
	model: "openrouter/qwen3.7-flash",
	mode: "local",
	permission: "readonly",
	index: { tone: "success", glyph: "●", text: "4 files" },
	outOfDate: 3,
	embeddings: { backend: "daemon", alive: true },
	folders: [
		{ path: "/work/계약서 모음/아주 긴 폴더 이름", available: true },
		{ path: "/work/archive", available: false },
	],
	datasources: [
		{
			datasourceId: "kakao",
			name: "kakao",
			type: "chat",
			description: "",
			tags: [],
			capabilities: [],
			status: "active",
			sourceScopes: [],
		},
	],
	configPath: "/home/me/.autorag/config.json",
	workspacePath: "/work",
};
const text = (overrides: Partial<StatusModel> = {}) => statusBody({ ...model, ...overrides }, 96, plain).join("\n");

describe("statusBody", () => {
	it("stays within the width", () => {
		for (const width of [10, 20, 40, 56, 96]) expect(overflowing(statusBody(model, width, plain), width)).toEqual([]);
	});

	it("offers /login only without a model", () => {
		expect(text()).not.toContain("/login");
		expect(text({ model: undefined })).toContain("/login");
	});

	it("offers /refresh for files out of date and shows an index action", () => {
		expect(text()).toContain("/refresh");
		expect(text()).toMatch(/\b3\b/u);
		expect(text({ outOfDate: 0 })).not.toContain("/refresh");
		expect(
			text({ outOfDate: undefined, index: { tone: "error", glyph: "✗", text: "x", action: "/refresh" } }),
		).toContain("/refresh");
	});

	it("marks only missing folders", () => {
		const marked = statusBody(model, 96, plain).filter((row) => row.includes("○"));
		expect(marked).toHaveLength(1);
		expect(marked[0]).toContain("archive");
	});

	it("lets each slow value fail alone", () => {
		expect(text({ outOfDate: "unavailable" })).toContain("daemon");
		expect(text({ embeddings: "unavailable" })).toMatch(/\b3\b/u);
		expect(text({ embeddings: "checking", outOfDate: "checking" })).toContain("qwen3.7-flash");
	});

	it("shows the reason embeddings are down", () => {
		expect(text({ embeddings: { backend: "daemon", alive: false, detail: "E_CONN_REFUSED" } })).toContain(
			"E_CONN_REFUSED",
		);
	});
});
