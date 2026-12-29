import { visibleWidth } from "@earendil-works/pi-tui";
import { describe, expect, it } from "vitest";
import { createFooter, type FooterModel, renderFooter } from "../../src/tui/footer.ts";
import type { Paint } from "../../src/tui/style.ts";

const paint = {
	fg: (_token: string, text: string) => text,
	bg: (_token: string, text: string) => text,
	bold: (text: string) => text,
} as Paint;
const tagged = { ...paint, fg: (token: string, text: string) => `<${token}>${text}</>` } as Paint;

const healthy: FooterModel = {
	mode: "auto",
	permission: "readonly",
	index: { tone: "success", glyph: "●", text: "4 files · 2m ago" },
	embeddingsDown: false,
	model: "qwen/qwen3.7-flash",
	contextPercent: 12.4,
	foreignStatuses: 0,
};
const troubled: FooterModel = {
	...healthy,
	mode: "organize",
	permission: "full",
	index: { tone: "error", glyph: "✗", text: "failed", action: "/refresh" },
	embeddingsDown: true,
	foreignStatuses: 3,
};

describe("renderFooter", () => {
	it("fits one row at every width", () => {
		for (const model of [
			healthy,
			troubled,
			{ ...healthy, model: "한국어-모델-이름이-아주-긴-경우", foreignStatuses: 12 },
		]) {
			for (const width of [1, 20, 40, 60, 110]) {
				const row = renderFooter(model, width, paint);
				expect(row).not.toContain("\n");
				expect(visibleWidth(row)).toBeLessThanOrEqual(width);
			}
		}
	});

	it("drops context, the healthy index, access and the model in that order", () => {
		const parts = { context: "12%", index: "4 files", access: "read-only", model: "qwen3.7-flash" };
		const seen: string[] = [];
		for (let width = 110; width >= 14; width -= 1) {
			const row = renderFooter(healthy, width, paint);
			expect(row).toContain("auto");
			for (const [name, text] of Object.entries(parts))
				if (!row.includes(text) && !seen.includes(name)) seen.push(name);
		}
		expect(seen).toEqual(["context", "index", "access", "model"]);
	});

	it("shows the model id without its vendor and the index without its age", () => {
		const row = renderFooter(healthy, 110, paint);
		expect(row).not.toContain("qwen/");
		expect(row).not.toContain("2m");
	});

	it("keeps mode, full access and problems at forty columns", () => {
		const full = renderFooter({ ...troubled, embeddingsDown: false }, 40, paint);
		for (const token of ["organize", "full access", "✗"]) expect(full).toContain(token);
		const all = renderFooter(troubled, 40, paint);
		for (const token of ["organize", "full access", "✗", "emb"]) expect(all).toContain(token);
		const busy = renderFooter(
			{ ...healthy, mode: "extra", index: { tone: "accent", glyph: "◐", text: "indexing 120/400" } },
			40,
			paint,
		);
		for (const token of ["extra", "◐"]) expect(busy).toContain(token);
	});

	it("colours full access as a warning and counts foreign statuses", () => {
		expect(renderFooter(troubled, 110, tagged)).toContain("<warning>full access</>");
		expect(renderFooter(troubled, 110, paint)).toContain("+3");
		expect(renderFooter(healthy, 110, paint)).not.toContain("+");
	});

	it("reports embeddings only when they are down", () => {
		expect(renderFooter(healthy, 110, paint)).not.toContain("embeddings");
		expect(renderFooter({ ...healthy, embeddingsDown: true }, 110, paint)).toContain("embeddings");
	});

	it("lets no line break or foreign escape code through", () => {
		const row = renderFooter(
			{
				...healthy,
				model: "a\nb\x1b[31mred\x1b]8;;file:///x\x07link\x1b]8;;\x07",
				index: { tone: "error", glyph: "✗", text: "bad\r\n\x1b[2Jnews", action: "/re\x1b[0mfresh" },
			},
			110,
			paint,
		);
		expect(row).not.toMatch(/[\p{Cc}]/u);
		expect(row).not.toContain("[31m");
	});

	it("reads the model again on every render", () => {
		let model = healthy;
		const footer = createFooter(
			() => model,
			() => paint,
		);
		expect(footer.render(110)).toHaveLength(1);
		model = troubled;
		expect(footer.render(110)[0]).toContain("full access");
	});
});
