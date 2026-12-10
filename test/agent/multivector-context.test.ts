import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
	collectMultiVectorVisualEvidence,
	withMultiVectorVisualEvidence,
} from "../../src/agent/multivector-context.ts";
import type { RetrievalResult } from "../../src/retrieval/types.ts";

let root: string;
beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-multivector-images-"));
	writeFileSync(
		join(root, "page.png"),
		Buffer.from(
			"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl6aQAAAABJRU5ErkJggg==",
			"base64",
		),
	);
});
afterEach(() => rmSync(root, { recursive: true, force: true }));
function result(image = join(root, "page.png")): RetrievalResult {
	return {
		id: "p2",
		source: join(root, "paper.pdf"),
		content: "",
		score: 1,
		metadata: { method: "multivector", pageStart: 2, pageEnd: 2, image_path: image },
	};
}

describe("opt-in multi-vector visual context", () => {
	it("attaches bounded real image bytes and an evidence id without mutating transcript messages", () => {
		const parts = collectMultiVectorVisualEvidence([result()], {
			enabled: true,
			roots: [root],
			maxImages: 3,
			idFor: () => "e7",
		});
		expect(parts).toHaveLength(2);
		expect(parts[1]).toEqual({
			type: "image",
			mimeType: "image/png",
			data: readFileSync(join(root, "page.png")).toString("base64"),
		});
		const messages: AgentMessage[] = [{ role: "user", content: "q", timestamp: 1 }];
		const enriched = withMultiVectorVisualEvidence(messages, parts);
		expect(messages[0]).toEqual({ role: "user", content: "q", timestamp: 1 });
		expect(enriched[0]).toMatchObject({
			role: "user",
			content: [{ type: "text", text: "q" }, { type: "text" }, { type: "image" }],
		});
	});

	it("does not read or attach local images without explicit trusted opt-in", () => {
		expect(
			collectMultiVectorVisualEvidence([result("/not-readable/private.png")], {
				enabled: false,
				roots: [root],
				maxImages: 3,
				idFor: () => "e1",
			}),
		).toEqual([]);
	});

	it("rejects paths outside trusted roots and oversized image files with the real path in diagnostics", () => {
		const errors: string[] = [];
		const parts = collectMultiVectorVisualEvidence([result()], {
			enabled: true,
			roots: [join(root, "other")],
			maxImages: 3,
			idFor: () => "e1",
			onFailure: (error) => errors.push(error),
		});
		expect(parts).toEqual([]);
		expect(errors[0]).toContain(join(root, "page.png"));
		const oversized = collectMultiVectorVisualEvidence([result()], {
			enabled: true,
			roots: [root],
			maxImages: 3,
			maxImageBytes: 1,
			idFor: () => "e1",
		});
		expect(oversized).toEqual([]);
	});
});
