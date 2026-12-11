import { describe, expect, it } from "vitest";
import type { AutoRAGRefreshResult } from "../../src/agent/agent.ts";
import { parseMethodFlag } from "../../src/cli/commands/refresh.ts";
import { renderRefresh } from "../../src/cli/output.ts";

function result(multiVector: Record<string, unknown>): AutoRAGRefreshResult {
	return {
		indexPath: "/tmp/merge-fixture/index.json",
		scanned: 1,
		written: 1,
		deleted: 0,
		skipped: 0,
		diagnostics: [],
		multiVector,
		lightfind: { ok: false, reason: "binary-missing" },
	};
}

describe("multivector and LightFind refresh compatibility", () => {
	it("retains both explicit refresh methods", () => {
		expect(parseMethodFlag("lightfind,multivector")).toEqual(["multivector", "lightfind"]);
	});

	it("keeps a missing optional LightFind binary nonfatal alongside a successful backend", () => {
		const envelope = JSON.parse(renderRefresh(result({ ok: true, items: 2 }), { json: true }));
		expect(envelope.ok).toBe(true);
		expect(envelope.multiVector).toEqual({ ok: true, items: 2 });
		expect(envelope.lightfind).toEqual({ ok: false, reason: "binary-missing" });
	});

	it("fails a batch refresh when one backend index fails and preserves its error", () => {
		const multiVector = {
			indexes: [
				{ index: "pages", ok: true, items: 2 },
				{ index: "text", ok: false, error: { type: "RuntimeError", message: "fixture failure" } },
			],
		};
		const envelope = JSON.parse(renderRefresh(result(multiVector), { json: true }));
		expect(envelope.ok).toBe(false);
		expect(envelope.multiVector).toEqual(multiVector);
		expect(envelope.lightfind.reason).toBe("binary-missing");
	});

	it("retains an installed LightFind failure even when the backend succeeds", () => {
		const refresh: AutoRAGRefreshResult = {
			...result({ ok: true }),
			lightfind: { ok: false, reason: "index-failed" },
		};
		expect(JSON.parse(renderRefresh(refresh, { json: true })).ok).toBe(false);
	});
});
