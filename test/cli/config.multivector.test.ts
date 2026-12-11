import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { parseMethodFlag } from "../../src/cli/commands/refresh.ts";
import { buildAgentOptions, ConfigError, resolveConfig, writeDefaultConfig } from "../../src/cli/config.ts";
import { renderRefresh } from "../../src/cli/output.ts";

let root: string;
beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-multivector-config-"));
});
afterEach(() => rmSync(root, { recursive: true, force: true }));
function config(raw: unknown) {
	const path = join(root, "config.json");
	writeFileSync(path, JSON.stringify({ searchPaths: [root], multiVector: raw }));
	return resolveConfig({ flags: { config: path }, cwd: root, env: {}, readOnly: true });
}

describe("multiVector configuration", () => {
	it("keeps opt-in disabled without requiring Python configuration", () => {
		expect(buildAgentOptions(config(false)).multiVector).toBe(false);
		expect(buildAgentOptions(config({ enabled: false })).multiVector).toBe(false);
	});
	it("resolves backend paths and preserves explicit image and refresh controls", () => {
		const resolved = config({
			python: "python3",
			workspace: "backend",
			config: "index.json",
			refreshIndex: "pages",
			attachImages: true,
		});
		expect(buildAgentOptions(resolved).multiVector).toMatchObject({
			workspace: join(root, "backend"),
			config: join(root, "backend", "index.json"),
			refreshIndex: "pages",
			attachImages: true,
		});
	});
	it("rejects malformed opt-in settings as a config error", () => {
		expect(() => config({ enabled: true })).toThrow(ConfigError);
	});
	it("preserves settings when config is written and recognizes the explicit refresh method", () => {
		const path = join(root, "persisted.json");
		writeDefaultConfig(
			path,
			{ searchPaths: [root], multiVector: { python: "python3", workspace: root, config: "index.json" } },
			{ cwd: root, env: {} },
		);
		const resolved = resolveConfig({ flags: { config: path }, cwd: root, env: {}, readOnly: true });
		expect(resolved.multiVector).toMatchObject({ python: "python3", workspace: root });
		expect(parseMethodFlag("multivector")).toEqual(["multivector"]);
	});
	it("reports native refresh counts without exposing backend filesystem paths", () => {
		const result = {
			indexPath: "/private/parsed",
			diagnostics: [],
			scanned: 0,
			written: 0,
			deleted: 0,
			skipped: 0,
			multiVector: { index: "pages", items: 2, encoded: 1, reused: 1, removed: 0, active_path: "/private/index" },
		};
		const json = renderRefresh(result, { json: true });
		expect(JSON.parse(json).multiVector).toEqual({ index: "pages", items: 2, encoded: 1, reused: 1, removed: 0 });
		expect(json).not.toContain("/private");
		expect(renderRefresh(result, { json: false })).toContain(
			"multivector: index=pages items=2 encoded=1 reused=1 removed=0",
		);
	});
	it("preserves progressive and batch refresh controls through config resolution", () => {
		expect(
			buildAgentOptions(
				config({
					python: "python3",
					workspace: root,
					config: "index.json",
					progressive: true,
					refreshIndexes: ["text", "visual32"],
				}),
			).multiVector,
		).toMatchObject({ progressive: true, refreshIndexes: ["text", "visual32"] });
	});

	it("retains healthy batch results and typed underlying failures with an unsuccessful envelope", () => {
		const multiVector = {
			ok: false,
			scanned: 3,
			written: 2,
			deleted: 0,
			skipped: 1,
			indexes: [
				{ index: "text", ok: true, items: 2, encoded: 2 },
				{ index: "visual32", ok: false, error: { type: "RuntimeError", message: "native failure /docs/pages" } },
			],
		};
		const result = {
			indexPath: "/private/parsed",
			diagnostics: [],
			scanned: 0,
			written: 0,
			deleted: 0,
			skipped: 0,
			multiVector,
		};
		const json = JSON.parse(renderRefresh(result, { json: true }));
		expect(json.ok).toBe(false);
		expect(json.multiVector).toEqual(multiVector);
		expect(
			JSON.parse(renderRefresh({ ...result, multiVector: { ok: true, scanned: "invalid" } }, { json: true }))
				.multiVector,
		).toEqual({ ok: true });
		expect(
			JSON.parse(renderRefresh({ ...result, multiVector: { ...multiVector, ok: true } }, { json: true })).ok,
		).toBe(false);
	});
});
