import { existsSync, readFileSync } from "node:fs";
import { dirname, relative, resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { estimateTextTokens, tokensBeyondCharGuess } from "../src/agent/token-count.ts";

const REPO_ROOT = resolve(import.meta.dirname, "..");
const DIST_DIR = resolve(REPO_ROOT, "dist");

const DEFERRED_HEAVY_PACKAGES = [
	"kordoc",
	"gpt-tokenizer/encoding/o200k_base",
	"discord.js",
	"pi-discord-remote",
	"mailparser",
	"xlsx",
	"jszip",
	"tesseract.js",
] as const;

function collectStaticExternals(entryFile: string): ReadonlySet<string> {
	const visited = new Set<string>();
	const externals = new Set<string>();
	const walk = (relPath: string): void => {
		const full = resolve(DIST_DIR, relPath);
		if (visited.has(full) || !existsSync(full)) return;
		visited.add(full);
		const text = readFileSync(full, "utf8");
		for (const match of text.matchAll(/^(?:import|export)\s+(?:[^"']*from\s+)?["']([^"']+)["']/gm)) {
			const spec = match[1];
			if (spec === undefined) continue;
			if (spec.startsWith(".")) {
				walk(relative(DIST_DIR, resolve(dirname(full), spec)));
			} else if (!spec.startsWith("node:")) {
				externals.add(spec);
			}
		}
	};
	walk(entryFile);
	return externals;
}

describe("lazy heavy imports", () => {
	it("excludes deferred heavy packages from static entry graphs when dist is built", () => {
		if (!existsSync(resolve(DIST_DIR, "core.js")) || !existsSync(resolve(DIST_DIR, "index.js"))) {
			return;
		}
		for (const entry of ["core.js", "index.js"]) {
			const externals = collectStaticExternals(entry);
			for (const pkg of DEFERRED_HEAVY_PACKAGES) {
				expect(externals.has(pkg), `${entry} must not statically import ${pkg}`).toBe(false);
			}
		}
	});

	it("computes exact token counts lazily via estimateTextTokens and tokensBeyondCharGuess", () => {
		expect(estimateTextTokens("")).toBe(0);
		expect(estimateTextTokens("hello world")).toBeGreaterThanOrEqual(2);
		expect(estimateTextTokens("안녕하세요 반갑습니다")).toBeGreaterThanOrEqual(4);
		expect(tokensBeyondCharGuess(["hello", "안녕하세요 반갑습니다"])).toBeGreaterThanOrEqual(0);
	});
});
