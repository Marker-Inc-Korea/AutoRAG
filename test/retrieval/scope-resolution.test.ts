import { mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import * as scopeModule from "../../src/retrieval/scope.js";

interface ScopeBinding {
	readonly virtualPrefix: string;
	readonly physicalRoots: readonly string[];
}

type ScopeResolver = (
	scope: string | undefined,
	bindings: readonly ScopeBinding[],
	platform?: NodeJS.Platform,
	passthroughVirtualPrefixes?: readonly string[],
) => string | undefined;

function resolver(): ScopeResolver {
	const candidate = (scopeModule as Record<string, unknown>).resolveRetrievalScope;
	expect(candidate).toBeTypeOf("function");
	return candidate as ScopeResolver;
}

describe("retrieval scope resolution", () => {
	it("preserves virtual scopes and maps POSIX physical roots", () => {
		const resolveScope = resolver();
		const bindings = [{ virtualPrefix: "/docs", physicalRoots: ["/Users/example/Documents"] }];

		expect(resolveScope("/docs/reports/**", bindings, "darwin")).toBe("/docs/reports/**");
		expect(resolveScope("/Users/example/Documents/reports/**", bindings, "darwin")).toBe("/docs/reports/**");
	});

	it("maps Windows drive, case, separator, and UNC aliases consistently", () => {
		const resolveScope = resolver();

		expect(
			resolveScope(
				String.raw`c:\documents\Reports\**`,
				[{ virtualPrefix: "/docs", physicalRoots: [String.raw`C:\Documents`] }],
				"win32",
			),
		).toBe("/docs/Reports/**");
		expect(
			resolveScope(
				String.raw`\\server\share\Documents\Reports`,
				[{ virtualPrefix: "/docs", physicalRoots: [String.raw`\\SERVER\SHARE\Documents`] }],
				"win32",
			),
		).toBe("/docs/Reports");
	});

	it("rejects unknown physical absolute scopes instead of returning zero results", () => {
		const resolveScope = resolver();

		expect(() =>
			resolveScope(
				"/definitely-nonexistent/autorag-private",
				[{ virtualPrefix: "/docs", physicalRoots: ["/srv/docs"] }],
				"darwin",
			),
		).toThrow("invalid-retrieval-scope");
	});

	it("preserves declared virtual datasource scopes on POSIX and Windows", () => {
		const resolveScope = resolver();
		const bindings = [{ virtualPrefix: "/docs", physicalRoots: ["/srv/docs"] }];

		expect(resolveScope("/datasource/account", bindings, "darwin", ["/datasource"])).toBe("/datasource/account");
		expect(resolveScope("/datasource/account", bindings, "win32", ["/datasource"])).toBe("/datasource/account");
	});

	it("selects the most specific physical root regardless of binding order", () => {
		const resolveScope = resolver();
		const bindings = [
			{ virtualPrefix: "/repo", physicalRoots: ["/srv/repo"] },
			{ virtualPrefix: "/docs", physicalRoots: ["/srv/repo/docs"] },
		];

		expect(resolveScope("/srv/repo/docs/guide.md", bindings, "darwin")).toBe("/docs/guide.md");
	});

	it("matches a virtual scope written in a different Unicode normalization form than the indexed path", () => {
		const indexed = "/docs/보고서/2025/결산.pdf".normalize("NFD");
		const matches = (scopeModule as Record<string, unknown>).matchesVirtualPathScope as (
			path: string,
			scope: string | undefined,
		) => boolean;

		expect(matches(indexed, "/docs/보고서".normalize("NFC"))).toBe(true);
		expect(matches(indexed, "/docs/보고서/**".normalize("NFC"))).toBe(true);
		expect(matches(indexed.normalize("NFC"), "/docs/보고서".normalize("NFD"))).toBe(true);
		expect(matches(indexed, "/docs/보고서2".normalize("NFC"))).toBe(false);
	});

	it("maps a physical scope typed in NFC under a root recorded in NFD", () => {
		const resolveScope = resolver();
		const bindings = [{ virtualPrefix: "/docs", physicalRoots: ["/nonexistent-autorag/자료".normalize("NFD")] }];

		expect(resolveScope("/nonexistent-autorag/자료/2025".normalize("NFC"), bindings, "linux")).toBe("/docs/2025");
	});

	it("maps an existing folder stored in NFD when the physical scope is typed in NFC", () => {
		const resolveScope = resolver();
		const root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-scope-nfd-")));
		try {
			mkdirSync(join(root, "보고서".normalize("NFD")));
			const bindings = [{ virtualPrefix: "/docs", physicalRoots: [root] }];
			const matches = (scopeModule as Record<string, unknown>).matchesVirtualPathScope as (
				path: string,
				scope: string | undefined,
			) => boolean;

			const scope = resolveScope(join(root, "보고서".normalize("NFC")), bindings);

			expect(matches(`/docs/${"보고서".normalize("NFD")}/a.pdf`, scope)).toBe(true);
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});
});
