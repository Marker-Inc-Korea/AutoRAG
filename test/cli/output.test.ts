import { describe, expect, it } from "vitest";
import type { AutoRAGRefreshResult, AutoRAGRefreshStatus } from "../../src/agent/agent.ts";
import type { HealthReportV1 } from "../../src/cli/commands/health.ts";
import { renderHealth, renderRefresh, renderStatus } from "../../src/cli/output.ts";

const report: HealthReportV1 = {
	healthSchemaVersion: 1,
	ok: true,
	category: "ok",
	command: "health",
	probesSkipped: false,
	coverage: { modelProvider: true, retrievalTools: false, searchCuration: false, indexHealth: false },
	config: { ok: true, source: "defaults" },
	model: {
		provider: "test",
		modelId: "single-agent",
		api: "openai-completions",
		capabilities: { text: true, image: false },
		auth: { present: true, source: "env", envName: "TEST_API_KEY" },
		resolutionSource: "config",
	},
	probe: { skipped: false, ok: true, category: "ok", durationMs: 2 },
	indexHealth: { separate: true, command: "autorag status", included: false },
};

describe("renderRefresh exclusions and Everything", () => {
	it("carries the MinSync staging-exclusion count in the JSON envelope", () => {
		// A file name with no canonical source-id form is excluded from the
		// MinSync index; the count must be visible where the reporter looks.
		const result: AutoRAGRefreshResult = {
			indexPath: "/tmp/workspace/.autorag/parsed/index.json",
			scanned: 2,
			written: 2,
			deleted: 0,
			skipped: 0,
			diagnostics: [],
			minsync: { ok: true, synced: 2, stagingExcludedCount: 1 },
		};
		const envelope = JSON.parse(renderRefresh(result, { json: true, debug: false })) as {
			minsync?: { stagingExcludedCount?: number };
		};
		expect(envelope.minsync?.stagingExcludedCount).toBe(1);
	});

	it("fails the refresh envelope when LightFind indexing failed and shows why", () => {
		const result: AutoRAGRefreshResult = {
			indexPath: "C:\\w\\.autorag\\parsed\\index.json",
			scanned: 1,
			written: 1,
			deleted: 0,
			skipped: 0,
			diagnostics: [],
			lightfind: { ok: false, reason: "index-failed", message: "lightfind index failed" },
		};
		const envelope = JSON.parse(renderRefresh(result, { json: true, debug: false })) as {
			ok: boolean;
			lightfind?: { ok: boolean; reason?: string; message?: string };
		};
		expect(envelope.ok).toBe(false);
		expect(envelope.lightfind?.reason).toBe("index-failed");
		expect(renderRefresh(result, { json: false })).toContain(
			"lightfind: ok=false reason=index-failed message=lightfind index failed",
		);
	});
});

describe("renderHealth", () => {
	it("renders one model and one probe", () => {
		const output = renderHealth(report, { json: false, debug: false });
		expect(output).toContain("model: test/single-agent");
		expect(output).toContain("probe: skipped=false");
		expect(output).not.toMatch(/subagent|explorer/i);
	});

	it("renders stable JSON", () => {
		expect(JSON.parse(renderHealth(report, { json: true, debug: false }))).toEqual(report);
	});
});

describe("renderRefresh", () => {
	it("includes minsync result in the JSON envelope and human output on success", () => {
		const result: AutoRAGRefreshResult = {
			scanned: 3,
			written: 2,
			deleted: 0,
			skipped: 1,
			indexPath: "/secret/path/.autorag/parsed",
			diagnostics: [],
			minsync: {
				ok: true,
				synced: 2,
				filesSkippedCount: 1,
			},
		};

		const jsonStr = renderRefresh(result, { json: true });
		const parsed = JSON.parse(jsonStr);
		expect(parsed.ok).toBe(true);
		expect(parsed.counts).toEqual({ scanned: 3, written: 2, deleted: 0, skipped: 1 });
		expect(parsed.minsync).toEqual({ ok: true, synced: 2, filesSkippedCount: 1 });
		expect(jsonStr).not.toContain("/secret/path");

		const humanStr = renderRefresh(result, { json: false });
		expect(humanStr).toContain("refresh: ok");
		expect(humanStr).toContain("minsync: ok=true synced=2 skipped=1");
	});

	it("reports ok: false and surfaces minsync error diagnostic when minsync fails", () => {
		// MinSync text is sanitized where it enters the public result (the agent), so
		// the renderer projects it verbatim.
		const result: AutoRAGRefreshResult = {
			scanned: 1,
			written: 1,
			deleted: 0,
			skipped: 0,
			indexPath: "/secret/path/.autorag/parsed",
			diagnostics: [
				{
					code: "embedder-unavailable",
					severity: "error",
					message: "TEI API error 502 Bad Gateway at <path>",
					source: "minsync",
				},
			],
			minsync: {
				ok: false,
				synced: 0,
				reason: "check-failed: embedder unavailable",
				diagnostics: [
					{
						code: "embedder-unavailable",
						severity: "error",
						message: "TEI API error 502 Bad Gateway at <path>",
						source: "minsync",
					},
				],
			},
		};

		const jsonStr = renderRefresh(result, { json: true });
		const parsed = JSON.parse(jsonStr);
		expect(parsed.ok).toBe(false);
		expect(parsed.minsync.ok).toBe(false);
		expect(parsed.minsync.synced).toBe(0);
		expect(parsed.minsync.reason).toBe("check-failed: embedder unavailable");
		expect(parsed.minsync.diagnostics).toHaveLength(1);
		expect(parsed.diagnostics[0].code).toBe("embedder-unavailable");
		expect(jsonStr).not.toContain("/secret/");

		const humanStr = renderRefresh(result, { json: false });
		expect(humanStr).toContain("refresh: failed");
		expect(humanStr).toContain("minsync: ok=false synced=0");
		expect(humanStr).toContain("diagnostic: [error] embedder-unavailable");
		expect(humanStr).not.toContain("/secret/");
	});

	it("keeps ok: true when only the optional lightfind binary is missing", () => {
		const result: AutoRAGRefreshResult = {
			scanned: 4,
			written: 4,
			deleted: 0,
			skipped: 0,
			indexPath: "/secret/path",
			diagnostics: [
				{
					code: "lightfind-binary-missing",
					severity: "warning",
					message:
						"lightfind is not installed; file-name search uses a slow filesystem walk: spawn lightfind ENOENT",
					source: "lightfind",
				},
			],
			minsync: { ok: true, synced: 4 },
			lightfind: { ok: false, reason: "binary-missing", message: "spawn lightfind ENOENT" },
		};

		const parsed = JSON.parse(renderRefresh(result, { json: true }));
		expect(parsed.ok).toBe(true);
		expect(parsed.lightfind.ok).toBe(false);
		expect(parsed.lightfind.reason).toBe("binary-missing");
		expect(parsed.diagnostics[0].code).toBe("lightfind-binary-missing");

		const humanStr = renderRefresh(result, { json: false });
		expect(humanStr).toContain("refresh: ok");
		expect(humanStr).toContain("lightfind: ok=false reason=binary-missing");
		expect(humanStr).not.toContain("diagnostic: [warning] lightfind-binary-missing:");
	});

	it("surfaces only duplicate-scan-failed warnings in non-debug human refresh output while keeping ok: true", () => {
		const result: AutoRAGRefreshResult = {
			scanned: 4,
			written: 4,
			deleted: 0,
			skipped: 0,
			indexPath: "/secret/path",
			diagnostics: [
				{
					code: "duplicate-scan-failed",
					severity: "warning",
					source: "/root-a",
					reason: "timeout",
					message:
						"Exact-duplicate scan timed out for /root-a; duplicates under this root were indexed: dupey timed out.",
				},
				{
					code: "lightfind-binary-missing",
					severity: "warning",
					source: "lightfind",
					message: "lightfind is not installed",
				},
				{
					code: "parser-warning",
					severity: "warning",
					source: "/root-a/doc.pdf",
					message: "minor parser warning",
				},
			],
		};

		const parsed = JSON.parse(renderRefresh(result, { json: true }));
		expect(parsed.ok).toBe(true);
		expect(parsed.diagnostics[0]).toEqual({
			code: "duplicate-scan-failed",
			severity: "warning",
			source: "/root-a",
			reason: "timeout",
			message:
				"Exact-duplicate scan timed out for /root-a; duplicates under this root were indexed: dupey timed out.",
		});

		const humanStr = renderRefresh(result, { json: false });
		expect(humanStr).toContain("refresh: ok");
		expect(humanStr).toContain("diagnostic: [warning] duplicate-scan-failed:");
		expect(humanStr).toContain("/root-a");
		expect(humanStr).not.toContain("lightfind-binary-missing");
		expect(humanStr).not.toContain("parser-warning");

		const debugStr = renderRefresh(result, { json: false, debug: true });
		expect(debugStr).toContain("lightfind-binary-missing");
		expect(debugStr).toContain("parser-warning");
	});

	it("surfaces needs-ocr warnings with their source path in non-debug human refresh output while keeping ok: true", () => {
		const result: AutoRAGRefreshResult = {
			scanned: 2,
			written: 1,
			deleted: 0,
			skipped: 1,
			indexPath: "/secret/path",
			diagnostics: [
				{
					code: "needs-ocr",
					severity: "warning",
					source: "/root-a/scan.pdf",
					message: "No text could be read from this document, so it was skipped instead of indexed empty.",
				},
				{
					code: "parser-warning",
					severity: "warning",
					source: "/root-a/scan.pdf",
					message: "minor parser warning",
				},
			],
		};

		const parsed = JSON.parse(renderRefresh(result, { json: true }));
		expect(parsed.ok).toBe(true);
		expect(parsed.counts.skipped).toBe(1);
		expect(parsed.diagnostics[0]).toMatchObject({ code: "needs-ocr", source: "/root-a/scan.pdf" });

		const humanStr = renderRefresh(result, { json: false });
		expect(humanStr).toContain("refresh: ok");
		expect(humanStr).toContain("diagnostic: [warning] needs-ocr:");
		expect(humanStr).toContain("source=/root-a/scan.pdf");
		expect(humanStr).not.toContain("parser-warning");

		const debugStr = renderRefresh(result, { json: false, debug: true });
		expect(debugStr).toContain("parser-warning");
	});

	it("reports ok: false when an installed lightfind fails to index", () => {
		const result: AutoRAGRefreshResult = {
			scanned: 4,
			written: 4,
			deleted: 0,
			skipped: 0,
			indexPath: "/secret/path",
			diagnostics: [
				{
					code: "lightfind-index-failed",
					severity: "error",
					message: "LightFind file-name indexing failed: database locked",
					source: "lightfind",
				},
			],
			minsync: { ok: true, synced: 4 },
			lightfind: { ok: false, reason: "index-failed", message: "database locked" },
		};

		expect(JSON.parse(renderRefresh(result, { json: true })).ok).toBe(false);
		expect(renderRefresh(result, { json: false })).toContain("refresh: failed");
	});

	it("reports ok: false when a datasource index fails", () => {
		const result: AutoRAGRefreshResult = {
			scanned: 1,
			written: 1,
			deleted: 0,
			skipped: 0,
			indexPath: "/secret/path",
			diagnostics: [],
			datasources: [
				{
					ok: false,
					skill: "slack",
					instanceId: "inst-1",
					indexedAt: 1774000000000,
					diagnostics: [],
				},
			],
		};

		const parsed = JSON.parse(renderRefresh(result, { json: true }));
		expect(parsed.ok).toBe(false);
		expect(parsed.datasources[0].ok).toBe(false);
	});
});

describe("renderStatus", () => {
	it("shows MinSync skipped-file counts without exposing file paths", () => {
		const status: AutoRAGRefreshStatus = {
			state: "indexing",
			inFlight: true,
			stale: false,
			diagnostics: [],
			components: {},
			progress: { phase: "finalizing", minsync: { synced: 2, filesSkipped: 1 } },
		};

		const output = renderStatus(status, { json: false });
		expect(output).toContain("minsync: synced=2 filesSkipped=1");
		expect(JSON.parse(renderStatus(status, { json: true })).progress.minsync.filesSkipped).toBe(1);
	});

	it("shows the source path of a needs-ocr diagnostic in human and JSON status output", () => {
		const status: AutoRAGRefreshStatus = {
			state: "success",
			inFlight: false,
			stale: false,
			diagnostics: [
				{
					code: "needs-ocr",
					severity: "warning",
					source: "/docs/scan.pdf",
					message: "No text could be read from this document, so it was skipped instead of indexed empty.",
				},
			],
			components: {},
		};

		const output = renderStatus(status, { json: false });
		expect(output).toContain("diagnostic: [warning] needs-ocr:");
		expect(output).toContain("source=/docs/scan.pdf");
		expect(JSON.parse(renderStatus(status, { json: true })).diagnostics[0]).toMatchObject({
			code: "needs-ocr",
			source: "/docs/scan.pdf",
		});
	});
});
