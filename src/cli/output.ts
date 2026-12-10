import type { AutoRAGRefreshResult, AutoRAGRefreshStatus } from "../agent/agent.ts";
import type { Revision } from "../agent/answer-revision.ts";
import { DecisionModelUnavailableError } from "../agent/decision-model-check.ts";
import type { SearchDocumentsResponse } from "../agent/search-documents.ts";
import type { MemorySchema } from "../memory/memory.ts";
import { describeLocation } from "../retrieval/chunk-location.ts";
import type { HealthReportV1 } from "./commands/health.ts";
import type { SearchHealthHint } from "./commands/search.ts";

export interface RenderOptions {
	json?: boolean;
	debug?: boolean;
	hint?: SearchHealthHint;
}

function diagnosticProjection(d: {
	readonly code: string;
	readonly severity: string;
	readonly message: string;
	readonly source?: string;
	readonly reason?: string;
}): {
	code: string;
	severity: string;
	message: string;
	source?: string;
	reason?: string;
} {
	const out: { code: string; severity: string; message: string; source?: string; reason?: string } = {
		code: d.code,
		severity: d.severity,
		message: d.message,
	};
	if (d.source !== undefined) out.source = d.source;
	if (d.reason !== undefined) out.reason = d.reason;
	return out;
}

export function refreshOk(result: AutoRAGRefreshResult): boolean {
	const minsyncOk = result.minsync === undefined || result.minsync.ok;
	const datasourcesOk = !result.datasources || result.datasources.every((ds) => ds.ok);
	const everythingOk = result.everything === undefined || result.everything.ok;
	const fsearchOk = result.fsearch === undefined || result.fsearch.ok || result.fsearch.reason === "binary-missing";
	const hasErrorDiagnostics = (result.diagnostics ?? []).some((d) => d.severity === "error");
	const multiVectorOk =
		result.multiVector?.ok !== false &&
		(!Array.isArray(result.multiVector?.indexes) ||
			result.multiVector.indexes.every(
				(entry: unknown) => typeof entry !== "object" || entry === null || !("ok" in entry) || entry.ok !== false,
			));
	return minsyncOk && datasourcesOk && everythingOk && fsearchOk && multiVectorOk && !hasErrorDiagnostics;
}

function multiVectorRefreshProjection(result: Record<string, unknown>): Record<string, unknown> {
	const projection: Record<string, unknown> = {};
	for (const key of ["index", "model"]) if (typeof result[key] === "string") projection[key] = result[key];
	for (const key of ["items", "encoded", "reused", "removed", "scanned", "written", "deleted", "skipped"]) {
		const value = result[key];
		if (typeof value === "number" && Number.isFinite(value)) projection[key] = value;
	}
	if (typeof result.ok === "boolean") projection.ok = result.ok;
	if (Array.isArray(result.indexes))
		projection.indexes = result.indexes
			.filter(
				(entry): entry is Record<string, unknown> =>
					typeof entry === "object" && entry !== null && !Array.isArray(entry),
			)
			.map(multiVectorRefreshProjection);
	const error = result.error;
	if (
		typeof error === "object" &&
		error !== null &&
		"type" in error &&
		"message" in error &&
		typeof error.type === "string" &&
		typeof error.message === "string"
	)
		projection.error = { type: error.type, message: error.message };
	return projection;
}

function refreshEnvelope(result: AutoRAGRefreshResult) {
	const envelope: Record<string, unknown> = {
		ok: refreshOk(result),
		counts: {
			scanned: result.scanned,
			written: result.written,
			deleted: result.deleted,
			skipped: result.skipped,
		},
		diagnostics: (result.diagnostics ?? []).map(diagnosticProjection),
	};
	if (result.minsync !== undefined) {
		const minsyncObj: Record<string, unknown> = {
			ok: result.minsync.ok,
			synced: result.minsync.synced,
		};
		if (result.minsync.reason !== undefined) {
			minsyncObj.reason = result.minsync.reason;
		}
		if (result.minsync.diagnostics && result.minsync.diagnostics.length > 0) {
			minsyncObj.diagnostics = result.minsync.diagnostics.map(diagnosticProjection);
		}
		if (result.minsync.stagingExcludedCount !== undefined) {
			minsyncObj.stagingExcludedCount = result.minsync.stagingExcludedCount;
		}
		if (result.minsync.filesSkippedCount !== undefined) {
			minsyncObj.filesSkippedCount = result.minsync.filesSkippedCount;
		}
		envelope.minsync = minsyncObj;
	}
	if (result.datasources && result.datasources.length > 0) {
		envelope.datasources = result.datasources.map((ds) => ({
			ok: ds.ok,
			skill: ds.skill,
			instanceId: ds.instanceId,
			indexedAt: ds.indexedAt,
			diagnostics: (ds.diagnostics ?? []).map(diagnosticProjection),
		}));
	}
	if (result.multiVector !== undefined) envelope.multiVector = multiVectorRefreshProjection(result.multiVector);
	if (result.everything !== undefined) envelope.everything = result.everything;
	if (result.fsearch !== undefined) envelope.fsearch = result.fsearch;
	return envelope;
}

function renderRefreshHuman(result: AutoRAGRefreshResult, debug: boolean): string {
	const lines: string[] = [];
	const ok = refreshOk(result);

	lines.push(`refresh: ${ok ? "ok" : "failed"}`);
	lines.push(
		`  counts: scanned=${result.scanned} written=${result.written} deleted=${result.deleted} skipped=${result.skipped}`,
	);
	if (result.minsync !== undefined) {
		const parts = [`ok=${result.minsync.ok}`, `synced=${result.minsync.synced}`];
		if (result.minsync.filesSkippedCount !== undefined) parts.push(`skipped=${result.minsync.filesSkippedCount}`);
		if (result.minsync.reason !== undefined) {
			parts.push(`reason=${result.minsync.reason}`);
		}
		lines.push(`  minsync: ${parts.join(" ")}`);
	}
	if (result.multiVector !== undefined) {
		const projection = multiVectorRefreshProjection(result.multiVector);
		const fields = Object.entries(projection)
			.filter(([, value]) => typeof value !== "object")
			.map(([key, value]) => `${key}=${value}`);
		lines.push(`  multivector: ${fields.join(" ")}`);
		if (Array.isArray(projection.indexes))
			for (const entry of projection.indexes as Record<string, unknown>[]) {
				const values = Object.entries(entry)
					.filter(([, value]) => typeof value !== "object")
					.map(([key, value]) => `${key}=${value}`);
				lines.push(`  multivector index: ${values.join(" ")}`);
				if (
					typeof entry.error === "object" &&
					entry.error !== null &&
					"type" in entry.error &&
					"message" in entry.error
				)
					lines.push(`    ${entry.error.type}: ${entry.error.message}`);
			}
	}
	if (result.datasources && result.datasources.length > 0) {
		for (const ds of result.datasources) {
			lines.push(
				`  datasource: ok=${ds.ok} skill=${ds.skill} instanceId=${ds.instanceId} indexedAt=${ds.indexedAt}`,
			);
		}
	}
	if (result.everything !== undefined) {
		const parts = [`ok=${result.everything.ok}`];
		if (result.everything.indexedItems !== undefined) parts.push(`indexedItems=${result.everything.indexedItems}`);
		if (result.everything.reason !== undefined) parts.push(`reason=${result.everything.reason}`);
		lines.push(`  everything: ${parts.join(" ")}`);
	}
	if (result.fsearch !== undefined) {
		const parts = [`ok=${result.fsearch.ok}`];
		if (result.fsearch.indexedItems !== undefined) parts.push(`indexedItems=${result.fsearch.indexedItems}`);
		if (result.fsearch.reason !== undefined) parts.push(`reason=${result.fsearch.reason}`);
		if (result.fsearch.message !== undefined) parts.push(`message=${result.fsearch.message}`);
		lines.push(`  fsearch: ${parts.join(" ")}`);
	}
	const visibleDiagnostics =
		debug || !ok
			? (result.diagnostics ?? [])
			: (result.diagnostics ?? []).filter((d) => d.code === "duplicate-scan-failed");
	for (const d of visibleDiagnostics) {
		lines.push(`  diagnostic: [${d.severity}] ${d.code}: ${d.message}`);
	}
	return lines.join("\n");
}

export function renderRefresh(result: AutoRAGRefreshResult, opts: RenderOptions): string {
	if (opts.json) {
		return JSON.stringify(refreshEnvelope(result), null, 2);
	}
	return renderRefreshHuman(result, opts.debug ?? false);
}

function renderStatusHuman(status: AutoRAGRefreshStatus, debug: boolean): string {
	const lines: string[] = [];
	lines.push(`status: ${status.state}`);
	lines.push(`  inFlight: ${status.inFlight}`);
	lines.push(`  stale: ${status.stale}`);
	if (status.lastStartedAt) lines.push(`  lastStartedAt: ${status.lastStartedAt}`);
	if (status.lastFinishedAt) lines.push(`  lastFinishedAt: ${status.lastFinishedAt}`);
	if (status.counts) {
		lines.push(
			`  counts: scanned=${status.counts.scanned} written=${status.counts.written} deleted=${status.counts.deleted} skipped=${status.counts.skipped}`,
		);
	}
	if (status.progress) {
		lines.push(`  progress: phase=${status.progress.phase}`);
		if (status.progress.sourceFiles) {
			lines.push(`    sourceFiles: total=${status.progress.sourceFiles.total}`);
		}
		if (status.progress.minsync?.synced !== undefined) {
			const total = status.progress.minsync.total;
			const filesSkipped = status.progress.minsync.filesSkipped;
			lines.push(
				`    minsync: synced=${status.progress.minsync.synced}${total === undefined ? "" : ` total=${total}`}${filesSkipped === undefined ? "" : ` filesSkipped=${filesSkipped}`}`,
			);
		}
	}
	const comps = status.components;
	const compParts: string[] = [];
	if (comps.minsync) compParts.push(`minsync=${comps.minsync}`);
	if (comps.datasources) compParts.push(`datasources=${comps.datasources}`);
	if (comps.everything) compParts.push(`everything=${comps.everything}`);
	if (comps.fsearch) compParts.push(`fsearch=${comps.fsearch}`);
	if (compParts.length > 0) lines.push(`  components: ${compParts.join(" ")}`);
	if (status.lastError) lines.push(`  lastError: ${status.lastError}`);
	if (debug || status.diagnostics.length > 0) {
		for (const d of status.diagnostics) {
			lines.push(`  diagnostic: [${d.severity}] ${d.code}: ${d.message}`);
		}
	}
	return lines.join("\n");
}

export function renderStatus(status: AutoRAGRefreshStatus, opts: RenderOptions): string {
	if (opts.json) {
		return JSON.stringify(status, null, 2);
	}
	return renderStatusHuman(status, opts.debug ?? false);
}

interface MeasuredLocation {
	readonly lineStart?: number;
	readonly lineEnd?: number;
	readonly pageStart?: number;
	readonly pageEnd?: number;
	readonly section?: string;
}

function measuredLocations(result: SearchDocumentsResponse["results"][number]): MeasuredLocation[] {
	const seen = new Set<string>();
	const locations: MeasuredLocation[] = [];
	for (const e of result.evidence) {
		if (e.lineNumber === undefined && e.pageStart === undefined && e.section === undefined) continue;
		const location: MeasuredLocation = {
			...(e.lineNumber !== undefined ? { lineStart: e.lineNumber } : {}),
			...(e.lineEnd !== undefined ? { lineEnd: e.lineEnd } : {}),
			...(e.pageStart !== undefined ? { pageStart: e.pageStart } : {}),
			...(e.pageEnd !== undefined ? { pageEnd: e.pageEnd } : {}),
			...(e.section !== undefined ? { section: e.section } : {}),
		};
		const key = JSON.stringify(location);
		if (seen.has(key)) continue;
		seen.add(key);
		locations.push(location);
	}
	return locations;
}

function searchEnvelope(resp: SearchDocumentsResponse, debug: boolean) {
	const results = resp.results.map((r) => {
		const base: Record<string, unknown> = {
			number: r.number,
			title: r.title,
			summary: r.summary,
		};
		if (r.source !== undefined) base.source = r.source;
		const locations = measuredLocations(r);
		if (locations.length > 0) base.locations = locations;
		if (debug) {
			if (r.confidence !== undefined) base.confidence = r.confidence;
			base.evidence = r.evidence.map((e) => {
				const ev: Record<string, unknown> = { excerpt: e.excerpt };
				if (e.lineNumber !== undefined) ev.lineNumber = e.lineNumber;
				if (e.lineEnd !== undefined) ev.lineEnd = e.lineEnd;
				if (e.pageStart !== undefined) ev.pageStart = e.pageStart;
				if (e.pageEnd !== undefined) ev.pageEnd = e.pageEnd;
				if (e.section !== undefined) ev.section = e.section;
				return ev;
			});
		}
		return base;
	});
	const envelope: Record<string, unknown> = {
		answer: resp.answer,
		results,
	};
	if (debug) {
		envelope.sessionId = resp.sessionId;
		envelope.query = resp.query;
		envelope.searched = resp.searched;
		if (resp.diagnostics) {
			envelope.diagnostics = resp.diagnostics.map(diagnosticProjection);
		}
	}
	return envelope;
}

function renderSearchHuman(resp: SearchDocumentsResponse, debug: boolean): string {
	const lines: string[] = [];
	if (resp.answer) {
		lines.push(resp.answer);
	}
	for (const r of resp.results) {
		const header = `${r.number}. ${r.title}`;
		lines.push(header);
		if (r.source !== undefined) lines.push(`   source: ${r.source}`);
		for (const location of measuredLocations(r)) {
			const described = describeLocation(location);
			if (described !== undefined) lines.push(`   location: ${described}`);
		}
		if (r.summary) lines.push(`   ${r.summary}`);
		if (debug) {
			if (r.confidence !== undefined) lines.push(`   confidence: ${r.confidence}`);
			for (const ev of r.evidence) {
				const described = describeLocation({
					...(ev.lineNumber !== undefined ? { lineStart: ev.lineNumber } : {}),
					...(ev.lineEnd !== undefined ? { lineEnd: ev.lineEnd } : {}),
					...(ev.pageStart !== undefined ? { pageStart: ev.pageStart } : {}),
					...(ev.pageEnd !== undefined ? { pageEnd: ev.pageEnd } : {}),
				});
				const ln = described !== undefined ? ` (${described})` : "";
				lines.push(`   evidence${ln}: ${ev.excerpt}`);
			}
		}
	}
	if (debug) {
		if (resp.diagnostics && resp.diagnostics.length > 0) {
			for (const d of resp.diagnostics) {
				lines.push(`   diagnostic: [${d.severity}] ${d.code}: ${d.message}`);
			}
		}
		if (resp.sessionId) lines.push(`   sessionId: ${resp.sessionId}`);
	}
	return lines.join("\n");
}

export function renderSearch(resp: SearchDocumentsResponse, opts: RenderOptions): string {
	if (opts.json) {
		return JSON.stringify(searchEnvelope(resp, opts.debug ?? false), null, 2);
	}
	return renderSearchHuman(resp, opts.debug ?? false);
}

export function renderPreliminary(resp: SearchDocumentsResponse, opts: RenderOptions): string {
	if (opts.json) {
		return JSON.stringify({ type: "preliminary", response: searchEnvelope(resp, opts.debug ?? false) }, null, 2);
	}
	return `fast answer (still verifying):\n${renderSearchHuman(resp, opts.debug ?? false)}`;
}

export function renderRevision(revision: Revision, opts: RenderOptions): string {
	if (opts.json) return JSON.stringify({ type: "revision", revision }, null, 2);
	const subject = revision.claimId === undefined ? "" : ` ${revision.claimId}`;
	if (revision.op === "confirm") return `Checked${subject} — ${revision.reason}`;
	const headline = { replace: "Corrected", retract: "Retracted", add: "Added" }[revision.op];
	const lines = [`${headline}${subject} — ${revision.reason}`];
	if (revision.original !== undefined) lines.push(...revision.original.split("\n").map((line) => `− ${line}`));
	if (revision.replacement !== undefined) lines.push(...revision.replacement.split("\n").map((line) => `+ ${line}`));
	return lines.join("\n");
}

function renderMemoryHuman(schema: MemorySchema, debug: boolean): string {
	const lines: string[] = [];
	lines.push("memory:");
	lines.push(
		`  counts: judgedEvidence=${schema.judgedEvidence.length} curatedResults=${schema.curatedResults.length} evidenceChunks=${schema.evidenceChunks.length} insights=${schema.insights.length}`,
	);
	if (debug) {
		lines.push(`  pendingInsightEntries: ${schema.pendingInsightEntries.length}`);
		lines.push(`  warnings: ${schema.warnings.length}`);
	}
	return lines.join("\n");
}

export function renderMemory(schema: MemorySchema, opts: RenderOptions): string {
	if (opts.json) {
		return JSON.stringify(schema, null, 2);
	}
	return renderMemoryHuman(schema, opts.debug ?? false);
}

function indexEnvelope(result: { action: "reset" | "rebuild"; removed: string[]; rebuilt?: AutoRAGRefreshResult }) {
	const envelope: Record<string, unknown> = {
		ok: true,
		action: result.action,
		removed: result.removed,
	};
	if (result.rebuilt) {
		envelope.rebuilt = refreshEnvelope(result.rebuilt);
	}
	return envelope;
}

function renderIndexHuman(
	result: { action: "reset" | "rebuild"; removed: string[]; rebuilt?: AutoRAGRefreshResult },
	debug: boolean,
): string {
	const lines: string[] = [];
	lines.push(`index: ${result.action}`);
	if (result.removed.length > 0) {
		lines.push(`  removed: ${result.removed.join(", ")}`);
	}
	if (result.rebuilt) {
		lines.push(renderRefreshHuman(result.rebuilt, debug));
	}
	return lines.join("\n");
}

export function renderIndex(
	result: { action: "reset" | "rebuild"; removed: string[]; rebuilt?: AutoRAGRefreshResult },
	opts: RenderOptions,
): string {
	if (opts.json) {
		return JSON.stringify(indexEnvelope(result), null, 2);
	}
	return renderIndexHuman(result, opts.debug ?? false);
}

export function renderError(err: unknown, opts: RenderOptions): string {
	const error = err instanceof Error ? err : new Error(String(err));
	const message = error.message || error.name;
	const hint = opts.hint;
	if (opts.json) {
		const envelope: Record<string, unknown> = { ok: false, error: message };
		if (error instanceof DecisionModelUnavailableError) {
			envelope.code = error.code;
			envelope.reason = error.reason;
			if (error.backend !== undefined) envelope.backend = error.backend;
			if (error.model !== undefined) envelope.model = error.model;
			envelope.attempts = error.attempts;
		}
		if (hint) {
			envelope.hint = {
				command: hint.command,
				reason: hint.reason,
				message: hint.message,
			};
		}
		return JSON.stringify(envelope, null, 2);
	}
	const lines = [`error: ${message}`];
	if (hint) {
		lines.push(hint.message);
	}
	return lines.join("\n");
}

export function renderHealth(report: HealthReportV1, opts: RenderOptions): string {
	if (opts.json) {
		return JSON.stringify(report, null, 2);
	}
	return renderHealthHuman(report);
}

function renderHealthHuman(report: HealthReportV1): string {
	const lines: string[] = [];
	lines.push(`health: ${report.category}${report.ok ? " (ok)" : ""}`);
	lines.push(`  schemaVersion: ${report.healthSchemaVersion}`);
	lines.push(`  probesSkipped: ${report.probesSkipped}`);
	lines.push(`  coverage: modelProvider=${report.coverage.modelProvider}`);
	lines.push(
		`    retrievalTools=${report.coverage.retrievalTools} searchCuration=${report.coverage.searchCuration} indexHealth=${report.coverage.indexHealth}`,
	);
	lines.push(`  config: ok=${report.config.ok} source=${report.config.source}`);
	if (report.config.message) lines.push(`    message: ${report.config.message}`);

	if (report.model) lines.push(renderRoleLine(report.model));
	if (report.probe) lines.push(renderProbeLine(report.probe));

	lines.push(
		`  indexHealth: separate=${report.indexHealth.separate} command="${report.indexHealth.command}" included=${report.indexHealth.included}`,
	);
	return lines.join("\n");
}

function renderRoleLine(r: NonNullable<HealthReportV1["model"]>): string {
	if (r === undefined) return "";
	const caps = r.capabilities;
	const capParts = [`text=${caps.text}`, `image=${caps.image}`];
	if (caps.reasoning !== undefined) capParts.push(`reasoning=${caps.reasoning}`);
	const authParts = [`present=${r.auth.present}`, `source=${r.auth.source}`];
	if (r.auth.envName !== undefined) authParts.push(`envName=${r.auth.envName}`);
	return [
		`  model: ${r.provider}/${r.modelId}`,
		`    api=${r.api}${r.baseUrl !== undefined ? ` baseUrl=${r.baseUrl}` : ""}`,
		`    capabilities: ${capParts.join(" ")}`,
		`    auth: ${authParts.join(" ")}`,
		`    resolutionSource: ${r.resolutionSource}`,
	].join("\n");
}

function renderProbeLine(p: NonNullable<HealthReportV1["probe"]>): string {
	if (p === undefined) return "";
	const parts = ["  probe:", `skipped=${p.skipped}`, `ok=${p.ok}`, `category=${p.category}`];
	if (p.durationMs !== undefined) parts.push(`durationMs=${p.durationMs}`);
	let line = parts.join(" ");
	if (p.message) line += `\n    message: ${p.message}`;
	return line;
}
