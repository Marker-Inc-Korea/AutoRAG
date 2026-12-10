import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

export const PARSED_MIRROR_SUBDIR = join(".autorag", "parsed");
export const PARSED_FILES_SUBDIR = "files";
export const PARSED_VISUAL_SUBDIR = "visual";
export const PARSED_VISUAL_PAGES_SUBDIR = "visual-pages";
export const REFRESH_READINESS_FILE = "refresh-complete.json";
export const REFRESH_PROGRESS_FILE = "refresh-progress.json";

export interface PersistedDuplicateScanWarning {
	readonly code: "duplicate-scan-failed";
	readonly severity: "warning";
	readonly source: string;
	readonly reason: "timeout" | "scan-failed";
	readonly message: string;
}

export interface PersistedUnreadableWarning {
	readonly code: "needs-ocr";
	readonly severity: "warning";
	readonly source: string;
	readonly message: string;
}

export function parsedMirrorRoot(root: string): string {
	return join(root, PARSED_MIRROR_SUBDIR);
}

export function parsedOutputPath(root: string, virtualPath: string): string {
	const digest = createHash("sha256").update(virtualPath).digest("hex");
	return join(parsedMirrorRoot(root), PARSED_FILES_SUBDIR, `${digest}.md`);
}

export function parsedVisualOutputPath(root: string, virtualPath: string): string {
	const digest = createHash("sha256").update(virtualPath).digest("hex");
	return join(parsedMirrorRoot(root), PARSED_VISUAL_SUBDIR, `${digest}.md`);
}

export function parsedVisualManifestPath(root: string, virtualPath: string): string {
	const digest = createHash("sha256").update(virtualPath).digest("hex");
	return join(parsedMirrorRoot(root), PARSED_VISUAL_PAGES_SUBDIR, `${digest}.json`);
}

export function refreshReadinessPath(root: string): string {
	return join(root, ".autorag", REFRESH_READINESS_FILE);
}

export function refreshProgressPath(root: string): string {
	return join(root, ".autorag", REFRESH_PROGRESS_FILE);
}
export function isParsedRefreshComplete(workspacePath: string): boolean {
	const markerPath = refreshReadinessPath(workspacePath);
	if (!existsSync(markerPath)) return false;
	try {
		const marker: unknown = JSON.parse(readFileSync(markerPath, "utf8"));
		return (
			typeof marker === "object" &&
			marker !== null &&
			"version" in marker &&
			marker.version === 1 &&
			"completed" in marker &&
			marker.completed === true &&
			"parsed" in marker &&
			marker.parsed === true
		);
	} catch {
		return false;
	}
}

export function writeParsedRefreshReadiness(
	workspacePath: string,
	duplicateScanWarnings: readonly PersistedDuplicateScanWarning[] = [],
	unreadableWarnings: readonly PersistedUnreadableWarning[] = [],
): void {
	const markerPath = refreshReadinessPath(workspacePath);
	mkdirSync(dirname(markerPath), { recursive: true });
	const payload = {
		version: 1,
		completed: true,
		parsed: true,
		...(duplicateScanWarnings.length === 0 ? {} : { duplicateScanWarnings }),
		...(unreadableWarnings.length === 0 ? {} : { unreadableWarnings }),
	};
	writeFileSync(markerPath, `${JSON.stringify(payload)}\n`);
}

function isPersistedDuplicateScanWarning(value: unknown): value is PersistedDuplicateScanWarning {
	if (typeof value !== "object" || value === null) return false;
	const record = value as Record<string, unknown>;
	return (
		record.code === "duplicate-scan-failed" &&
		record.severity === "warning" &&
		typeof record.source === "string" &&
		(record.reason === "timeout" || record.reason === "scan-failed") &&
		typeof record.message === "string"
	);
}

export function readPersistedDuplicateScanWarnings(workspacePath: string): readonly PersistedDuplicateScanWarning[] {
	const markerPath = refreshReadinessPath(workspacePath);
	if (!existsSync(markerPath)) return [];
	try {
		const marker: unknown = JSON.parse(readFileSync(markerPath, "utf8"));
		if (typeof marker !== "object" || marker === null || !("duplicateScanWarnings" in marker)) return [];
		const warnings = (marker as { readonly duplicateScanWarnings?: unknown }).duplicateScanWarnings;
		if (!Array.isArray(warnings)) return [];
		return warnings.filter(isPersistedDuplicateScanWarning);
	} catch {
		return [];
	}
}

function isPersistedUnreadableWarning(value: unknown): value is PersistedUnreadableWarning {
	if (typeof value !== "object" || value === null) return false;
	const record = value as Record<string, unknown>;
	return (
		record.code === "needs-ocr" &&
		record.severity === "warning" &&
		typeof record.source === "string" &&
		typeof record.message === "string"
	);
}

export function readPersistedUnreadableWarnings(workspacePath: string): readonly PersistedUnreadableWarning[] {
	const markerPath = refreshReadinessPath(workspacePath);
	if (!existsSync(markerPath)) return [];
	try {
		const marker: unknown = JSON.parse(readFileSync(markerPath, "utf8"));
		if (typeof marker !== "object" || marker === null || !("unreadableWarnings" in marker)) return [];
		const warnings = (marker as { readonly unreadableWarnings?: unknown }).unreadableWarnings;
		if (!Array.isArray(warnings)) return [];
		return warnings.filter(isPersistedUnreadableWarning);
	} catch {
		return [];
	}
}
