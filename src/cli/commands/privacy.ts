import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { PII_RULE_IDS, type RedactionFindings, redactPiiWithReport } from "../../privacy/index.ts";
import { type CliConfig, resolveConfigReadOnly } from "../config.ts";
import { renderError } from "../output.ts";
import type { CommandContext } from "./types.ts";

const USAGE = "Usage: autorag privacy audit [--json]";
const MAX_FILE_BYTES = 64 * 1024 * 1024;
const SKIPPED_DIRECTORIES = new Set(["bin"]);
const SKIPPED_EXTENSIONS = /\.(exe|dll|so|dylib)$/i;
const NON_TEXT = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\ufffd]+/;
const MIN_TEXT_RUN = 16;

export interface PrivacyAuditFile {
	path: string;
	findings: RedactionFindings;
}

export type PrivacyAuditStatus = "found" | "incomplete" | "none-found";

export interface PrivacyAuditReport {
	status: PrivacyAuditStatus;
	rules: readonly string[];
	roots: string[];
	scannedFiles: number;
	skippedFiles: string[];
	files: PrivacyAuditFile[];
	totals: RedactionFindings;
	unmaskedRoutes: string[];
}

function listFiles(root: string): string[] {
	if (!existsSync(root)) return [];
	if (statSync(root).isFile()) return [root];
	return readdirSync(root, { withFileTypes: true }).flatMap((entry) => {
		if (entry.isDirectory()) return SKIPPED_DIRECTORIES.has(entry.name) ? [] : listFiles(join(root, entry.name));
		return entry.isFile() && !SKIPPED_EXTENSIONS.test(entry.name) ? [join(root, entry.name)] : [];
	});
}

function unmaskedRoutes(config: CliConfig): string[] {
	const visualParse = config.visualParse;
	if (visualParse === undefined || visualParse === false || visualParse.enabled === false) return [];
	const ocr = visualParse.ocr;
	if (ocr === undefined || ocr === false) return [];
	return ocr.engine === "api" || ocr.engine === "vlm" ? [`visualParse.ocr.engine=${ocr.engine}`] : [];
}

export function auditPrivacy(config: CliConfig): PrivacyAuditReport {
	const roots = [
		config.memoryPath,
		join(dirname(config.memoryPath), "logs"),
		resolve(config.workspacePath, ".autorag"),
	];
	const report: PrivacyAuditReport = {
		status: "none-found",
		rules: PII_RULE_IDS,
		roots,
		scannedFiles: 0,
		skippedFiles: [],
		files: [],
		totals: {},
		unmaskedRoutes: unmaskedRoutes(config),
	};
	for (const path of new Set(roots.flatMap(listFiles))) {
		if (statSync(path).size > MAX_FILE_BYTES) {
			report.skippedFiles.push(path);
			continue;
		}
		report.scannedFiles += 1;
		const raw = readFileSync(path, "utf8");
		const text = NON_TEXT.test(raw)
			? raw
					.split(NON_TEXT)
					.filter((run) => run.length >= MIN_TEXT_RUN)
					.join("\n")
			: raw;
		const { findings } = redactPiiWithReport(text);
		if (Object.keys(findings).length === 0) continue;
		report.files.push({ path, findings });
		for (const [id, count] of Object.entries(findings)) report.totals[id] = (report.totals[id] ?? 0) + count;
	}
	if (report.files.length > 0) report.status = "found";
	else if (report.skippedFiles.length > 0) report.status = "incomplete";
	return report;
}

function renderReport(report: PrivacyAuditReport): string {
	const lines = [
		`privacy audit: ${report.status}`,
		`  scanned: files=${report.scannedFiles} skipped=${report.skippedFiles.length}`,
		`  totals: ${JSON.stringify(report.totals)}`,
		...report.files.map((file) => `  ${file.path} ${JSON.stringify(file.findings)}`),
		...report.skippedFiles.map((path) => `  skipped (over ${MAX_FILE_BYTES} bytes): ${path}`),
		...report.unmaskedRoutes.map((route) => `  unmasked route: ${route} sends page images to a remote model`),
	];
	return lines.join("\n");
}

export async function runPrivacy(ctx: CommandContext): Promise<number> {
	if (ctx.positionals[0] !== "audit") {
		ctx.stderr(renderError(new Error(USAGE), { json: ctx.json, debug: ctx.debug }));
		return 2;
	}
	try {
		const report = auditPrivacy(resolveConfigReadOnly({ flags: ctx.flags, cwd: ctx.cwd }));
		ctx.stdout(ctx.json ? JSON.stringify(report, null, 2) : renderReport(report));
		return report.status === "none-found" ? 0 : 1;
	} catch (error) {
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		return 1;
	}
}
