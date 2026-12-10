import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import * as XLSX from "xlsx";
import { AutoRAGLite } from "../../src/core.ts";
import { executeMcpGrep, executeMcpRead } from "../../src/mcp/mirror-tools.ts";
import {
	createDocxFixture,
	createEmlFixture,
	createHwpxFixture,
	createPptxFixture,
} from "../../test/fixtures/document-formats.ts";
import { createMultiPagePdfBuffer } from "../../test/fixtures/minimal-pdf.ts";

function shaOfIfExists(path: string): string {
	if (!existsSync(path)) return "absent";
	return createHash("sha1").update(readFileSync(path)).digest("hex");
}

function shaOfTree(directory: string): string {
	const hash = createHash("sha1");
	const visit = (current: string): void => {
		for (const entry of readdirSync(current, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
			const path = join(current, entry.name);
			if (entry.isDirectory()) visit(path);
			else if (entry.isFile()) hash.update(path).update(readFileSync(path));
		}
	};
	if (existsSync(directory)) visit(directory);
	return hash.digest("hex");
}

function workbook(rows: readonly (readonly string[])[]): Buffer {
	const book = XLSX.utils.book_new();
	XLSX.utils.book_append_sheet(book, XLSX.utils.aoa_to_sheet(rows.map((row) => [...row])), "Plan");
	return Buffer.from(XLSX.write(book, { bookType: "xlsx", type: "buffer" }));
}

interface Scenario {
	readonly format: string;
	readonly file: string;
	readonly indexedValue: string;
	readonly currentValue: string;
	readonly currentPage?: number;
	readonly write: (value: string, edited: boolean) => Buffer | string | Promise<Buffer | string>;
}

const sentence = (format: string, value: string): string => `The launch code for the ${format} plan is ${value}.`;

const scenarios: readonly Scenario[] = [
	{
		format: "text",
		file: "plan.md",
		indexedValue: "TXT-1223",
		currentValue: "TXT-1230",
		write: (value, edited) =>
			`# Launch plan\n\n${edited ? "A paragraph added above the edited line.\n\n" : ""}${sentence("text", value)}\n`,
	},
	{
		format: "pdf",
		file: "plan.pdf",
		indexedValue: "PDF-1223",
		currentValue: "PDF-1230",
		currentPage: 3,
		write: (value, edited) =>
			createMultiPagePdfBuffer([
				["Launch Plan Overview"],
				...(edited ? [["Notice added in December"]] : []),
				[`Launch Code ${value}`],
			]),
	},
	{
		format: "docx",
		file: "plan.docx",
		indexedValue: "DOCX-1223",
		currentValue: "DOCX-1230",
		write: (value) => createDocxFixture(sentence("docx", value)),
	},
	{
		format: "hwpx",
		file: "plan.hwpx",
		indexedValue: "HWPX-1223",
		currentValue: "HWPX-1230",
		write: (value) => createHwpxFixture(sentence("hwpx", value)),
	},
	{
		format: "xlsx",
		file: "plan.xlsx",
		indexedValue: "XLSX-1223",
		currentValue: "XLSX-1230",
		write: (value, edited) =>
			workbook([
				["item", "launch code for the xlsx plan"],
				["region", "all"],
				...(edited ? [["owner", "a row added above the edited row"]] : []),
				["launch", value],
			]),
	},
	{
		format: "csv",
		file: "plan.csv",
		indexedValue: "CSV-1223",
		currentValue: "CSV-1230",
		write: (value, edited) =>
			[
				"item,launch code for the csv plan",
				"region,all",
				...(edited ? ["owner,a row added above the edited row"] : []),
				`launch,${value}`,
				"",
			].join("\n"),
	},
	{
		format: "pptx",
		file: "plan.pptx",
		indexedValue: "PPTX-1223",
		currentValue: "PPTX-1230",
		write: (value) => createPptxFixture(sentence("pptx", value)),
	},
	{
		format: "eml",
		file: "plan.eml",
		indexedValue: "EML-1223",
		currentValue: "EML-1230",
		write: (value) => createEmlFixture(sentence("eml", value)),
	},
];

const embedderUrlFlag = process.argv.indexOf("--embedder-url");
const embedderUrl = embedderUrlFlag < 0 ? undefined : process.argv[embedderUrlFlag + 1];

const realConfigPath = join(homedir(), ".autorag", "config.json");
const realConfigBefore = shaOfIfExists(realConfigPath);

const tmpRoot = realpathSync(mkdtempSync(join(tmpdir(), "autorag-changed-source-qa-")));
const docs = join(tmpRoot, "docs");
const workspace = join(tmpRoot, "workspace");
const autoragHome = join(tmpRoot, ".autorag-home");
process.env.AUTORAG_HOME = autoragHome;
process.env.AUTORAG_CONFIG = join(autoragHome, "config.json");
mkdirSync(docs, { recursive: true });
mkdirSync(workspace, { recursive: true });
mkdirSync(autoragHome, { recursive: true });

let failures = 0;
function check(name: string, pass: boolean, detail?: string): void {
	if (!pass) failures += 1;
	console.log(`${pass ? "PASS" : "FAIL"}  ${name}${detail ? ` — ${detail}` : ""}`);
}

try {
	for (const scenario of scenarios) {
		writeFileSync(join(docs, scenario.file), await scenario.write(scenario.indexedValue, false));
	}

	const lite = new AutoRAGLite({
		searchPaths: [docs],
		workspacePath: workspace,
		memoryPath: join(autoragHome, "memory.json"),
		minSync: {
			autoInstall: false,
			...(embedderUrl === undefined
				? {}
				: {
						embedder: {
							id: "tei:Qwen/Qwen3-Embedding-0.6B",
							baseUrl: embedderUrl,
							dimension: 1024,
							batchSize: 32,
						},
					}),
		},
	});

	const refreshed = await lite.refresh(true, { methods: ["parsed", "minsync"] });
	check(
		"real parsed + minsync refresh succeeded (run `inl serve --idle-timeout 0` first)",
		refreshed.minsync?.ok === true,
		`written=${refreshed.written}`,
	);

	const parsedMirror = join(workspace, ".autorag", "parsed");
	check("the parsed mirror exists in the isolated workspace", existsSync(parsedMirror));
	const mirrorBefore = shaOfTree(parsedMirror);

	for (const scenario of scenarios) {
		writeFileSync(join(docs, scenario.file), await scenario.write(scenario.currentValue, true));
	}

	for (const scenario of scenarios) {
		const sourcePath = join(docs, scenario.file);
		const { results, diagnostics } = await lite.retrieve(`launch code for the ${scenario.format} plan`, { topK: 20 });
		const hit = results.find((result) => result.source === sourcePath && result.content.includes(scenario.currentValue));
		const staleHit = results.find(
			(result) => result.source === sourcePath && result.content.includes(scenario.indexedValue),
		);
		const changed = diagnostics.find((diagnostic) => diagnostic.code === "retrieval-source-changed");
		check(
			`${scenario.format}: retrieval evidence is the current passage`,
			hit !== undefined && staleHit === undefined && hit.metadata.sourceChange === "reread",
			`sourceChange=${String(results.find((result) => result.source === sourcePath)?.metadata.sourceChange)} retrieval-source-changed=${changed?.severity ?? "absent"}`,
		);

		const current = await executeMcpGrep(lite, { pattern: scenario.currentValue, path: sourcePath, literal: true }, false, []);
		const indexed = await executeMcpGrep(lite, { pattern: scenario.indexedValue, path: sourcePath, literal: true }, false, []);
		check(
			`${scenario.format}: grep finds the current value and no longer the indexed one`,
			current.ok && current.matchCount > 0 && indexed.ok && indexed.matchCount === 0,
			`current=${current.ok ? current.matchCount : current.errorCode} indexed=${indexed.ok ? indexed.matchCount : indexed.errorCode}`,
		);

		const grepLine = current.ok ? Number(/L(\d+):/.exec(current.output)?.[1]) : Number.NaN;
		const read = Number.isNaN(grepLine)
			? undefined
			: await executeMcpRead(lite, { path: sourcePath, offset: grepLine, limit: 1 });
		const lineStart = Number(hit?.metadata.lineNumber);
		const lineEnd = Number(hit?.metadata.lineEnd ?? hit?.metadata.lineNumber);
		check(
			`${scenario.format}: read at the grep L# returns the same line retrieval cites`,
			read?.ok === true &&
				read.content.includes(scenario.currentValue) &&
				read.sourceChange === "reread" &&
				lineStart <= grepLine &&
				grepLine <= lineEnd,
			`grep=L${grepLine} retrieval=L${lineStart}-L${lineEnd}`,
		);
		if (scenario.currentPage !== undefined) {
			check(
				`${scenario.format}: the page follows the page added before it`,
				read?.ok === true && read.pageStart === scenario.currentPage && hit?.metadata.pageEnd === scenario.currentPage,
				`read page=${read?.ok === true ? String(read.pageStart) : "none"} retrieval pages=${String(hit?.metadata.pageStart)}-${String(hit?.metadata.pageEnd)}`,
			);
		}
	}

	check("nothing under the parsed mirror was rewritten by the queries", shaOfTree(parsedMirror) === mirrorBefore);
} finally {
	rmSync(tmpRoot, { recursive: true, force: true });
}

const realConfigAfter = shaOfIfExists(realConfigPath);
check("real ~/.autorag/config.json untouched", realConfigBefore === realConfigAfter, `${realConfigBefore} === ${realConfigAfter}`);

if (failures > 0) {
	console.error(`\n${failures} check(s) failed.`);
	process.exit(1);
}
console.log("\nAll changed-source live QA checks passed.");
