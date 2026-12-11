import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { performance } from "node:perf_hooks";
import { parseArgs } from "node:util";
import { AutoRAGLite } from "../../src/core.ts";
import { executeMcpGrep, executeMcpRead } from "../../src/mcp/mirror-tools.ts";
import { createDocxFixture, createPptxFixture, createXlsxFixture } from "../fixtures/document-formats.ts";
import { createMultiPagePdfBuffer } from "../fixtures/minimal-pdf.ts";

const { values } = parseArgs({
	options: {
		docs: { type: "string", default: "40" },
		rounds: { type: "string", default: "5" },
	},
});

const FORMATS = ["txt", "pdf", "docx", "xlsx", "pptx"] as const;
type Format = (typeof FORMATS)[number];

const totalDocs = Math.max(FORMATS.length, Number(values.docs));
const rounds = Math.max(1, Number(values.rounds));

const tmpRoot = realpathSync(mkdtempSync(join(tmpdir(), "autorag-changed-source-bench-")));
const docs = join(tmpRoot, "docs");
const workspace = join(tmpRoot, "workspace");
const autoragHome = join(tmpRoot, ".autorag-home");
process.env.AUTORAG_HOME = autoragHome;
process.env.AUTORAG_CONFIG = join(autoragHome, "config.json");
mkdirSync(docs, { recursive: true });
mkdirSync(workspace, { recursive: true });
mkdirSync(autoragHome, { recursive: true });

const formatOf = (index: number): Format => FORMATS[index % FORMATS.length] as Format;
const pathOf = (index: number): string => join(docs, `doc-${String(index).padStart(3, "0")}.${formatOf(index)}`);

async function bytesOf(index: number, revision: number): Promise<Buffer | string> {
	const text = `Ticket code BENCH-${index}-R${revision} for the regional rollout.`;
	switch (formatOf(index)) {
		case "txt":
			return `# Rollout ${index}\n\n${text}\n`;
		case "pdf":
			return createMultiPagePdfBuffer([[`Rollout ${index}`], [`Ticket Code BENCH-${index}-R${revision}`]]);
		case "docx":
			return createDocxFixture(text);
		case "xlsx":
			return createXlsxFixture(text);
		case "pptx":
			return createPptxFixture(text);
	}
}

function median(samples: readonly number[]): number {
	const sorted = [...samples].sort((a, b) => a - b);
	return sorted[Math.floor(sorted.length / 2)] ?? 0;
}

async function timed(run: () => Promise<unknown>): Promise<number> {
	const started = performance.now();
	await run();
	return performance.now() - started;
}

try {
	for (let index = 0; index < totalDocs; index += 1) writeFileSync(pathOf(index), await bytesOf(index, 0));

	const lite = new AutoRAGLite({
		searchPaths: [docs],
		workspacePath: workspace,
		memoryPath: join(autoragHome, "memory.json"),
		minSync: { autoInstall: false, embedder: { id: "none" } },
	});
	const refreshed = await lite.refresh(true, { methods: ["parsed", "minsync"] });
	if (refreshed.minsync?.ok !== true) throw new Error(`refresh failed: ${JSON.stringify(refreshed.minsync)}`);

	const folderGrep = () =>
		executeMcpGrep(lite, { pattern: "BENCH-", path: docs, literal: true, limit: 1000 }, false, []);

	console.log(`documents: ${totalDocs} (${FORMATS.join(", ")}), repeat rounds per row: ${rounds}`);
	console.log("\nfolder grep, by number of documents changed since the refresh");
	console.log("changed | first ms | repeat median ms | matches");
	let revision = 0;
	for (const changedCount of [0, Math.ceil(totalDocs / 4), Math.ceil(totalDocs / 2), totalDocs]) {
		revision += 1;
		for (let index = 0; index < changedCount; index += 1)
			writeFileSync(pathOf(index), await bytesOf(index, revision));
		let matches = 0;
		const run = async (): Promise<void> => {
			const response = await folderGrep();
			matches = response.ok ? response.matchCount : -1;
		};
		const first = await timed(run);
		const repeats: number[] = [];
		for (let round = 0; round < rounds; round += 1) repeats.push(await timed(run));
		console.log(
			`${String(changedCount).padStart(7)} | ${first.toFixed(1).padStart(8)} | ${median(repeats).toFixed(1).padStart(16)} | ${matches}`,
		);
	}

	console.log("\nread of one document right after it changed, by format");
	console.log("format | median ms");
	for (const format of FORMATS) {
		const index = FORMATS.indexOf(format);
		const samples: number[] = [];
		for (let round = 0; round < rounds; round += 1) {
			revision += 1;
			writeFileSync(pathOf(index), await bytesOf(index, revision));
			let content = "";
			samples.push(
				await timed(async () => {
					const response = await executeMcpRead(lite, { path: pathOf(index) });
					content = response.ok ? response.content : "";
				}),
			);
			if (!content.includes(`BENCH-${index}-R${revision}`))
				throw new Error(`${format} read did not return revision ${revision}`);
		}
		console.log(`${format.padEnd(6)} | ${median(samples).toFixed(1).padStart(9)}`);
	}
} finally {
	rmSync(tmpRoot, { recursive: true, force: true });
}
