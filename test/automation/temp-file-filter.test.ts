import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createManageAutomationsTool } from "../../src/agent/automation-tool.ts";
import {
	type Automation,
	type AutomationEvent,
	isExistingRegularFile,
	isInProgressDownloadOrTempFile,
	matchesAutomation,
	parseAutomations,
} from "../../src/automation/config.ts";
import {
	type AutomationSubscription,
	type AutomationWatcherBackend,
	startAutomationDaemon,
} from "../../src/automation/daemon.ts";
import { runRule } from "../../src/automation/dispatch.ts";
import type { AutomationRunRecord } from "../../src/automation/run.ts";

let root: string;
let home: string;
let downloads: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-temp-filter-"));
	home = join(root, "home");
	downloads = join(root, "Downloads");
	mkdirSync(home, { recursive: true });
	mkdirSync(downloads, { recursive: true });
});

afterEach(() => {
	vi.useRealTimers();
	rmSync(root, { recursive: true, force: true });
});

function parseRule(overrides: Record<string, unknown> = {}): Automation {
	const [rule] = parseAutomations(
		{
			automations: [
				{
					id: "sort-downloads",
					paths: [downloads],
					run: ["node", "-e", "0"],
					...overrides,
				},
			],
		},
		{ HOME: root },
	);
	return rule as Automation;
}

const TEMP_RELATIVE_PATHS = [
	"installer.dmg.crdownload",
	"REPORT.PDF.CRDOWNLOAD",
	"movie.mp4.download",
	"Archive.zip.download/Archive.zip",
	"Archive.zip.DOWNLOAD/inner/file.pdf",
	"backup.tar.gz.part",
	"backup.tar.gz.PART",
	"dataset.csv.partial",
	"package.iso.opdownload",
	"transfer.bin.filepart",
	"scratch.tmp",
	"SCRATCH.TMP",
	".DS_Store",
	".com.google.Chrome.x9K2mL",
	".~lock.contract.odt#",
	".Trash/report.pdf",
	"sub/.hidden/photo.png",
	"~$QuarterlyReport.docx",
	"sub/~$Budget.xlsx",
];

const NORMAL_RELATIVE_PATHS = [
	"report.pdf",
	"photo.png",
	"archive.zip",
	"nested/2026/invoice.pdf",
	"download-summary.pdf",
	"partner-agreement.docx",
	"template-guide.txt",
];

describe("isInProgressDownloadOrTempFile", () => {
	it("unconditionally flags every in-progress download, temp, dotfile, and Office lock path", () => {
		for (const rel of TEMP_RELATIVE_PATHS) {
			const full = join(downloads, rel);
			expect(isInProgressDownloadOrTempFile(full, downloads), `with root: ${rel}`).toBe(true);
			expect(isInProgressDownloadOrTempFile(rel), `relative: ${rel}`).toBe(true);
		}
	});

	it("allows normal completed files including names containing download/part/tmp substrings", () => {
		for (const rel of NORMAL_RELATIVE_PATHS) {
			const full = join(downloads, rel);
			expect(isInProgressDownloadOrTempFile(full, downloads), `with root: ${rel}`).toBe(false);
			expect(isInProgressDownloadOrTempFile(rel), `relative: ${rel}`).toBe(false);
		}
	});

	it("allows normal files inside a watched root that itself lives under a dot-directory", () => {
		const hiddenRoot = join(root, ".config", "inbox");
		mkdirSync(hiddenRoot, { recursive: true });
		expect(isInProgressDownloadOrTempFile(join(hiddenRoot, "report.pdf"), hiddenRoot)).toBe(false);
		expect(isInProgressDownloadOrTempFile(join(hiddenRoot, ".DS_Store"), hiddenRoot)).toBe(true);
		expect(isInProgressDownloadOrTempFile(join(hiddenRoot, "sub", ".hidden.pdf"), hiddenRoot)).toBe(true);
	});
});

describe("matchesAutomation unconditional temp-file exclusion", () => {
	it("blocks every temp/in-progress pattern even when a rule watches Downloads with wildcard or explicit temp include", () => {
		const wildcardRule = parseRule({ include: ["**"], exclude: [] });
		const starRule = parseRule({ include: ["*"], exclude: [] });
		const explicitTempRule = parseRule({
			include: ["**/*.crdownload", "**/*.download", "**/*.part", "**/*.tmp", "**/.*"],
			exclude: [],
		});

		for (const rule of [wildcardRule, starRule, explicitTempRule]) {
			for (const rel of TEMP_RELATIVE_PATHS) {
				expect(matchesAutomation(rule, downloads, { type: "create", path: join(downloads, rel) }), rel).toBe(false);
				expect(matchesAutomation(rule, downloads, { type: "update", path: join(downloads, rel) }), rel).toBe(false);
			}
		}

		for (const rel of NORMAL_RELATIVE_PATHS) {
			expect(matchesAutomation(wildcardRule, downloads, { type: "create", path: join(downloads, rel) }), rel).toBe(
				true,
			);
		}
	});
});

describe("isExistingRegularFile and daemon runtime gate", () => {
	it("distinguishes existing regular files from directories and missing paths", () => {
		const file = join(downloads, "report.pdf");
		const dir = join(downloads, "PDFs");
		writeFileSync(file, "%PDF-1.4\n");
		mkdirSync(dir, { recursive: true });

		expect(isExistingRegularFile(file)).toBe(true);
		expect(isExistingRegularFile(dir)).toBe(false);
		expect(isExistingRegularFile(join(downloads, "vanished.pdf"))).toBe(false);
	});

	it("drops temp files, directories, and vanished create/update targets at daemon fire time while passing real files and deletes", async () => {
		vi.useFakeTimers();
		writeFileSync(
			join(home, "automations.json"),
			JSON.stringify({
				automations: [
					{
						id: "dl",
						paths: [downloads],
						events: ["create", "update", "delete"],
						include: ["**"],
						debounceMs: 50,
						run: ["node", "-e", "0"],
					},
				],
			}),
		);

		const handlers = new Map<string, (events: readonly AutomationEvent[]) => void>();
		const backend: AutomationWatcherBackend = async (dir, onEvents): Promise<AutomationSubscription> => {
			handlers.set(dir, onEvents);
			return { unsubscribe: async () => void handlers.delete(dir) };
		};

		const batches: Array<readonly AutomationEvent[]> = [];
		const daemon = await startAutomationDaemon({
			home,
			watcher: backend,
			verifyRegularFiles: true,
			runner: async (automation, evs): Promise<AutomationRunRecord> => {
				batches.push(evs);
				return {
					id: automation.id,
					startedAt: new Date().toISOString(),
					durationMs: 1,
					eventCount: evs.length,
					filesOverflow: false,
					exitCode: 0,
					signal: null,
					timedOut: false,
					stdout: "",
					stderr: "",
				};
			},
		});

		try {
			const realPdf = join(downloads, "report.pdf");
			const realPng = join(downloads, "photo.png");
			const realZip = join(downloads, "archive.zip");
			const createdDir = join(downloads, "Sorted");
			const vanished = join(downloads, "vanished.pdf");
			const deletedNormal = join(downloads, "old.pdf");

			writeFileSync(realPdf, "pdf");
			writeFileSync(realPng, "png");
			writeFileSync(realZip, "zip");
			mkdirSync(createdDir, { recursive: true });

			const emit = handlers.get(downloads);
			expect(emit).toBeDefined();

			emit?.([
				...TEMP_RELATIVE_PATHS.map((rel) => ({ type: "create" as const, path: join(downloads, rel) })),
				{ type: "create", path: createdDir },
				{ type: "create", path: vanished },
			]);
			await vi.advanceTimersByTimeAsync(100);
			expect(batches).toHaveLength(0);

			emit?.([
				{ type: "create", path: join(downloads, "movie.mp4.crdownload") },
				{ type: "create", path: realPdf },
				{ type: "update", path: realPng },
				{ type: "create", path: realZip },
				{ type: "delete", path: deletedNormal },
			]);
			await vi.advanceTimersByTimeAsync(100);
			expect(batches).toHaveLength(1);
			expect(batches[0]).toEqual([
				{ type: "create", path: realPdf },
				{ type: "update", path: realPng },
				{ type: "create", path: realZip },
				{ type: "delete", path: deletedNormal },
			]);
		} finally {
			await daemon.stop();
		}
	});
});

describe("runRule and manage_automations defense-in-depth", () => {
	it("never spawns the command when runRule receives only temp/in-progress events, and strips them from mixed batches", async () => {
		const marker = join(root, "ran.txt");
		const script = join(root, "record.mjs");
		writeFileSync(
			script,
			`import { writeFileSync } from "node:fs";
let s = "";
for await (const c of process.stdin) s += c;
writeFileSync(${JSON.stringify(marker)}, s.trim());`,
		);
		const rule = parseRule({ run: ["node", script] });

		const skipped = await runRule(
			rule,
			[
				{ type: "create", path: join(downloads, "file.pdf.crdownload") },
				{ type: "create", path: join(downloads, "file.pdf.download") },
				{ type: "create", path: join(downloads, "~$doc.docx") },
				{ type: "create", path: join(downloads, ".DS_Store") },
			],
			{ home },
		);
		expect(skipped.eventCount).toBe(0);
		expect(existsSync(marker)).toBe(false);

		const normalPath = join(downloads, "report.pdf");
		const ran = await runRule(
			rule,
			[
				{ type: "create", path: join(downloads, "a.part") },
				{ type: "create", path: normalPath },
				{ type: "create", path: join(downloads, "b.opdownload") },
			],
			{ home },
		);
		expect(ran.exitCode).toBe(0);
		expect(ran.eventCount).toBe(1);
		expect(JSON.parse(readFileSync(marker, "utf8"))).toEqual([{ type: "create", path: normalPath }]);
	});

	it("manage_automations run skips execution when all supplied test events are temp/in-progress files", async () => {
		const marker = join(root, "tool-ran.txt");
		const script = join(root, "touch.mjs");
		writeFileSync(script, `import { writeFileSync } from "node:fs"; writeFileSync(${JSON.stringify(marker)}, "1");`);

		const tool = createManageAutomationsTool({ home, env: { HOME: root, PATH: process.env.PATH } });
		await tool.execute("c1", {
			action: "save",
			id: "watch-dl",
			automation: { paths: [downloads], include: ["**"], run: ["node", script] },
		} as never);

		const res = await tool.execute("c2", {
			action: "run",
			id: "watch-dl",
			events: [
				{ type: "create", path: join(downloads, "video.mp4.crdownload") },
				{ type: "create", path: join(downloads, "archive.zip.download") },
			],
		} as never);
		const text = res.content.map((p) => (p.type === "text" ? p.text : "")).join("\n");
		expect(text).toContain("Skipped automation watch-dl");
		expect(existsSync(marker)).toBe(false);
	});
});
