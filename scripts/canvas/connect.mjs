import { mkdir, mkdtemp, writeFile, rename, link, copyFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { homedir } from "node:os";
import { createInterface } from "node:readline/promises";
import { fileURLToPath } from "node:url";
import { Client } from "@modelcontextprotocol/client";
import { StdioClientTransport } from "@modelcontextprotocol/client/stdio";
import { lookupMinSyncInPath } from "../../src/minsync/binary.ts";
import { CanvasClient } from "../../src/datasource/skills/canvas/client.ts";
import { ensureMinSyncBinary, executableName } from "../../src/minsync/installer.ts";

const receiptArg = process.argv.find((a) => a.startsWith("--receipt="));
const receiptFile = receiptArg ? resolve(receiptArg.slice(10)) : process.env.CANVAS_CONNECTION_RESULT;
const summaryArg = process.argv.find((a) => a.startsWith("--summary="));
const summaryFile = summaryArg ? resolve(summaryArg.slice(10)) : undefined;
const summary = { status: "starting", stage: "configuration", courseCount: 0 };
async function save() {
	if (!summaryFile) return;
	await writeFile(summaryFile + ".tmp", JSON.stringify(summary, null, 2));
	await rename(summaryFile + ".tmp", summaryFile);
}
async function run() {
	if (!process.env.CANVAS_TOKEN) throw new Error("이 PowerShell 창에 CANVAS_TOKEN을 먼저 설정하세요.");
	const local = join(process.env.LOCALAPPDATA ?? homedir(), "AutoRAG-Canvas");
	let input = process.env.CANVAS_BASE_URL;
	if (!input) {
		const prompt = createInterface({ input: process.stdin, output: process.stdout });
		try {
			input = await prompt.question("Canvas 학교 주소: ");
		} finally {
			prompt.close();
		}
	}
	const { origin } = new URL(input);

	summary.stage = "discovery";
	await save();
	const ids = await new CanvasClient({ baseUrl: origin }).courseIds();
	summary.courseCount = ids.length;
	console.log("자동으로 찾은 수강 과목 수:", ids.length);
	await mkdir(local, { recursive: true });
	const root = await mkdtemp(join(local, "school-"));
	const docs = join(root, "documents");
	await mkdir(docs);
	const config = join(root, "config.json");
	await writeFile(
		config,
		JSON.stringify(
			{
				workspacePath: root,
				memoryPath: join(root, "memory.json"),
				searchPaths: [process.env.CANVAS_DOCUMENT_ROOT || docs],
				minSync: { autoInstall: false },
				datasources: { canvas: { connector: { baseUrl: origin, tokenEnv: "CANVAS_TOKEN" } } },
			},
			null,
			2,
		),
	);
	const binArg = process.argv.find((a) => a.startsWith("--minsync-dir="));
	const installed = lookupMinSyncInPath(process.env);
	const bin = binArg
		? resolve(binArg.slice(14))
		: installed
			? dirname(installed)
			: dirname((await ensureMinSyncBinary({ root: join(local, "tools") })).binaryPath);
	const cacheBin = join(root, ".autorag", "bin");
	await mkdir(cacheBin, { recursive: true });
	const executable = executableName(process.platform);
	const source = join(bin, executable);
	const destination = join(cacheBin, executable);
	try {
		await link(source, destination);
	} catch {
		await copyFile(source, destination);
	}
	const entry = fileURLToPath(new URL("../../src/mcp/index.ts", import.meta.url));
	const tool = "autorag.search_datasource_canvas";
	const env = {
		...process.env,

		AUTORAG_HOME: root,
		AUTORAG_CONFIG: config,
		AUTORAG_MCP_AGENT: "0",
		AUTORAG_MCP_TOOLS: tool + ",autorag.refresh",
	};
	let client;
	async function connect(readOnly) {
		const transport = new StdioClientTransport({
			command: process.execPath,
			args: [entry],
			env: { ...env, AUTORAG_MCP_READ_ONLY: readOnly ? "1" : "0" },
			stderr: "pipe",
		});
		client = new Client({ name: "canvas-student-local", version: "1.0.0" });
		transport.stderr?.resume();
		await client.connect(transport);
	}
	async function call(name, args) {
		const r = await client.callTool({ name, arguments: args }, { timeout: 1800000 });
		if (r.isError) throw new Error(r.content[0]?.text ?? "MCP tool error");
		return r.structuredContent ?? JSON.parse(r.content[0].text);
	}
	try {
		summary.stage = "refresh";
		await save();
		console.log("선택한 과목의 자료와 공지를 로컬 인덱스에서 준비합니다. 파일이 많은 과목은 시간이 걸립니다.");
		await connect(false);
		const indexed = await call("autorag.refresh", { methods: ["parsed", "datasources"] });
		const lane = indexed.datasources?.find((s) => s.skill === "canvas");
		summary.index = {
			ok: lane?.ok === true,
			chunks: lane?.chunkCount ?? 0,
			diagnostics: lane?.diagnostics?.map((d) => d.code) ?? [],
		};
		await client.close();
		summary.stage = "queries";
		await save();
		await connect(true);
		summary.discovered = (await client.listTools()).tools.some((t) => t.name === tool);
		if (!summary.discovered) throw new Error("Canvas tool missing");
		if (!summary.index.ok) throw new Error(lane?.message ?? "Canvas index unavailable");
		const prepared = { root, origin, courseCount: ids.length };
		if (!process.argv.includes("--verify")) {
			summary.status = "connected";
			summary.stage = "finished";
			return prepared;
		}
		const results = {};
		for (const [kind, query] of Object.entries({
			weekly: "이번 주에 아직 안 낸 과제 뭐 있어?",
			material: "그 과제에서 쓰는 B+ 트리 삽입을 설명한 강의자료 찾아줘.",
			grading: "이번 학기 과목별로 출석이 들어가? 중간·기말 비율도 비교해줘.",
		})) {
			results[kind] = await call(tool, { query, topK: Math.min(100, Math.max(8, ids.length)) });
		}
		const valid = (s, pattern) => {
			try {
				const u = new URL(s);
				const ref = u.pathname.match(pattern);
				return u.origin === origin && !u.search && !u.hash && ref && ids.includes(ref[1]);
			} catch {
				return false;
			}
		};
		const w = results.weekly.results[0]?.metadata;
		const files = results.material.results.filter((r) => r.metadata.kind === "file");
		const policies = results.grading.results.filter((r) => r.metadata.kind === "policy");
		summary.weekly = {
			complete: w?.complete === true,
			checked: w?.checked?.length ?? 0,
			remaining: w?.total ?? null,
			linkErrors: w?.items?.filter((x) => !valid(x.url, /^\/courses\/(\d+)\/assignments\/\d+$/)).length ?? null,
		};
		summary.material = {
			matches: files.length,
			linkErrors: files.filter((x) => !valid(x.metadata.url, /^\/courses\/(\d+)\/files\/\d+$/)).length,
		};
		summary.grading = {
			courses: policies.length,
			withEvidence: policies.filter((p) => p.metadata.evidence.length > 0).length,
			partialCourses: policies.filter((p) => p.metadata.issues.length > 0).length,
		};
		summary.httpErrors = [
			...new Set(
				JSON.stringify([w?.issues, policies.map((p) => p.metadata.issues), lane?.diagnostics]).match(
					/HTTP (?:401|403|404|429|5\d\d)/g,
				) ?? [],
			),
		];
		summary.status =
			summary.index.ok && w?.complete && policies.length === ids.length && !summary.grading.partialCourses
				? "queried"
				: "partial";
		summary.stage = "finished";
		await writeFile(join(root, "answers.json"), JSON.stringify(results, null, 2));
		console.log("학교 계정의 전체 응답과 링크는 이 PC에서만 확인하세요:", join(root, "answers.json"));
		console.log("다음 Codex 세션용 AUTORAG_CONFIG:", config);

		console.log(JSON.stringify(summary, null, 2));
		return prepared;
	} finally {
		await client?.close();
	}
}
try {
	const prepared = await run();
	if (receiptFile) await writeFile(receiptFile, JSON.stringify(prepared));
} catch (error) {
	summary.status = "failed";
	summary.errorCode =
		typeof error?.code === "number" || /^E[A-Z]+$/.test(String(error?.code)) ? error.code : "operation-failed";
	summary.httpErrors = String(error).match(/HTTP (?:401|403|404|429|5\d\d)/g) ?? [];
	console.error(error instanceof Error ? error.message : "Local verification failed");
	process.exitCode = 1;
} finally {
	await save();
}
