import assert from "node:assert/strict";
import { mkdtemp, mkdir, writeFile, rm, copyFile } from "node:fs/promises";
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { Client } from "@modelcontextprotocol/client";
import { StdioClientTransport } from "@modelcontextprotocol/client/stdio";
import { startCanvas } from "./canvas-fixture.mjs";

const serve = process.argv.includes("--serve");
const portArg = process.argv.find((v) => v.startsWith("--port="));
const lms = await startCanvas(portArg ? Number(portArg.slice(7)) : serve ? 43127 : 0);
const root = await mkdtemp(join(tmpdir(), "autorag-canvas-"));
const config = join(root, "config.json");
const exe = fileURLToPath(new URL("../../src/mcp/index.ts", import.meta.url));
const fixtureNow = Date.parse("2026-12-10T14:00:00+09:00");
const freeze = "data:text/javascript," + encodeURIComponent("Date.now=()=>" + fixtureNow);
const tool = "autorag.search_datasource_canvas";
const env = {
	...process.env,
	AUTORAG_HOME: root,
	AUTORAG_CONFIG: config,
	CANVAS_DEMO_TOKEN: "public-fixture",
	AUTORAG_MCP_AGENT: "0",
	AUTORAG_MCP_READ_ONLY: "0",
	AUTORAG_MCP_TOOLS: tool + ",autorag.refresh,autorag.search.files",
};
let client;
async function connect(readOnly) {
	const transport = new StdioClientTransport({
		command: process.execPath,
		args: ["--import", freeze, exe],
		env: { ...env, AUTORAG_MCP_READ_ONLY: readOnly ? "1" : "0" },
		stderr: "pipe",
	});
	const next = new Client({ name: "canvas-student-qa", version: "1.0.0" });
	transport.stderr?.on("data", (data) => process.stderr.write(data));
	await next.connect(transport);
	return next;
}
async function call(name, args) {
	const r = await client.callTool({ name, arguments: args }, { timeout: 180000 });
	if (r.isError) throw new Error(JSON.stringify(r.content));
	return r.structuredContent ?? JSON.parse(r.content[0].text);
}
async function refresh() {
	const result = await call("autorag.refresh", { methods: ["parsed", "datasources"] });
	if (process.env.CANVAS_QA_DEBUG) console.log(JSON.stringify(result));
}
const weeklyQ = "이번 주에 아직 안 낸 과제 뭐 있어?";
const pdfQ = "그 과제에서 쓰는 B+ 트리 삽입을 설명한 강의자료 찾아줘.";
const gradingQ = "이번 학기 과목별로 출석이 들어가? 중간·기말 비율도 비교해줘.";
const search = (query, extra = {}) => call(tool, { query, ...extra });
async function runFixture() {
	try {
		const docs = join(root, "docs");
		await mkdir(docs);
		for (const [course, assignment] of [
			["DB", "101-1101"],
			["ML", "202-2201"],
		]) {
			await mkdir(join(docs, course));
			await copyFile(
				new URL("../../test/fixtures/canvas/report-" + assignment + ".pdf", import.meta.url),
				join(docs, course, "인덱스 프로젝트.pdf"),
			);
		}
		await writeFile(
			config,
			JSON.stringify({
				workspacePath: root,
				searchPaths: [docs],
				memoryPath: join(root, "memory.json"),
				minSync: { autoInstall: false },
				datasources: {
					canvas: { connector: { baseUrl: lms.origin, tokenEnv: "CANVAS_DEMO_TOKEN" } },
				},
			}),
		);
		client = await connect(false);
		await refresh();
		await client.close();
		client = await connect(true);
		const names = (await client.listTools()).tools.map((t) => t.name);
		assert.deepEqual(names.sort(), ["autorag.search.files", tool]);
		if (process.argv.includes("--record")) {
			const args = [
				"exec",
				"--ignore-user-config",
				"--ephemeral",
				"--skip-git-repo-check",
				"-s",
				"read-only",
				"-C",
				docs,
				"-c",
				'mcp_servers.canvas_lms_demo.command="node"',
				"-c",
				"mcp_servers.canvas_lms_demo.args=" + JSON.stringify(["--import", freeze, exe.replaceAll("\\", "/")]),
				"-c",
				'mcp_servers.canvas_lms_demo.env_vars=["AUTORAG_CONFIG","AUTORAG_HOME","CANVAS_DEMO_TOKEN","AUTORAG_MCP_READ_ONLY","AUTORAG_MCP_TOOLS","PATH"]',
				"-c",
				"mcp_servers.canvas_lms_demo.startup_timeout_sec=120",
				"-c",
				"mcp_servers.canvas_lms_demo.tool_timeout_sec=180",
				"--json",
				"공개 가상 수업 시연입니다. 연결된 MCP 서버 canvas_lms_demo의 정확한 도구 이름은 autorag.search_datasource_canvas입니다. 도구 검색이 필요하면 먼저 그 이름을 검색하세요. 이 도구를 사용해 다음 세 질문을 각각 조회하세요. 첫 질문의 과목 문맥을 두 번째 질문에 사용하세요. 한국어로 원문 링크, 근거, 미확인을 표시하세요. " +
					[weeklyQ, pdfQ, gradingQ].join(" "),
			];
			const demoEnv = { ...env, AUTORAG_MCP_READ_ONLY: "1", AUTORAG_MCP_TOOLS: tool + ",autorag.search.files" };
			delete demoEnv.CANVAS_TOKEN;
			console.log([weeklyQ, pdfQ, gradingQ].join("\n"));
			const host = spawn(process.env.CANVAS_DEMO_CODEX ?? "codex", args, {
				env: demoEnv,
				stdio: ["ignore", "pipe", "pipe"],
				windowsHide: true,
			});
			let errors = "";
			const trace = [];
			const messages = [];
			host.stderr.on("data", (b) => {
				errors = (errors + b.toString()).slice(-2000);
			});
			const ended = new Promise((resolve, reject) => {
				host.once("error", reject);
				host.once("close", resolve);
			});
			const events = createInterface({ input: host.stdout, crlfDelay: Infinity });
			for await (const line of events) {
				const e = JSON.parse(line);
				if (e.type === "item.completed" && e.item.type === "mcp_tool_call") {
					trace.push({ tool: e.item.tool, query: e.item.arguments?.query, status: e.item.status });
					console.log("MCP", e.item.tool, e.item.arguments?.query);
				}
				if (e.type === "item.completed" && e.item.type === "agent_message") {
					messages.push(e.item.text);
					console.log("\n" + e.item.text + "\n");
				}
			}
			if ((await ended) !== 0) throw new Error("Codex CLI demo failed: " + errors);
			const answer = messages.join("\n");
			const expectedLinks = [
				"/courses/101/assignments/1101",
				"/courses/101/assignments/1102",
				"/courses/101/files/701",
				"/courses/101/discussion_topics/301",
				"/courses/202/discussion_topics/302",
			];
			if (
				trace.filter((item) => item.tool === tool && item.status === "completed").length < 3 ||
				!expectedLinks.every((path) => answer.includes(lms.origin + path))
			) {
				throw new Error("Codex did not complete all three Canvas lookups and citations. " + errors);
			}
			console.log("원문 링크를 열 수 있습니다. 종료하려면 Enter를 누르세요.");
			const transcript = process.argv.find((a) => a.startsWith("--output="));
			if (transcript)
				await writeFile(transcript.slice(9), JSON.stringify({ origin: lms.origin, trace, messages }, null, 2));
			if (process.stdin.isTTY) {
				process.stdin.resume();
				await new Promise((resolve) => process.stdin.once("data", resolve));
				process.stdin.pause();
			}
			return;
		}
		const weekly = await search(weeklyQ, { topK: 1 });
		for (const [question, range, ids] of [
			["다음 주에 있는 과제 알려줘", "next_week", [1106]],
			["이번 주랑 다음 주에 있는 과제 알려줘", "this_and_next_week", [1101,1102,1106]],
			["아직 안 낸 과제 총 뭐뭐 있어?", "all_pending", [1104,1101,1102,1106,1103]],
		]) {
			const result = (await search(question, {topK:1})).results[0].metadata;
			assert.equal(result.range, range);
			assert.equal(result.total, ids.length);
			assert.deepEqual(result.items.map(a => a.id), ids);
		}
		const pdf = await search(pdfQ);
		const pptx = await search("버킷 오버플로 예시");
		const policies = await search(gradingQ);
		const narrowed = await search("경사하강법", { scope: "/canvas/default/courses/202/**" });
		assert.deepEqual(
			narrowed.results.map((r) => [r.metadata.courseId, r.metadata.fileId]),
			[["202", 702]],
		);
		const report = { origin: lms.origin, tools: names, weekly, pdf, pptx, policies, narrowed };
		const meta = weekly.results[0]?.metadata;
		assert.ok(meta, JSON.stringify(weekly));
		assert.equal(meta.asOf, "2026-12-10T05:00:00.000Z");
		assert.deepEqual(
			meta.items.map((a) => [a.courseId, a.id, a.due, a.url]),
			[
				["101", 1101, "2026-12-12T23:59:00+09:00", lms.origin + "/courses/101/assignments/1101"],
				["101", 1102, "2026-12-13T23:59:00+09:00", lms.origin + "/courses/101/assignments/1102"],
			],
		);
		assert.deepEqual(meta.groups, { overdue: 1, undated: 1 });
		assert.equal(meta.complete, true);
		assert.equal(meta.total, 2);
		const draft = await call("autorag.search.files", {
			query: meta.items[0].title,
			root: join(docs, "DB"),
			kind: "files",
		});
		const candidates = draft.results.map((r) => r.path);
		assert.deepEqual(candidates, [join(docs, "DB", "인덱스 프로젝트.pdf")], JSON.stringify(draft));
		report.localCandidate = { path: candidates[0], assignment: meta.items[0].url, backend: draft.backend };
		const mapFiles = (r) =>
			r.results
				.filter((x) => x.metadata.kind === "file")
				.map((x) => [x.metadata.courseId, x.metadata.fileId, x.metadata.url]);
		assert.deepEqual(mapFiles(pdf), [["101", 701, lms.origin + "/courses/101/files/701"]], JSON.stringify(pdf));
		assert.deepEqual(mapFiles(pptx), [["101", 801, lms.origin + "/courses/101/files/801"]], JSON.stringify(pptx));
		const absentSymbol = await search("C++ 경사하강법");
		assert.deepEqual(mapFiles(absentSymbol), []);
		const policy = (id) => policies.results.find((r) => r.metadata.courseId === id)?.metadata;
		const db = policy("101"),
			ml = policy("202");
		assert.ok(db && ml, JSON.stringify(policies));
		for (const [field, expected, ref] of [
			["attendance", 10, "assignments/syllabus"],
			["assignments", 20, "assignments/syllabus"],
			["midterm", 25, "files/911"],
			["final", 45, "files/911"],
		]) {
			const evidence = db.weights[field];
			assert.equal(evidence.percent, expected, JSON.stringify(db));
			assert.equal(evidence.source.url, lms.origin + "/courses/101/" + ref);
			if (ref === "files/911") {
				assert.equal(evidence.source.parentUrl, lms.origin + "/courses/101/discussion_topics/301");
				assert.equal(evidence.source.date, "2026-10-15T00:00:00Z");
			}
		}
		for (const field of ["attendance", "midterm", "final"]) assert.equal(ml.weights[field].percent, null);
		assert.equal(ml.absenceRules[0].url, lms.origin + "/courses/202/discussion_topics/302");
		const links = new Set([
			...meta.items.map((x) => x.url),
			...mapFiles(pdf).map((x) => x[2]),
			...mapFiles(pptx).map((x) => x[2]),
			...db.evidence.flatMap((e) => [e.url, e.parentUrl].filter(Boolean)),
			ml.absenceRules[0].url,
		]);
		for (const link of links) {
			const res = await fetch(link);
			assert.equal(res.status, 200, link);
			await res.body.cancel();
		}
		console.log(
			JSON.stringify(
				{
					origin: lms.origin,
					tools: names,
					weekly: meta,
					pdf: pdf.results.map((x) => ({ source: x.metadata.url, passage: x.content, page: x.metadata.page })),
					pptx: pptx.results.map((x) => ({ source: x.metadata.url, passage: x.content, page: x.metadata.page })),
					grading: [db, ml].map((p) => ({
						course: p.course,
						weights: Object.fromEntries(
							Object.entries(p.weights).map(([k, v]) => [k, [v.percent, v.source?.url ?? null]]),
						),
						absence: p.absenceRules,
					})),
					verifiedLinks: [...links],
					localCandidate: report.localCandidate,
				},
				null,
				2,
			),
		);
		lms.state.fault = true;
		const partial = await search(weeklyQ);
		assert.equal(partial.results[0].metadata.complete, false);
		assert.deepEqual(partial.results[0].metadata.checked, ["101"]);
		assert.equal(partial.results[0].metadata.total, null);
		assert.equal(partial.results[0].metadata.displayed, 2);
		lms.state.auth = true;
		const auth = await search(weeklyQ);
		assert.equal(auth.results.length, 0);
		assert.match(JSON.stringify(auth.unsearched), /401/);
		lms.state.auth = false;
		await client.close();
		client = await connect(false);
		await refresh();
		const spreadsheet = await search("grading");
		assert.ok(
			spreadsheet.results.some((r) =>
				r.metadata.weights?.attendance?.evidence?.some(
					(e) => e.percent === 10 && e.source.url === lms.origin + "/courses/101/files/912",
				),
			),
		);
		const unreadable = await search("버킷 오버플로");
		assert.ok(
			unreadable.results.some((r) =>
				r.metadata.issues?.some((i) => i.includes("/courses/101/files/801") && i.includes("403")),
			),
			JSON.stringify(unreadable),
		);
		lms.state.fault = false;
		const output = process.argv.find((a) => a.startsWith("--output="));
		if (output) await writeFile(output.slice(9), JSON.stringify({ ...report, partial, auth, unreadable }, null, 2));
		console.log(
			"PASS: Canvas stdio discovery, assignment set, citations, files, partial course, failed attachment, expired token",
		);
		if (serve) {
			await refresh();
			console.log("Canvas fixture running. In another PowerShell:");
			console.log(
				"$env:AUTORAG_CONFIG = '" +
					config +
					"'\n$env:AUTORAG_HOME = '" +
					root +
					"'\n$env:CANVAS_DEMO_TOKEN = 'public-fixture'\n$env:AUTORAG_MCP_READ_ONLY = '1'",
			);
			console.log(
				'codex -c \'mcp_servers.canvas_lms_demo.command="node"\' -c \'mcp_servers.canvas_lms_demo.args=["--import","' +
					freeze +
					'","' +
					exe.replaceAll("\\", "/") +
					'"]\' -c \'mcp_servers.canvas_lms_demo.env_vars=["AUTORAG_CONFIG","AUTORAG_HOME","CANVAS_DEMO_TOKEN","AUTORAG_MCP_READ_ONLY"]\'',
			);
			await new Promise((resolve) => process.once("SIGINT", resolve));
		}
	} finally {
		await client?.close();
		await lms.close();
		await rm(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
	}
}
await runFixture();
