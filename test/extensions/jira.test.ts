import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdtempSync, rmSync } from "node:fs";
import { createServer, type Server } from "node:http";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
	buildExtensionDatasourceSkills,
	configureExtension,
	createExtensionSecretManager,
	createMemorySecretStore,
	healthcheckExtension,
	installExtensionFromLocal,
	setExtensionSecretValue,
} from "../../src/extensions/index.ts";

const TOKEN = "ATATT3xFfGF0-fake-token-for-tests";
const EMAIL = "minji@example.com";
const AUTHORIZATION = `Basic ${Buffer.from(`${EMAIL}:${TOKEN}`).toString("base64")}`;
const CLOUD_ID = "11111111-2222-3333-4444-555555555555";
const GATEWAY = `/ex/jira/${CLOUD_ID}`;

type Json = Record<string, unknown>;
interface Reply {
	readonly status?: number;
	readonly headers?: Record<string, string>;
	readonly body: unknown;
}
interface Call {
	readonly method: string;
	readonly path: string;
	readonly query: URLSearchParams;
	readonly body: Json;
}
type Handler = (call: Call) => Reply;

const tempDirs: string[] = [];
const servers: Server[] = [];

function makeTempDir(prefix: string): string {
	const dir = mkdtempSync(join(tmpdir(), prefix));
	tempDirs.push(dir);
	return dir;
}

function paragraph(...content: Json[]): Json {
	return { type: "paragraph", content };
}

function text(value: string, marks?: Json[]): Json {
	return { type: "text", text: value, ...(marks ? { marks } : {}) };
}

function doc(...content: Json[]): Json {
	return { type: "doc", version: 1, content };
}

function user(displayName: string): Json {
	return { accountId: `id-${displayName}`, displayName, emailAddress: "private@example.com" };
}

function comment(id: number, body: string, extra: Json = {}): Json {
	return {
		id: String(id),
		author: user("Jun"),
		body: doc(paragraph(text(body))),
		created: new Date(Date.UTC(2026, 11, 1) + id * 60_000).toISOString().replace("Z", "+0000"),
		jsdPublic: true,
		...extra,
	};
}

function issue(id: number, summary: string, fields: Json = {}): Json {
	return {
		id: String(10_000 + id),
		key: `KAN-${id}`,
		fields: {
			summary,
			description: null,
			status: { name: "In Progress", statusCategory: { key: "indeterminate" } },
			assignee: user("Minji"),
			reporter: user("Jun"),
			priority: { name: "High" },
			issuetype: { name: "Task", hierarchyLevel: 0 },
			labels: [],
			duedate: null,
			created: "2026-12-01T09:00:00.000+0900",
			updated: "2026-12-02T09:00:00.000+0900",
			project: { id: "1", key: "KAN", name: "Kanban" },
			attachment: [],
			issuelinks: [],
			comment: { comments: [], total: 0, startAt: 0, maxResults: 0 },
			...fields,
		},
	};
}

function ok(body: unknown): Reply {
	return { body };
}

function failure(status: number, message: string, headers?: Record<string, string>): Reply {
	return { status, headers, body: { errorMessages: [message], errors: {} } };
}

function searchPages(...pages: Json[][]): Handler {
	return ({ body }) => {
		const index = Number(body.nextPageToken ?? 0);
		const isLast = index >= pages.length - 1;
		return ok({ issues: pages[index], isLast, ...(isLast ? {} : { nextPageToken: String(index + 1) }) });
	};
}

function defaultHandlers(): Record<string, Handler> {
	return {
		"/rest/api/3/myself": () => ok({ ...user("Minji"), emailAddress: EMAIL }),
		"/rest/api/3/project/search": () =>
			ok({
				values: [
					{ key: "KAN", name: "Kanban" },
					{ key: "OPS", name: "Operations" },
				],
				total: 2,
				isLast: true,
			}),
		"/rest/api/3/field": () =>
			ok([
				{ id: "summary", schema: { type: "string" } },
				{
					id: "customfield_10020",
					schema: { type: "array", custom: "com.pyxis.greenhopper.jira:gh-sprint" },
				},
			]),
		"/rest/api/3/status": () => ok([]),
		"/rest/api/3/search/jql": searchPages([issue(1, "첫 이슈")], [issue(2, "Second issue")]),
	};
}

async function startJira(overrides: Record<string, Handler> = {}, scopedToken = true, rejectStatus = 401) {
	const handlers = { ...defaultHandlers(), ...overrides };
	const calls: Call[] = [];
	const server = createServer((req, res) => {
		const chunks: Buffer[] = [];
		req.on("data", (chunk: Buffer) => chunks.push(chunk));
		req.on("end", () => {
			const url = new URL(req.url ?? "/", "http://127.0.0.1");
			const raw = Buffer.concat(chunks).toString("utf8");
			const viaGateway = url.pathname.startsWith(GATEWAY);
			const call: Call = {
				method: req.method ?? "",
				path: viaGateway ? url.pathname.slice(GATEWAY.length) : url.pathname,
				query: url.searchParams,
				body: raw.length > 0 ? JSON.parse(raw) : {},
			};
			let reply: Reply;
			if (call.path === "/_edge/tenant_info") {
				reply = req.headers.authorization === undefined ? ok({ cloudId: CLOUD_ID }) : failure(400, "leaked");
			} else if (req.headers.authorization !== AUTHORIZATION || viaGateway !== scopedToken) {
				reply = { status: rejectStatus, body: { code: rejectStatus, message: "Unauthorized" } };
			} else {
				calls.push(call);
				reply = handlers[call.path]?.(call) ?? failure(404, "Not found");
			}
			if (reply.status === 0) {
				req.socket.destroy();
				return;
			}
			res.writeHead(reply.status ?? 200, reply.headers);
			res.end(typeof reply.body === "string" ? reply.body : JSON.stringify(reply.body));
		});
	});
	servers.push(server);
	await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
	const addr = server.address();
	if (addr === null || typeof addr === "string") throw new Error("Failed to bind mock server");
	return { baseUrl: `http://127.0.0.1:${addr.port}`, calls };
}

async function connectJira(config: Json, token: string | null = TOKEN) {
	const home = makeTempDir("autorag-jira-home-");
	const secrets = createExtensionSecretManager(createMemorySecretStore());
	await installExtensionFromLocal(resolve("extensions/jira"), { home });
	configureExtension("jira", { email: EMAIL, ...config }, { home });
	if (token !== null) await setExtensionSecretValue("jira", "JIRA_API_TOKEN", token, { home, secrets });
	const built = buildExtensionDatasourceSkills({ home, workspaceRoot: makeTempDir("autorag-jira-ws-"), secrets });
	const skill = built.skills[0]!;
	return {
		skill,
		health: () => healthcheckExtension("jira", { home, secrets }),
		search: (query: string, filters?: Record<string, string[]>) =>
			skill.retrievalMethods()[0]!.retrieve(query, { topK: 500, ...(filters ? { filters } : {}) }),
	};
}

async function runRaw(op: string, config: Json, env: Record<string, string> = {}, params?: Json) {
	const child = spawn(process.execPath, [resolve("extensions/jira/index.mjs")], {
		env: { PATH: process.env.PATH ?? "", TZ: "UTC", JIRA_API_TOKEN: TOKEN, ...env },
	});
	const chunks: Buffer[] = [];
	child.stdout.on("data", (chunk: Buffer) => chunks.push(chunk));
	child.stdin.end(JSON.stringify({ op, config: { email: EMAIL, ...config }, params }));
	await once(child, "close");
	const stdout = Buffer.concat(chunks);
	return { bytes: stdout.length, raw: stdout.toString("utf8"), payload: JSON.parse(stdout.toString("utf8")) };
}

function jqlOf(calls: readonly Call[]): string {
	return String(calls.find((call) => call.path === "/rest/api/3/search/jql")?.body.jql);
}

afterEach(async () => {
	while (servers.length > 0) {
		const server = servers.pop()!;
		server.closeAllConnections();
		await new Promise<void>((done) => server.close(() => done()));
	}
	while (tempDirs.length > 0) rmSync(tempDirs.pop()!, { recursive: true, force: true });
});

describe("Jira datasource extension", () => {
	it("indexes issues with their comments over several pages and only reads", async () => {
		const main = issue(1, "로그인 토큰 만료 정책", {
			description: doc(paragraph(text("세션 길이를 정한다"))),
			labels: ["security"],
			duedate: "2027-01-08",
			parent: { key: "KAN-9", fields: { summary: "Auth epic", issuetype: { hierarchyLevel: 1 } } },
			issuelinks: [{ type: { outward: "blocks", inward: "is blocked by" }, inwardIssue: { key: "KAN-5" } }],
			attachment: [{ filename: "debug.log" }],
			customfield_10020: [{ id: 3, name: "Sprint 12", state: "active", boardId: 7 }],
			comment: { comments: [comment(1, "보안팀 요청으로 삼십일로 결정")], total: 1 },
		});
		const { baseUrl, calls } = await startJira({
			"/rest/api/3/search/jql": searchPages([main], [issue(2, "Second issue")]),
		});
		const jira = await connectJira({ baseUrl: `${baseUrl}/jira/software/projects/KAN/boards/1` });
		expect((await jira.health()).ok).toBe(true);
		const result = await jira.skill.index();
		expect(result.ok).toBe(true);
		expect(result.diagnostics).toEqual([]);

		const hit = (await jira.search("삼십일로"))[0]!;
		expect(hit.metadata).toMatchObject({
			docId: "issue-KAN-1",
			title: "KAN-1: 로그인 토큰 만료 정책",
			key: "KAN-1",
			authorName: "Jun",
			dueAt: "2027-01-08",
			sprints: ["Sprint 12"],
			restricted: false,
			url: `${baseUrl}/browse/KAN-1`,
		});
		for (const token of ["KAN-9", "KAN-5", "debug.log", "2027-01-08"]) expect(hit.content).toContain(token);
		expect(JSON.stringify(hit)).not.toContain("private@example.com");
		expect(await jira.skill.preview?.(hit.source)).toMatchObject({ url: `${baseUrl}/browse/KAN-1` });
		expect((await jira.search("Second", { project: ["KAN"] })).length).toBeGreaterThan(0);
		expect(await jira.search("로그인", { sprint: ["Sprint 99"] })).toEqual([]);

		const posts = new Set(calls.filter((call) => call.method !== "GET").map((call) => `${call.method} ${call.path}`));
		expect([...posts].sort()).toEqual(["POST /rest/api/3/search/jql"]);
	});

	it.each([401, 403, 404])("uses the site address when the API gateway answers %i", async (status) => {
		const { baseUrl } = await startJira({}, false, status);
		const { payload } = await runRaw("fetch", { baseUrl });
		expect(payload.ok).toBe(true);
		expect(payload.documents.map((entry: Json) => entry.docId)).toEqual(["issue-KAN-1", "issue-KAN-2"]);
	});

	it("reports a rejected token instead of an empty index and never prints it", async () => {
		const { baseUrl } = await startJira();
		const badToken = "expired-token-value";
		const { payload, raw } = await runRaw("fetch", { baseUrl }, { JIRA_API_TOKEN: badToken });
		expect(payload).toMatchObject({ ok: false, reason: "auth" });
		expect(raw).not.toContain(badToken);
		expect(raw).not.toContain(EMAIL);
		const missing = await runRaw("fetch", { baseUrl }, { JIRA_API_TOKEN: "" });
		expect(missing.payload).toMatchObject({ ok: false, reason: "auth" });
	});

	it("narrows by default and builds the query from the settings", async () => {
		const narrow = await startJira();
		await runRaw("fetch", { baseUrl: narrow.baseUrl });
		expect(jqlOf(narrow.calls)).toBe(
			"updated >= -183d AND (assignee = currentUser() OR reporter = currentUser() OR watcher = currentUser()) ORDER BY updated DESC",
		);

		const wide = await startJira();
		const projectKeys = ["KAN", 'X") OR project in ("OPS'];
		await runRaw("fetch", { baseUrl: wide.baseUrl, onlyMine: false, monthsBack: 0, projectKeys });
		expect(jqlOf(wide.calls)).toBe('project in ("KAN", "X\\") OR project in (\\"OPS") ORDER BY updated DESC');
	});

	it("turns Atlassian Document Format into text", async () => {
		const description = doc(
			{ type: "heading", attrs: { level: 1 }, content: [text("배경")] },
			paragraph(
				{ type: "mention", attrs: { id: "x", text: "@Jun" } },
				text(" see "),
				text("guide", [{ type: "link", attrs: { href: "https://example.com/g" } }]),
				{ type: "hardBreak" },
				{ type: "status", attrs: { text: "READY" } },
				{ type: "date", attrs: { timestamp: "1798675200000" } },
			),
			{
				type: "bulletList",
				content: [
					{
						type: "listItem",
						content: [
							paragraph(text("one")),
							{ type: "orderedList", content: [{ type: "listItem", content: [paragraph(text("deep"))] }] },
						],
					},
				],
			},
			{ type: "taskList", content: [{ type: "taskItem", attrs: { state: "DONE" }, content: [text("ship")] }] },
			{
				type: "table",
				content: [
					{
						type: "tableRow",
						content: [
							{ type: "tableHeader", content: [paragraph(text("a"))] },
							{ type: "tableCell", content: [paragraph(text("b"))] },
						],
					},
				],
			},
			{ type: "codeBlock", content: [text("x = 1")] },
			{ type: "futureNode", content: [paragraph(text("kept"))] },
		);
		const { baseUrl } = await startJira({
			"/rest/api/3/search/jql": searchPages([issue(1, "ADF", { description })]),
		});
		const { payload } = await runRaw("fetch", { baseUrl });
		for (const part of [
			"배경",
			"@Jun see guide",
			"https://example.com/g",
			"READY",
			"2026-12-31",
			"one",
			"deep",
			"[x] ship",
			"a",
			"b",
			"x = 1",
			"kept",
		]) {
			expect(
				payload.documents[0].content
					.split(/\n| (?=https|READY|2026)|(?<=READY) /u)
					.map((line: string) => line.trim()),
			).toContain(part);
		}
	});

	it("labels restricted items and leaves them out when asked", async () => {
		const pages = searchPages([
			issue(1, "Open", {
				comment: {
					comments: [
						comment(1, "public"),
						comment(2, "admins", { visibility: { type: "role", value: "Administrators" } }),
						comment(3, "internal", { jsdPublic: false }),
					],
					total: 3,
				},
			}),
			issue(2, "Secret", { security: { name: "Leads" } }),
		]);
		const { baseUrl } = await startJira({ "/rest/api/3/search/jql": pages });
		const all = (await runRaw("fetch", { baseUrl })).payload;
		expect(all.documents.map((entry: { metadata: Json }) => entry.metadata.restricted)).toEqual([true, true]);
		const open = (await runRaw("fetch", { baseUrl, includeRestricted: false })).payload;
		expect(open.documents).toHaveLength(1);
		expect(open.documents[0].metadata.restricted).toBe(false);
		expect(open.documents[0].content).toContain("public");
		expect(open.documents[0].content).not.toMatch(/admins|internal/u);
	});

	it("waits as long as Jira asks and then continues", async () => {
		let limited = true;
		const pages = searchPages([issue(1, "After waiting")]);
		const { baseUrl } = await startJira({
			"/rest/api/3/search/jql": (call) => {
				if (!limited) return pages(call);
				limited = false;
				return failure(429, "Rate limit exceeded", { "retry-after": "2" });
			},
		});
		const started = Date.now();
		const { payload } = await runRaw("fetch", { baseUrl });
		expect(payload.documents).toHaveLength(1);
		expect(Date.now() - started).toBeGreaterThanOrEqual(2000);
	});

	it("keeps the previous index when a later page fails", async () => {
		let broken = false;
		const pages = searchPages([issue(1, "Kept issue")], [issue(2, "Other issue")]);
		const { baseUrl } = await startJira({
			"/rest/api/3/search/jql": (call) =>
				broken && call.body.nextPageToken !== undefined ? failure(400, "bad token") : pages(call),
		});
		const jira = await connectJira({ baseUrl });
		expect((await jira.skill.index()).ok).toBe(true);
		broken = true;
		expect((await jira.skill.index()).ok).toBe(false);
		expect((await jira.search("Other")).some((hit) => hit.metadata.key === "KAN-2")).toBe(true);
	});

	it("keeps the whole previous index when the issues no longer fit in one refresh", async () => {
		let pages = [[issue(1, "Kept issue")]];
		const { baseUrl, calls } = await startJira({ "/rest/api/3/search/jql": (call) => searchPages(...pages)(call) });
		const jira = await connectJira({ baseUrl });
		expect((await jira.skill.index()).ok).toBe(true);
		const description = doc(paragraph(text("가".repeat(14_000))));
		pages = Array.from({ length: 6 }, (_, page) =>
			Array.from({ length: 100 }, (_, i) => issue(page * 100 + i + 2, "Big", { description })),
		);
		const searches = () => calls.filter((call) => call.path === "/rest/api/3/search/jql").length;
		const before = searches();
		expect((await jira.skill.index()).ok).toBe(false);
		expect(searches() - before).toBeLessThan(6);
		expect((await jira.search("Kept")).map((hit) => hit.metadata.key)).toEqual(["KAN-1"]);
	});

	it("leaves filters with many or partial values open so that AutoRAG does not reject them", async () => {
		const { baseUrl } = await startJira();
		const jira = await connectJira({ baseUrl });
		await jira.skill.index();
		const filters = (await jira.skill.searchFilters?.()) ?? [];
		const open = filters.filter((filter) => filter.values.length === 0).map((filter) => filter.name);
		expect(open.sort()).toEqual(["assignee", "due", "label", "sprint"]);
		expect(filters.find((filter) => filter.name === "statusCategory")?.values).toHaveLength(3);
	});

	it("narrows to one project with the project filter", async () => {
		const other = issue(2, "Rotate certificates", { project: { id: "2", key: "OPS", name: "Operations" } });
		const { baseUrl } = await startJira({
			"/rest/api/3/search/jql": searchPages([issue(1, "Rotate keys"), { ...other, key: "OPS-2" }]),
		});
		const jira = await connectJira({ baseUrl });
		await jira.skill.index();
		const hits = await jira.search("rotate", { project: ["OPS"] });
		expect(hits.map((hit) => hit.metadata.key)).toEqual(["OPS-2"]);
	});

	it("names status changes like the current status and skips changes to the same status", async () => {
		const items = [
			{ field: "status", from: "1", fromString: "To Do", to: "1", toString: "To Do" },
			{ field: "status", from: "1", fromString: "To Do", to: "3", toString: "In Progress" },
			{ field: "status", from: "3", fromString: "In Progress", to: "99", toString: "Removed status" },
		];
		const histories = [{ author: user("Jun"), created: "2026-12-01T09:00:00.000+0900", items }];
		const { baseUrl } = await startJira({
			"/rest/api/3/status": () =>
				ok([
					{ id: "1", name: "해야 할 일" },
					{ id: "3", name: "진행 중" },
				]),
			"/rest/api/3/search/jql": searchPages([{ ...issue(1, "Moves"), changelog: { histories } }]),
		});
		const { payload } = await runRaw("fetch", { baseUrl });
		const changes = payload.documents[0].content.split("\n").filter((line: string) => line.includes(" -> "));
		expect(changes).toHaveLength(2);
		expect(changes[0]).toContain("해야 할 일 -> 진행 중");
		expect(changes[1]).toContain("진행 중 -> Removed status");
	});

	it("warns before the token expires", async () => {
		const { baseUrl } = await startJira();
		const inDays = (days: number) => new Date(Date.now() + days * 86_400_000).toISOString().slice(0, 10);
		const soon = await runRaw("fetch", { baseUrl, tokenExpiresOn: inDays(5) });
		expect(soon.payload.warnings).toHaveLength(1);
		const later = await runRaw("fetch", { baseUrl, tokenExpiresOn: inDays(60) });
		expect(later.payload.warnings).toBeUndefined();
	});

	it("refuses other hosts and plain http", async () => {
		for (const baseUrl of ["https://jira.example.com", "http://team.atlassian.net"]) {
			const { payload } = await runRaw("healthcheck", { baseUrl });
			expect(payload).toMatchObject({ ok: false, reason: "not-configured" });
		}
	});

	it("lists projects as setting options", async () => {
		const projects = ["KAN", "OPS"].map((key) => ({ key, name: key }));
		const { baseUrl } = await startJira({
			"/rest/api/3/project/search": ({ query }) => {
				const startAt = Number(query.get("startAt"));
				return ok({ values: projects.slice(startAt, startAt + 1), isLast: startAt === 1 });
			},
		});
		const { payload } = await runRaw("options", { baseUrl }, {}, { field: "projectKeys" });
		expect(payload.options.map((option: Json) => option.value)).toEqual(["KAN", "OPS"]);
	});

	it("continues after a dropped connection", async () => {
		let drop = true;
		const pages = searchPages([issue(1, "After the drop")]);
		const { baseUrl } = await startJira({
			"/rest/api/3/search/jql": (call) => {
				if (!drop) return pages(call);
				drop = false;
				return { status: 0, body: null };
			},
		});
		const { payload } = await runRaw("fetch", { baseUrl });
		expect(payload.documents).toHaveLength(1);
	});

	it("fails with an auth reason when the token stops working midway or lacks the scope", async () => {
		const unauthorized = (): Reply => ({ status: 401, body: { code: 401, message: "Unauthorized" } });
		const withoutScope = await startJira({ "/rest/api/3/search/jql": unauthorized });
		expect((await runRaw("fetch", { baseUrl: withoutScope.baseUrl })).payload).toMatchObject({
			ok: false,
			reason: "auth",
		});

		const pages = searchPages([issue(1, "One")], [issue(2, "Two")]);
		const midway = await startJira({
			"/rest/api/3/search/jql": (call) => (call.body.nextPageToken === undefined ? pages(call) : unauthorized()),
		});
		expect((await runRaw("fetch", { baseUrl: midway.baseUrl })).payload).toMatchObject({ ok: false, reason: "auth" });
	});

	it("reads comments again when the search result may have cut them at twenty", async () => {
		const all = Array.from({ length: 25 }, (_, i) => comment(i + 1, `comment number ${i + 1}`));
		const { baseUrl } = await startJira({
			"/rest/api/3/search/jql": searchPages([
				issue(1, "Busy", { comment: { comments: all.slice(0, 20), total: 20 } }),
			]),
			"/rest/api/3/issue/10001/comment": ({ query }) => {
				const startAt = Number(query.get("startAt"));
				return ok({ comments: [...all].reverse().slice(startAt, startAt + 10), total: 25, startAt });
			},
		});
		const { payload } = await runRaw("fetch", { baseUrl });
		expect(payload.documents[0].content.match(/comment number \d+/gu)).toEqual(
			all.map((_, i) => `comment number ${i + 1}`),
		);
	});

	it("treats a visibility that has only an identifier as restricted", async () => {
		const secret = comment(1, "salary table", { visibility: { identifier: "group-id-1" } });
		const { baseUrl } = await startJira({
			"/rest/api/3/search/jql": searchPages([issue(1, "Pay", { comment: { comments: [secret], total: 1 } })]),
		});
		const { raw } = await runRaw("fetch", { baseUrl, includeRestricted: false });
		expect(raw).not.toContain("salary table");
	});

	it("gives the last five status changes and the same text whatever order Jira answers in", async () => {
		const histories = [1, 2, 3, 4, 5, 6].map((n) => ({
			author: user("Jun"),
			created: `2026-12-0${n}T09:00:00.000+0900`,
			items: [{ fieldId: "status", field: "status", fromString: `s${n}`, toString: `s${n + 1}` }],
		}));
		const comments = [comment(1, "first"), comment(2, "second")];
		const contents: string[] = [];
		for (const order of [(list: Json[]) => list, (list: Json[]) => [...list].reverse()]) {
			const moved = {
				...issue(1, "Moves", {
					comment: { comments: order(comments), total: 2 },
					labels: order(["api", "web"]),
					attachment: order([{ filename: "a.log" }, { filename: "b.log" }]),
				}),
				changelog: { histories: order(histories) },
			};
			const { baseUrl, calls } = await startJira({ "/rest/api/3/search/jql": searchPages([moved]) });
			contents.push((await runRaw("fetch", { baseUrl })).payload.documents[0].content);
			expect(calls.at(-1)?.body.expand).toBe("changelog");
		}
		expect(contents[0]).toBe(contents[1]);
		expect(contents[0]!.match(/s\d+ -> s\d+/gu)).toEqual([2, 3, 4, 5, 6].map((n) => `s${n} -> s${n + 1}`));
	});

	it("filters by due day and month", async () => {
		const { baseUrl } = await startJira({
			"/rest/api/3/search/jql": searchPages([
				issue(1, "Rotate keys", { duedate: "2026-12-31" }),
				issue(2, "Rotate certificates", { duedate: "2027-01-08" }),
				issue(3, "Rotate logs"),
			]),
		});
		const jira = await connectJira({ baseUrl });
		await jira.skill.index();
		const keys = async (due: string[]) => (await jira.search("rotate", { due })).map((hit) => hit.metadata.key);
		expect(await keys(["2027-01"])).toEqual(["KAN-2"]);
		expect((await keys(["2026-12-31", "2027-01-08"])).sort()).toEqual(["KAN-1", "KAN-2"]);
	});

	it("leaves out titles of linked and parent issues, which may be restricted, when restricted content is off", async () => {
		const linked = { key: "SEC-9", fields: { summary: "salary table", status: { name: "To Do" } } };
		const open = issue(1, "Open", {
			parent: { key: "SEC-8", fields: { summary: "layoff plan" } },
			issuelinks: [{ type: { outward: "blocks", inward: "is blocked by" }, outwardIssue: linked }],
		});
		const { baseUrl } = await startJira({ "/rest/api/3/search/jql": searchPages([open]) });
		const closed = await runRaw("fetch", { baseUrl, includeRestricted: false });
		for (const key of ["SEC-8", "SEC-9"]) expect(closed.raw).toContain(key);
		expect(closed.raw).not.toMatch(/salary table|layoff plan/u);
		expect((await runRaw("fetch", { baseUrl })).raw).toMatch(/layoff plan.*salary table/u);
	});

	it("keeps expand titles, separates images from the next words, and accepts an unusual date", async () => {
		const description = doc(
			{ type: "expand", attrs: { title: "rollback" }, content: [paragraph(text("steps"))] },
			{ type: "mediaSingle", content: [{ type: "media", attrs: { alt: "image-1.png" } }] },
			paragraph(text("payment")),
			paragraph(
				{ type: "date", attrs: { timestamp: "2026-12-31" } },
				{ type: "date", attrs: { timestamp: "soon" } },
			),
			paragraph({ type: "emoji", attrs: { shortName: ":fire:" } }),
		);
		const { baseUrl } = await startJira({
			"/rest/api/3/search/jql": searchPages([issue(1, "ADF", { description })]),
		});
		const { payload } = await runRaw("fetch", { baseUrl });
		const words = payload.documents[0].content.split(/\s+/u);
		for (const word of ["rollback", "steps", "image-1.png", "payment", "2026-12-31", "soon", ":fire:"]) {
			expect(words).toContain(word);
		}
	});

	it("splits a long description between paragraphs", async () => {
		const description = doc(
			...Array.from({ length: 60 }, (_, i) => paragraph(text(`${"word ".repeat(20)}end${i}.`))),
		);
		const { baseUrl } = await startJira({
			"/rest/api/3/search/jql": searchPages([issue(1, "Long", { description })]),
		});
		const jira = await connectJira({ baseUrl });
		await jira.skill.index();
		const chunks = await jira.search("word");
		expect(chunks.length).toBeGreaterThan(1);
		for (const chunk of chunks) expect(chunk.content.trim()).toMatch(/end\d+\.$/u);
	});

	it("does not output a display name that is an email address", async () => {
		const person = user("minji.kim@example.com");
		const { baseUrl } = await startJira({
			"/rest/api/3/myself": () => ok(person),
			"/rest/api/3/search/jql": searchPages([issue(1, "Names", { assignee: person, reporter: person })]),
		});
		const { payload, raw } = await runRaw("fetch", { baseUrl });
		expect(payload.documents[0].metadata.assignee).toBe("minji.kim");
		expect(raw + (await runRaw("healthcheck", { baseUrl })).raw).not.toContain("@example.com");
	});

	it("stops when Jira keeps returning the same page", async () => {
		const { baseUrl } = await startJira({
			"/rest/api/3/search/jql": () => ok({ issues: [], nextPageToken: "same" }),
		});
		expect((await runRaw("fetch", { baseUrl })).payload).toMatchObject({ ok: false, reason: "invalid-data" });
	});

	it("reports a rate limit at once during the connection check", async () => {
		const { baseUrl, calls } = await startJira({
			"/rest/api/3/myself": () => failure(429, "Rate limit exceeded", { "retry-after": "60" }),
		});
		expect((await runRaw("healthcheck", { baseUrl })).payload).toMatchObject({ ok: false, reason: "rate-limited" });
		expect(calls).toHaveLength(1);
	});

	it("reports an unreachable site during the connection check", async () => {
		const { payload } = await runRaw("healthcheck", { baseUrl: "http://127.0.0.1:1" });
		expect(payload).toMatchObject({ ok: false, reason: "unavailable" });
	});

	it("reports the missing permission when only one of the two addresses knows it", async () => {
		const { baseUrl } = await startJira({ "/rest/api/3/myself": () => failure(403, "no permission") });
		const { payload } = await runRaw("healthcheck", { baseUrl });
		expect(payload).toMatchObject({ ok: false, reason: "permission" });
		expect(payload.message).toMatch(/403.*401/u);
	});

	it("warns about an expiry date it cannot read", async () => {
		const { baseUrl } = await startJira();
		expect((await runRaw("fetch", { baseUrl, tokenExpiresOn: "30-12-2027" })).payload.warnings).toHaveLength(1);
		expect((await runRaw("fetch", { baseUrl, tokenExpiresOn: "" })).payload.warnings).toBeUndefined();
	});
});
