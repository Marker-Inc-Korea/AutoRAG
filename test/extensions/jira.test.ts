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
		"/rest/api/3/project/search": ({ query }) => {
			const keys = query.getAll("keys");
			const all = [
				{ key: "KAN", name: "Kanban" },
				{ key: "OPS", name: "Operations" },
			];
			const values = all.filter(({ key }) => keys.length === 0 || keys.includes(key));
			return ok({ values, total: values.length, isLast: true });
		},
		"/rest/api/3/field": () =>
			ok([
				{ id: "summary", schema: { type: "string" } },
				{
					id: "customfield_10020",
					schema: { type: "array", custom: "com.pyxis.greenhopper.jira:gh-sprint" },
				},
			]),
		"/rest/api/3/search/approximate-count": () => ok({ count: 2 }),
		"/rest/api/3/search/jql": searchPages([issue(1, "첫 이슈")], [issue(2, "Second issue")]),
		"/rest/api/3/changelog/bulkfetch": () => ok({ issueChangeLogs: [] }),
		"/rest/agile/1.0/board/7": () => ok({ id: 7, name: "Payments Board" }),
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
		const jira = await connectJira({
			baseUrl: `${baseUrl}/jira/software/projects/KAN/boards/1`,
			includeBoardNames: true,
		});
		expect((await jira.health()).ok).toBe(true);
		const result = await jira.skill.index();
		expect(result.ok).toBe(true);
		expect(result.diagnostics).toEqual([]);

		const hit = (await jira.search("삼십일로"))[0]!;
		expect(hit.metadata).toMatchObject({
			key: "KAN-1",
			parentKey: "KAN-9",
			dueAt: "2027-01-08",
			sprints: ["Sprint 12"],
			restricted: false,
			url: `${baseUrl}/browse/KAN-1`,
		});
		for (const token of ["Payments Board", "KAN-5", "debug.log", "2027-01-08"]) expect(hit.content).toContain(token);
		expect(JSON.stringify(hit)).not.toContain("private@example.com");
		expect(await jira.skill.preview?.(hit.source)).toMatchObject({ url: `${baseUrl}/browse/KAN-1` });
		expect((await jira.search("Second", { project: ["KAN"] })).length).toBeGreaterThan(0);
		expect(await jira.search("로그인", { sprint: ["Sprint 99"] })).toEqual([]);

		const posts = new Set(calls.filter((call) => call.method !== "GET").map((call) => `${call.method} ${call.path}`));
		expect([...posts].sort()).toEqual([
			"POST /rest/api/3/changelog/bulkfetch",
			"POST /rest/api/3/search/approximate-count",
			"POST /rest/api/3/search/jql",
		]);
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
		const settings = { baseUrl: wide.baseUrl, onlyMine: false, monthsBack: 0, projectKeys: ["kan", "GONE"] };
		const { payload } = await runRaw("fetch", settings);
		expect(jqlOf(wide.calls)).toBe('project in ("KAN") ORDER BY updated DESC');
		expect(payload.warnings.some((warning: string) => warning.includes("GONE"))).toBe(true);

		for (const projectKeys of [["GONE"], ['KAN") OR project in ("OPS']]) {
			const refused = await runRaw("fetch", { baseUrl: wide.baseUrl, projectKeys });
			expect(refused.payload).toMatchObject({ ok: false, reason: "not-configured" });
		}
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
		const [, ...body] = payload.documents[0].content.split("\n\n");
		expect(body).toEqual([
			"## 배경",
			"@Jun see guide (https://example.com/g)\n[READY]2026-12-31",
			"- one\n  1. deep",
			"- [x] ship",
			"| a | b |",
			"```\nx = 1\n```",
			"kept",
		]);
	});

	it("reads the newest comments when the search result holds only some of them", async () => {
		const all = Array.from({ length: 250 }, (_, i) => comment(i + 1, `note${i + 1}`)).reverse();
		const { baseUrl } = await startJira({
			"/rest/api/3/search/jql": searchPages([
				issue(1, "Long thread", { comment: { comments: all.slice(0, 20), total: 250 } }),
			]),
			"/rest/api/3/issue/10001/comment": ({ query }) => {
				expect(query.get("orderBy")).toBe("-created");
				const startAt = Number(query.get("startAt"));
				return ok({ comments: all.slice(startAt, startAt + 100), total: 250, startAt, maxResults: 100 });
			},
		});
		const { payload } = await runRaw("fetch", { baseUrl });
		const notes = payload.documents[0].content.match(/note\d+/gu);
		expect(notes).toHaveLength(200);
		expect([notes[0], notes.at(-1)]).toEqual(["note51", "note250"]);
		expect(payload.warnings).toHaveLength(1);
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
		expect(open.warnings).toHaveLength(1);
	});

	it("keeps the last five status changes across changelog pages", async () => {
		const history = (n: number) => ({
			author: user("Jun"),
			created: 1_798_000_000 + n * 60,
			items: [{ fieldId: "status", field: "status", fromString: `s${n}`, toString: `s${n + 1}` }],
		});
		const { baseUrl } = await startJira({
			"/rest/api/3/search/jql": searchPages([issue(1, "Moves")]),
			"/rest/api/3/changelog/bulkfetch": ({ body }) => {
				expect(body).toMatchObject({ issueIdsOrKeys: ["10001"], fieldIds: ["status"] });
				const second = body.nextPageToken === "next";
				const changeHistories = (second ? [4, 5, 6] : [1, 2, 3]).map(history);
				return ok({
					issueChangeLogs: [{ issueId: "10001", changeHistories }],
					...(second ? {} : { nextPageToken: "next" }),
				});
			},
		});
		const { payload } = await runRaw("fetch", { baseUrl });
		expect(payload.documents[0].content.match(/s\d+ -> s\d+/gu)).toEqual(
			[2, 3, 4, 5, 6].map((n) => `s${n} -> s${n + 1}`),
		);
	});

	it("waits as long as Jira asks and then continues", async () => {
		let limited = true;
		const pages = searchPages([issue(1, "After waiting")]);
		const { baseUrl } = await startJira({
			"/rest/api/3/search/jql": (call) => {
				if (!limited) return pages(call);
				limited = false;
				return failure(429, "Rate limit exceeded", { "retry-after": "1" });
			},
		});
		const started = Date.now();
		const { payload } = await runRaw("fetch", { baseUrl });
		expect(payload.documents).toHaveLength(1);
		expect(Date.now() - started).toBeGreaterThanOrEqual(1000);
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

	it("still indexes issues when optional reads are not allowed", async () => {
		const denied = () => failure(403, "scope does not match");
		const { baseUrl } = await startJira({
			"/rest/api/3/field": denied,
			"/rest/api/3/changelog/bulkfetch": denied,
		});
		const { payload } = await runRaw("fetch", { baseUrl });
		expect(payload.documents).toHaveLength(2);
		expect(payload.warnings).toHaveLength(2);
	});

	it("stays under the output limit, keeps recent issues, and counts what was left out", async () => {
		const pages = Array.from({ length: 6 }, (_, page) =>
			Array.from({ length: 100 }, (_, i) =>
				issue(page * 100 + i + 1, "Big", { description: doc(paragraph(text("가".repeat(14_000)))) }),
			),
		);
		const { baseUrl, calls } = await startJira({
			"/rest/api/3/search/jql": searchPages(...pages),
			"/rest/api/3/search/approximate-count": () => ok({ count: 600 }),
		});
		const { payload, bytes } = await runRaw("fetch", { baseUrl });
		expect(bytes).toBeLessThan(16 * 1024 * 1024);
		expect(payload.documents.length).toBeGreaterThan(300);
		expect(payload.documents[0].docId).toBe("issue-KAN-1");
		expect(payload.warnings[0]).toContain(String(600 - payload.documents.length));
		expect(calls.filter((call) => call.path === "/rest/api/3/search/jql").length).toBeLessThan(6);
	});

	it("explains zero matching issues", async () => {
		const { baseUrl } = await startJira({ "/rest/api/3/search/jql": searchPages([]) });
		const jira = await connectJira({ baseUrl });
		const result = await jira.skill.index();
		expect(result.ok).toBe(true);
		expect(result.diagnostics.map((entry) => entry.code)).toEqual(["datasource-index-failed", "datasource-empty"]);
	});

	it("warns before the token expires", async () => {
		const { baseUrl } = await startJira();
		const inDays = (days: number) => new Date(Date.now() + days * 86_400_000).toISOString().slice(0, 10);
		const soon = await runRaw("fetch", { baseUrl, tokenExpiresOn: inDays(5) });
		expect(soon.payload.warnings).toHaveLength(1);
		const later = await runRaw("fetch", { baseUrl, tokenExpiresOn: inDays(60) });
		expect(later.payload.warnings).toBeUndefined();
	});

	it("refuses undeclared hosts and plain http before sending anything", async () => {
		const AUTORAG_EXT_ALLOWED_HOSTS = "*.atlassian.net,api.atlassian.com";
		const other = await runRaw("healthcheck", { baseUrl: "https://jira.example.com" }, { AUTORAG_EXT_ALLOWED_HOSTS });
		expect(other.payload).toMatchObject({ ok: false, reason: "permission" });
		const plain = await runRaw(
			"healthcheck",
			{ baseUrl: "http://team.atlassian.net" },
			{ AUTORAG_EXT_ALLOWED_HOSTS },
		);
		expect(plain.payload).toMatchObject({ ok: false, reason: "not-configured" });
	});

	it("lists projects as setting options", async () => {
		const { baseUrl } = await startJira();
		const { payload } = await runRaw("options", { baseUrl }, {}, { field: "projectKeys" });
		expect(payload.options.map((option: Json) => option.value)).toEqual(["KAN", "OPS"]);
	});

	it("treats a 404 project search as no visible project", async () => {
		const { baseUrl } = await startJira({ "/rest/api/3/project/search": () => failure(404, "No projects") });
		const { payload } = await runRaw("options", { baseUrl }, {}, { field: "projectKeys" });
		expect(payload).toMatchObject({ ok: false, reason: "empty" });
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

		let expired = false;
		const midway = await startJira({
			"/rest/api/3/myself": () => (expired ? unauthorized() : ok(user("Minji"))),
			"/rest/api/3/changelog/bulkfetch": () => {
				expired = true;
				return unauthorized();
			},
		});
		expect((await runRaw("fetch", { baseUrl: midway.baseUrl })).payload).toMatchObject({ ok: false, reason: "auth" });
	});

	it("only skips board names when the token may not read boards", async () => {
		const { baseUrl } = await startJira({
			"/rest/api/3/search/jql": searchPages([
				issue(1, "Sprint work", { customfield_10020: [{ id: 3, name: "Sprint 12", state: "active", boardId: 7 }] }),
			]),
			"/rest/agile/1.0/board/7": () => ({ status: 401, body: { message: "scope does not match" } }),
		});
		const { payload } = await runRaw("fetch", { baseUrl, includeBoardNames: true });
		expect(payload.documents[0].metadata.sprints).toEqual(["Sprint 12"]);
		expect(payload.warnings).toHaveLength(1);
	});

	it("reads comments again when the search result may have cut them at twenty", async () => {
		const all = Array.from({ length: 25 }, (_, i) => comment(i + 1, `comment number ${i + 1}`));
		const { baseUrl } = await startJira({
			"/rest/api/3/search/jql": searchPages([
				issue(1, "Busy", { comment: { comments: all.slice(0, 20), total: 20 } }),
			]),
			"/rest/api/3/issue/10001/comment": () => ok({ comments: [...all].reverse(), total: 25, startAt: 0 }),
		});
		const { payload } = await runRaw("fetch", { baseUrl });
		expect(payload.documents[0].content).toContain("comment number 25");
	});

	it("treats a visibility that has only an identifier as restricted", async () => {
		const secret = comment(1, "salary table", { visibility: { identifier: "group-id-1" } });
		const { baseUrl } = await startJira({
			"/rest/api/3/search/jql": searchPages([issue(1, "Pay", { comment: { comments: [secret], total: 1 } })]),
		});
		const { raw } = await runRaw("fetch", { baseUrl, includeRestricted: false });
		expect(raw).not.toContain("salary table");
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

	describe("with sync support", () => {
		async function startWorld(count: number, fields: Json = {}) {
			const world = { issues: new Map<number, Json>(), changed: new Set<number>(), full: 0 };
			for (let id = 1; id <= count; id += 1) world.issues.set(id, issue(id, `Issue ${id}`, fields));
			const server = await startJira({
				"/rest/api/3/search/jql": ({ body }) => {
					const jql = String(body.jql);
					const all = [...world.issues.entries()];
					const recent = /updated >= -\d+m/u.test(jql);
					const named = /key in \(([^)]*)\)/u.exec(jql)?.[1];
					const chosen = recent
						? all.filter(([id]) => world.changed.has(id))
						: named !== undefined
							? all.filter(([id]) => named.includes(`"KAN-${id}"`))
							: all;
					if (!recent && named === undefined && body.maxResults === 100) world.full += 1;
					const at = Number(body.nextPageToken ?? 0);
					const end = at + Number(body.maxResults);
					const isLast = end >= chosen.length;
					return ok({
						issues: chosen.slice(at, end).map(([, value]) => value),
						isLast,
						...(isLast ? {} : { nextPageToken: String(end) }),
					});
				},
			});
			return { ...server, world };
		}

		it("reads only what changed and drops issues that are gone", async () => {
			const { baseUrl, world } = await startWorld(5);
			const first = (await runRaw("fetch", { baseUrl }, {}, { sync: { knownDocIds: [] } })).payload;
			expect(first.documents).toHaveLength(5);
			expect(first.deletedDocIds).toBeUndefined();

			world.issues.set(2, issue(2, "Renamed"));
			world.changed.add(2);
			world.issues.delete(4);
			world.issues.set(6, issue(6, "Newly shared"));
			const known = first.documents.map((entry: Json) => entry.docId);
			const sync = { state: first.syncState, knownDocIds: known };
			const second = (await runRaw("fetch", { baseUrl }, {}, { sync })).payload;
			expect(second.documents.map((entry: Json) => entry.docId).sort()).toEqual(["issue-KAN-2", "issue-KAN-6"]);
			expect(second.deletedDocIds).toEqual(["issue-KAN-4"]);
			expect(world.full).toBe(1);

			world.changed.clear();
			const idle = {
				state: second.syncState,
				knownDocIds: ["1", "2", "3", "5", "6"].map((id) => `issue-KAN-${id}`),
			};
			expect((await runRaw("fetch", { baseUrl }, {}, { sync: idle })).payload).toMatchObject({
				changed: false,
				documents: [],
			});
		});

		it("reads everything again when the settings changed or a day passed", async () => {
			const { baseUrl } = await startWorld(2);
			const first = (await runRaw("fetch", { baseUrl }, {}, { sync: { knownDocIds: [] } })).payload;
			const knownDocIds = ["issue-KAN-1", "issue-KAN-2"];
			const changed = await runRaw(
				"fetch",
				{ baseUrl, includeRestricted: false },
				{},
				{ sync: { state: first.syncState, knownDocIds } },
			);
			expect(changed.payload.deletedDocIds).toBeUndefined();
			const state = JSON.stringify({ ...JSON.parse(first.syncState), fullAt: Date.now() - 90_000_000 });
			const old = await runRaw("fetch", { baseUrl }, {}, { sync: { state, knownDocIds } });
			expect(old.payload.documents).toHaveLength(2);
			expect(old.payload.deletedDocIds).toBeUndefined();
		});

		it("splits a large first load without losing or repeating an issue", async () => {
			const { baseUrl } = await startWorld(600, { description: doc(paragraph(text("가".repeat(14_000)))) });
			const seen: string[] = [];
			let cursor: string | undefined;
			let state: string | undefined;
			do {
				const { payload, bytes } = await runRaw("fetch", { baseUrl }, {}, { sync: { knownDocIds: [] }, cursor });
				expect(bytes).toBeLessThan(16 * 1024 * 1024);
				seen.push(...payload.documents.map((entry: Json) => entry.docId));
				cursor = payload.nextCursor;
				state = payload.syncState;
				expect(state === undefined).toBe(cursor !== undefined);
			} while (cursor !== undefined);
			expect(seen).toHaveLength(600);
			expect(new Set(seen).size).toBe(600);
		});
	});
});
