import { readFileSync } from "node:fs";

const SEARCH_FIELDS = [
	"summary",
	"description",
	"status",
	"assignee",
	"reporter",
	"priority",
	"issuetype",
	"labels",
	"duedate",
	"created",
	"updated",
	"parent",
	"issuelinks",
	"project",
	"attachment",
	"comment",
	"security",
];
const SPRINT_FIELD_TYPE = "com.pyxis.greenhopper.jira:gh-sprint";
const PAGE_SIZE = 100;
const MAX_COMMENTS = 200;
const MAX_STATUS_CHANGES = 5;
const OUTPUT_BUDGET_BYTES = 15 * 1024 * 1024;
const MAX_ATTEMPTS = 5;
const MAX_WAIT_MS = 120_000;
const DAY_MS = 86_400_000;
const EXPIRY_NOTICE_DAYS = 14;
const DEFAULT_MONTHS = 6;
const TOKEN_PAGE = "https://id.atlassian.com/manage-profile/security/api-tokens";
const RUN_FATAL_REASONS = new Set(["auth", "unavailable", "rate-limited", "not-configured"]);

class JiraError extends Error {
	constructor(reason, message, status) {
		super(message);
		this.reason = reason;
		this.status = status;
	}
}

let interactive = false;
let accountEmail = "";

function readRequest() {
	const raw = readFileSync(0, "utf8").trim();
	if (raw.length === 0) return { op: "healthcheck", config: {} };
	return JSON.parse(raw);
}

function rawToken() {
	return (process.env.AUTORAG_EXT_SECRET_JIRA_API_TOKEN || process.env.JIRA_API_TOKEN || "").trim();
}

function basicCredentials() {
	return Buffer.from(`${accountEmail}:${rawToken()}`, "utf8").toString("base64");
}

function redact(text) {
	const hidden = [
		[rawToken(), "[redacted]"],
		[basicCredentials(), "[redacted]"],
		[accountEmail, "[email hidden]"],
	];
	return hidden.reduce((out, [value, label]) => (value.length >= 6 ? out.replaceAll(value, label) : out), text);
}

function writeResponse(payload) {
	process.stdout.write(`${redact(JSON.stringify(payload))}\n`);
}

function sleep(ms) {
	return new Promise((done) => setTimeout(done, ms));
}

function hostMatches(host, pattern) {
	const name = pattern.replace(/:\d+$/u, "");
	return name.startsWith("*.") ? host.endsWith(name.slice(1)) : host === name;
}

function resolveSite(baseUrl) {
	const raw = typeof baseUrl === "string" ? baseUrl.trim() : "";
	if (raw.length === 0) {
		throw new JiraError("not-configured", "Set config.baseUrl to your Jira Cloud address, like https://your-site.atlassian.net.");
	}
	let url;
	try {
		url = new URL(raw);
	} catch {
		throw new JiraError("not-configured", "config.baseUrl is not a valid URL. Use a form like https://your-site.atlassian.net.");
	}
	const host = url.hostname.toLowerCase();
	const loopback = host === "localhost" || host === "127.0.0.1";
	if (url.protocol !== "https:" && !(url.protocol === "http:" && loopback)) {
		throw new JiraError("not-configured", "config.baseUrl must start with https:// so the token is never sent unencrypted.");
	}
	const allowed = (process.env.AUTORAG_EXT_ALLOWED_HOSTS ?? "").split(",").filter((item) => item.length > 0);
	if (allowed.length > 0 && !allowed.some((pattern) => hostMatches(host, pattern))) {
		throw new JiraError(
			"permission",
			`${host} is not in this extension's declared network hosts (${allowed.join(", ")}), so nothing was sent to it. Only Jira Cloud sites on atlassian.net are supported, not Jira Data Center or custom domains.`,
		);
	}
	return { origin: url.origin, gateway: loopback ? url.origin : "https://api.atlassian.com" };
}

function clip(text, max = 200) {
	return text.length > max ? `${text.slice(0, max)}...` : text;
}

function errorDetail(body) {
	try {
		const data = JSON.parse(body);
		const parts = [...(data.errorMessages ?? []), ...Object.values(data.errors ?? {}), data.message, data.error];
		return clip(parts.filter((part) => typeof part === "string" && part.length > 0).join(" "));
	} catch {
		return clip(body.replace(/<(script|style)[\s\S]*?<\/\1>/giu, " ").replace(/<[^>]+>/gu, " ").replace(/\s+/gu, " ").trim());
	}
}

function httpFailure(status, body, label) {
	const detail = errorDetail(body);
	const message = `${label} answered ${status}${detail ? `: ${detail}` : ""}`;
	if (status === 401) return new JiraError("auth", message, status);
	if (status === 403) return new JiraError("permission", message, status);
	if (status === 429) return new JiraError("rate-limited", `${message}. Jira is limiting requests; try again later.`, status);
	return new JiraError(status >= 500 ? "unavailable" : "api-error", message, status);
}

function retryDelay(res, attempt) {
	const after = Number(res.headers.get("retry-after"));
	if (Number.isFinite(after) && after > 0) return after * 1000;
	return 1000 * 2 ** attempt + Math.random() * 500;
}

async function send(url, label, init) {
	const attempts = interactive ? 2 : MAX_ATTEMPTS;
	const maxWait = interactive ? 3000 : MAX_WAIT_MS;
	for (let attempt = 0; ; attempt += 1) {
		let res;
		let body;
		try {
			res = await fetch(url, { ...init, redirect: "manual" });
			body = await res.text();
		} catch (error) {
			const cause = error?.cause?.message || error?.cause?.code || error?.message || String(error);
			throw new JiraError("unavailable", `Could not reach ${new URL(url).host}: ${cause}`);
		}
		if (res.ok) return body;
		if (res.status >= 300 && res.status < 400) {
			const target = (res.headers.get("location") ?? "another page").split("?")[0];
			throw new JiraError("not-configured", `${label} redirects to ${target}. Check config.baseUrl.`, res.status);
		}
		const retryable = res.status === 429 || res.status >= 500;
		const delay = retryDelay(res, attempt);
		if (!retryable || attempt + 1 >= attempts || delay > maxWait) throw httpFailure(res.status, body, label);
		await sleep(delay);
	}
}

function parseJson(body, label) {
	try {
		return JSON.parse(body);
	} catch {
		throw new JiraError("invalid-data", `${label} did not return JSON. Check that config.baseUrl is a Jira Cloud site.`);
	}
}

async function call(conn, path, { query = [], body } = {}) {
	const search = new URLSearchParams(query).toString();
	const label = `Jira ${path}`;
	const text = await send(`${conn.api}${path}${search ? `?${search}` : ""}`, label, {
		method: body === undefined ? "GET" : "POST",
		headers: {
			accept: "application/json",
			authorization: `Basic ${basicCredentials()}`,
			...(body === undefined ? {} : { "content-type": "application/json" }),
		},
		...(body === undefined ? {} : { body: JSON.stringify(body) }),
	});
	return parseJson(text, label);
}

async function findCloudId(site) {
	const label = `${site.origin}/_edge/tenant_info`;
	let body;
	try {
		body = await send(label, label, { headers: { accept: "application/json" } });
	} catch (error) {
		if (error.status !== 404) throw error;
		throw new JiraError("not-configured", `No Jira Cloud site was found at ${site.origin} (404). Check config.baseUrl for typing errors.`);
	}
	const { cloudId } = parseJson(body, label);
	if (typeof cloudId !== "string" || !/^[A-Za-z0-9-]+$/u.test(cloudId)) {
		throw new JiraError("invalid-data", `${label} returned no cloud ID.`);
	}
	return cloudId;
}

function authFailure(details) {
	return new JiraError(
		"auth",
		`Jira did not accept the email and token (${details.join("; ")}). The token may be expired (365 days at most), revoked, blocked by your organization, missing the read:jira-user scope, or made by another account than config.email. Create a new one at ${TOKEN_PAGE} with the read:jira-work and read:jira-user scopes.`,
	);
}

async function connect(config) {
	const site = resolveSite(config.baseUrl);
	if (!/^[^\s@:]+@[^\s@]+$/u.test(accountEmail)) {
		throw new JiraError("not-configured", "Set config.email to the email of the Atlassian account that created the token.");
	}
	if (rawToken().length === 0) {
		throw new JiraError("auth", `Missing secret: set JIRA_API_TOKEN. Create a token at ${TOKEN_PAGE} with the read:jira-work and read:jira-user scopes.`);
	}
	const cloudId = await findCloudId(site);
	const rejected = [];
	for (const api of [`${site.gateway}/ex/jira/${cloudId}`, site.origin]) {
		const conn = { api, site: site.origin };
		try {
			const me = await call(conn, "/rest/api/3/myself");
			if (typeof me?.accountId !== "string") throw new JiraError("invalid-data", "Jira /rest/api/3/myself returned no account.");
			return { ...conn, me };
		} catch (error) {
			if (![401, 403, 404].includes(error.status)) throw error;
			rejected.push(error);
		}
	}
	if (rejected.every((error) => error.status !== 401)) throw rejected.at(-1);
	throw authFailure(rejected.map((error) => clip(error.message, 90)));
}

function parseTime(value) {
	if (typeof value === "number" || /^\d+$/u.test(value ?? "")) {
		const amount = Number(value);
		return amount < 100_000_000_000 ? amount * 1000 : amount;
	}
	const ms = Date.parse(String(value ?? "").replace(/([+-]\d{2})(\d{2})$/u, "$1:$2"));
	return Number.isFinite(ms) ? ms : undefined;
}

function localTime(value) {
	const ms = parseTime(value);
	if (ms === undefined) return "unknown time";
	const offset = -new Date(ms).getTimezoneOffset();
	const shifted = new Date(ms + offset * 60_000).toISOString();
	const abs = Math.abs(offset);
	const zone = `${offset < 0 ? "-" : "+"}${String(Math.floor(abs / 60)).padStart(2, "0")}:${String(abs % 60).padStart(2, "0")}`;
	return `${shifted.slice(0, 10)} ${shifted.slice(11, 16)} ${zone}`;
}

function personName(user) {
	const name = typeof user?.displayName === "string" ? user.displayName.trim() : "";
	if (name.length === 0) return "";
	return /\S@\S/u.test(name) ? "[email hidden]" : name;
}

function inlineText(node) {
	const text = typeof node.text === "string" ? node.text : "";
	const href = (node.marks ?? []).find((mark) => mark.type === "link")?.attrs?.href;
	return typeof href === "string" && href !== text ? `${text} (${href})` : text;
}

function adfChildren(node, separator = "") {
	return (node.content ?? []).map(adfNode).filter((part) => part.length > 0).join(separator);
}

function adfList(node, marker) {
	return (node.content ?? [])
		.map((item, index) => {
			const nested = item.type === "listItem" || item.type === "blockTaskItem";
			const text = adfChildren(item, nested ? "\n" : "");
			return `${marker(item, index)} ${text.replace(/\n/gu, "\n  ")}`;
		})
		.join("\n");
}

function adfNode(node) {
	const attrs = node?.attrs ?? {};
	switch (node?.type) {
		case "text":
			return inlineText(node);
		case "hardBreak":
			return "\n";
		case "mention":
			return attrs.text ? `@${String(attrs.text).replace(/^@/u, "")}` : "@someone";
		case "emoji":
			return attrs.text ?? attrs.shortName ?? "";
		case "date":
			return Number.isFinite(Number(attrs.timestamp)) ? new Date(Number(attrs.timestamp)).toISOString().slice(0, 10) : "";
		case "status":
			return attrs.text ? `[${attrs.text}]` : "";
		case "inlineCard":
		case "blockCard":
		case "embedCard":
			return attrs.url ?? "";
		case "media":
		case "mediaInline":
			return attrs.alt ? `[file: ${attrs.alt}]` : "[file]";
		case "rule":
			return "---";
		case "bulletList":
			return adfList(node, () => "-");
		case "orderedList":
			return adfList(node, (_, index) => `${(attrs.order ?? 1) + index}.`);
		case "taskList":
			return adfList(node, (item) => (item.attrs?.state === "DONE" ? "- [x]" : "- [ ]"));
		case "decisionList":
			return adfList(node, () => "- Decision:");
		case "codeBlock":
			return `\`\`\`\n${adfChildren(node)}\n\`\`\``;
		case "heading":
			return `${"#".repeat(Math.min(6, (attrs.level ?? 1) + 1))} ${adfChildren(node)}`;
		case "tableRow":
			return `| ${(node.content ?? []).map((cell) => adfChildren(cell, " ").replace(/\n/gu, " ")).join(" | ")} |`;
		case "table":
			return adfChildren(node, "\n");
		case "expand":
		case "nestedExpand":
			return [attrs.title ?? "", adfChildren(node, "\n")].filter((part) => part.length > 0).join("\n");
		case "paragraph":
			return adfChildren(node);
		case "extension":
		case "inlineExtension":
		case "syncBlock":
			return "[embedded content not included]";
		default:
			return adfChildren(node ?? {}, "\n\n");
	}
}

function richText(value) {
	const text = typeof value === "string" ? value : value !== null && typeof value === "object" ? adfNode(value) : "";
	return text.replace(/[ \t]+\n/gu, "\n").replace(/\n{3,}/gu, "\n\n").trim();
}

function selectedProjects(config) {
	const keys = (Array.isArray(config.projectKeys) ? config.projectKeys : [])
		.map((key) => String(key).trim().toUpperCase())
		.filter((key) => key.length > 0);
	const invalid = keys.filter((key) => !/^[A-Z][A-Z0-9_]*$/u.test(key));
	if (invalid.length > 0) {
		throw new JiraError("not-configured", `config.projectKeys has values that are not project keys: ${invalid.join(", ")}. Use keys like KAN.`);
	}
	return [...new Set(keys)];
}

function monthsBack(config) {
	const months = Number(config.monthsBack ?? DEFAULT_MONTHS);
	if (!Number.isInteger(months) || months < 0) {
		throw new JiraError("not-configured", "config.monthsBack must be a whole number, 0 or more.");
	}
	return months;
}

async function listProjects(conn, keys = []) {
	const projects = [];
	for (let startAt = 0; ; ) {
		const page = await call(conn, "/rest/api/3/project/search", {
			query: [["startAt", String(startAt)], ["maxResults", "50"], ...keys.map((key) => ["keys", key])],
		});
		const values = Array.isArray(page?.values) ? page.values : [];
		projects.push(...values);
		startAt += values.length;
		if (values.length === 0 || page.isLast === true || startAt >= (page.total ?? Number.POSITIVE_INFINITY)) return projects;
	}
}

async function resolveScope(conn, config, warnings) {
	const requested = selectedProjects(config);
	const visible = new Set();
	for (let at = 0; at < requested.length; at += 50) {
		for (const project of await listProjects(conn, requested.slice(at, at + 50))) visible.add(String(project.key).toUpperCase());
	}
	const missing = requested.filter((key) => !visible.has(key));
	if (requested.length > 0 && visible.size === 0) {
		throw new JiraError("not-configured", `This account cannot see any of the selected projects: ${requested.join(", ")}.`);
	}
	if (missing.length > 0) warnings.push(`Skipped projects that this account cannot see: ${missing.join(", ")}.`);

	const months = monthsBack(config);
	const onlyMine = config.onlyMine !== false;
	const clauses = [
		...(visible.size > 0 ? [`project in (${[...visible].map((key) => `"${key}"`).join(", ")})`] : []),
		...(months > 0 ? [`updated >= -${Math.ceil(months * 30.5)}d`] : []),
		...(onlyMine ? ["(assignee = currentUser() OR reporter = currentUser() OR watcher = currentUser())"] : []),
	];
	const summary = [
		visible.size > 0 ? `projects ${[...visible].join(", ")}` : "all visible projects",
		months > 0 ? `updated in the last ${months} month(s)` : "any time",
		onlyMine ? "assigned to, reported by, or watched by you" : "everyone's issues",
	].join("; ");
	return { jql: clauses.length > 0 ? clauses.join(" AND ") : 'created >= "1970-01-01"', summary };
}

async function countIssues(conn, jql) {
	const { count } = await call(conn, "/rest/api/3/search/approximate-count", { body: { jql } });
	return Number.isFinite(count) ? count : null;
}

async function attempt(warnings, missing, work) {
	try {
		return await work();
	} catch (error) {
		if (!(error instanceof JiraError) || (RUN_FATAL_REASONS.has(error.reason) && error.status !== 401)) throw error;
		warnings.push(`${error.message}. ${missing}.`);
		return null;
	}
}

async function findSprintField(conn, warnings) {
	const fields = await attempt(warnings, "Sprint names are missing", () => call(conn, "/rest/api/3/field"));
	return (Array.isArray(fields) ? fields : []).find((field) => field.schema?.custom === SPRINT_FIELD_TYPE)?.id;
}

async function* searchIssues(conn, jql, fields, warnings) {
	const seenTokens = new Set();
	let nextPageToken;
	do {
		const page = await call(conn, "/rest/api/3/search/jql", {
			body: {
				jql: `${jql} ORDER BY updated DESC`,
				maxResults: PAGE_SIZE,
				fields,
				...(nextPageToken === undefined ? {} : { nextPageToken }),
			},
		});
		if (!Array.isArray(page?.issues)) throw new JiraError("invalid-data", "Jira /rest/api/3/search/jql returned no issue list.");
		for (const warning of page.warnings ?? []) {
			warnings.push(`Jira search: ${clip(typeof warning === "string" ? warning : JSON.stringify(warning))}`);
		}
		yield page.issues;
		nextPageToken = page.isLast === true ? undefined : (page.nextPageToken ?? undefined);
		if (seenTokens.has(nextPageToken)) throw new JiraError("invalid-data", "Jira returned the same search page twice.");
		if (nextPageToken !== undefined) seenTokens.add(nextPageToken);
	} while (nextPageToken !== undefined);
}

async function fetchComments(conn, issue, warnings) {
	const inline = issue.fields?.comment ?? {};
	const embedded = Array.isArray(inline.comments) ? inline.comments : [];
	const expected = inline.total ?? embedded.length;
	if (embedded.length >= expected) return { comments: embedded, omitted: 0 };
	const newest = await attempt(warnings, `Some comments of ${issue.key} are missing`, async () => {
		const comments = new Map();
		let total = expected;
		for (let startAt = 0; startAt < Math.min(total, MAX_COMMENTS); ) {
			const page = await call(conn, `/rest/api/3/issue/${encodeURIComponent(issue.id)}/comment`, {
				query: [["startAt", String(startAt)], ["maxResults", "100"], ["orderBy", "-created"]],
			});
			const values = Array.isArray(page?.comments) ? page.comments : [];
			for (const comment of values) comments.set(comment.id, comment);
			total = page?.total ?? total;
			startAt += values.length;
			if (values.length === 0) break;
		}
		return { comments: [...comments.values()], omitted: Math.max(0, total - comments.size) };
	});
	return newest ?? { comments: embedded, omitted: 0 };
}

async function fetchStatusChanges(conn, issues) {
	const changes = new Map();
	let nextPageToken;
	do {
		const page = await call(conn, "/rest/api/3/changelog/bulkfetch", {
			body: {
				issueIdsOrKeys: issues.map((issue) => String(issue.id)),
				fieldIds: ["status"],
				...(nextPageToken === undefined ? {} : { nextPageToken }),
			},
		});
		for (const log of page?.issueChangeLogs ?? []) {
			const id = String(log.issueId);
			const found = (log.changeHistories ?? []).flatMap((history) =>
				(history.items ?? [])
					.filter((item) => item.fieldId === "status" || item.field === "status")
					.map((item) => ({
						at: parseTime(history.created) ?? 0,
						who: personName(history.author),
						from: item.fromString ?? "?",
						to: Object.hasOwn(item, "toString") ? item.toString : "?",
					})),
			);
			const merged = [...(changes.get(id) ?? []), ...found].sort((a, b) => a.at - b.at);
			changes.set(id, merged.slice(-MAX_STATUS_CHANGES));
		}
		const token = page?.nextPageToken ?? undefined;
		if (token !== undefined && token === nextPageToken) throw new JiraError("invalid-data", "Jira returned the same changelog page twice.");
		nextPageToken = token;
	} while (nextPageToken !== undefined);
	return changes;
}

function createBoardLookup(conn, enabled, warnings) {
	const names = new Map();
	let active = enabled;
	return async (boardId) => {
		if (!active || boardId === undefined || boardId === null) return "";
		if (!names.has(boardId)) {
			const board = await attempt(warnings, "Board names are missing", () => call(conn, `/rest/agile/1.0/board/${encodeURIComponent(boardId)}`));
			if (board === null) active = false;
			names.set(boardId, typeof board?.name === "string" ? board.name : "");
		}
		return names.get(boardId);
	};
}

function isRestrictedComment(comment) {
	return comment.visibility?.value !== undefined || comment.jsdPublic === false;
}

function commentBlock(comment) {
	const limits = [
		...(comment.visibility?.value !== undefined ? [`restricted to ${comment.visibility.type ?? "group"} ${comment.visibility.value}`] : []),
		...(comment.jsdPublic === false ? ["internal note"] : []),
	];
	const header = `Comment by ${personName(comment.author) || "unknown"}, ${localTime(comment.created)}${limits.length > 0 ? ` [${limits.join(", ")}]` : ""}:`;
	return `${header}\n${richText(comment.body).replace(/\n{2,}/gu, "\n")}`;
}

function linkLine(link) {
	const other = link.outwardIssue ?? link.inwardIssue;
	if (other === undefined) return "";
	const relation = (link.outwardIssue ? link.type?.outward : link.type?.inward) ?? link.type?.name ?? "relates to";
	const summary = other.fields?.summary ? ` ${other.fields.summary}` : "";
	const status = other.fields?.status?.name ? ` (${other.fields.status.name})` : "";
	return `- ${relation} ${other.key}${summary}${status}`;
}

function section(title, lines) {
	return lines.length > 0 ? `${title}:\n${lines.join("\n")}` : "";
}

function issueDocument(conn, issue, { sprints, comments, omittedComments, changes }) {
	const fields = issue.fields ?? {};
	const { key } = issue;
	const projectKey = fields.project?.key ?? key.replace(/-\d+$/u, "");
	const parent = fields.parent;
	const parentType = parent?.fields?.issuetype;
	const title = `${key}: ${fields.summary ?? ""}`.trim();
	const labels = Array.isArray(fields.labels) ? fields.labels : [];
	const securityLevel = fields.security?.name;
	const attributes = [
		["Project", `${fields.project?.name ?? projectKey} (${projectKey})`],
		["Type", fields.issuetype?.name],
		["Status", fields.status?.name],
		["Priority", fields.priority?.name],
		["Assignee", personName(fields.assignee) || "unassigned"],
		["Reporter", personName(fields.reporter)],
		["Labels", labels.join(", ")],
		["Due", fields.duedate],
		["Created", localTime(fields.created)],
		["Updated", localTime(fields.updated)],
		[parentType?.hierarchyLevel === 1 ? "Epic" : "Parent", parent ? `${parent.key} ${parent.fields?.summary ?? ""}`.trim() : ""],
		["Sprint", sprints.map(({ name, state, board }) => `${name}${state ? ` (${state})` : ""}${board ? `, board ${board}` : ""}`).join("; ")],
		["Security level", securityLevel ? `${securityLevel} [restricted]` : ""],
		["Attachments", (fields.attachment ?? []).map((file) => file.filename).filter(Boolean).join(", ")],
	];
	const blocks = [
		`# ${title}\n${attributes
			.filter(([, value]) => typeof value === "string" && value.length > 0)
			.map(([name, value]) => `${name}: ${value}`)
			.join("\n")}`,
		richText(fields.description),
		section("Linked issues", (fields.issuelinks ?? []).map(linkLine).filter(Boolean)),
		section(
			"Recent status changes",
			changes.map(({ at, who, from, to }) => `- ${localTime(at)} ${from} -> ${to}${who ? ` by ${who}` : ""}`),
		),
		omittedComments > 0 ? `(${omittedComments} older comments not included)` : "",
		...comments.map(commentBlock),
	];
	const updatedAt = parseTime(fields.updated);
	return {
		docId: `issue-${key}`,
		hierarchy: ["projects", projectKey, key],
		title,
		content: blocks.filter((block) => block.length > 0).join("\n\n"),
		...(updatedAt !== undefined ? { publishedAt: updatedAt } : {}),
		metadata: {
			kind: "issue",
			key,
			projectKey,
			projectName: fields.project?.name ?? projectKey,
			type: fields.issuetype?.name,
			status: fields.status?.name,
			statusCategory: fields.status?.statusCategory?.key,
			priority: fields.priority?.name,
			assignee: personName(fields.assignee) || undefined,
			reporter: personName(fields.reporter) || undefined,
			labels,
			sprints: sprints.map(({ name }) => name),
			dueAt: fields.duedate ?? undefined,
			parentKey: parent?.key,
			restricted: securityLevel !== undefined || comments.some(isRestrictedComment),
			url: `${conn.site}/browse/${key}`,
		},
	};
}

async function describeSprints(value, boardName) {
	const sprints = [];
	for (const sprint of Array.isArray(value) ? value : []) {
		if (typeof sprint?.name !== "string") continue;
		sprints.push({ name: sprint.name, state: sprint.state, board: await boardName(sprint.boardId) });
	}
	return sprints;
}

function expiryWarning(config) {
	const raw = typeof config.tokenExpiresOn === "string" ? config.tokenExpiresOn.trim() : "";
	if (raw.length === 0) return "";
	const at = /^\d{4}-\d{2}-\d{2}$/u.test(raw) ? Date.parse(raw) : Number.NaN;
	if (Number.isNaN(at)) return "config.tokenExpiresOn is not a date like 2027-12-31, so no expiry notice is possible.";
	const days = Math.ceil((at - Date.now()) / DAY_MS);
	if (days > EXPIRY_NOTICE_DAYS) return "";
	return days > 0
		? `The Jira token expires in ${days} day(s), on ${raw}. Create a new one at ${TOKEN_PAGE}.`
		: `config.tokenExpiresOn (${raw}) has passed. If you already replaced the token, update that date.`;
}

function createCollector() {
	const documents = new Map();
	let used = 0;
	let tooLarge = 0;
	return {
		documents,
		get tooLarge() {
			return tooLarge;
		},
		get full() {
			return used > OUTPUT_BUDGET_BYTES * 0.95;
		},
		add(document) {
			if (documents.has(document.docId)) return;
			const size = Buffer.byteLength(JSON.stringify(document), "utf8") + 1;
			if (used + size > OUTPUT_BUDGET_BYTES) {
				tooLarge += 1;
				return;
			}
			used += size;
			documents.set(document.docId, document);
		},
	};
}

async function handleFetch(config) {
	const conn = await connect(config);
	const warnings = [expiryWarning(config)].filter((warning) => warning.length > 0);
	const { jql, summary } = await resolveScope(conn, config, warnings);
	const sprintField = await findSprintField(conn, warnings);
	const boardName = createBoardLookup(conn, config.includeBoardNames === true, warnings);
	const includeRestricted = config.includeRestricted !== false;
	const collector = createCollector();
	const hidden = { issues: 0, comments: 0 };
	let withHistory = config.includeStatusHistory !== false;
	let trimmedIssues = 0;
	let stoppedEarly = false;

	for await (const page of searchIssues(conn, jql, [...SEARCH_FIELDS, ...(sprintField ? [sprintField] : [])], warnings)) {
		if (collector.full) {
			stoppedEarly = true;
			break;
		}
		const issues = includeRestricted ? page : page.filter((issue) => !issue.fields?.security);
		hidden.issues += page.length - issues.length;
		const changes =
			withHistory && issues.length > 0
				? await attempt(warnings, "Status changes are missing", () => fetchStatusChanges(conn, issues))
				: new Map();
		if (changes === null) withHistory = false;
		for (const issue of issues) {
			const fetched = await fetchComments(conn, issue, warnings);
			const comments = fetched.comments
				.filter((comment) => includeRestricted || !isRestrictedComment(comment))
				.sort((a, b) => (parseTime(a.created) ?? 0) - (parseTime(b.created) ?? 0));
			hidden.comments += fetched.comments.length - comments.length;
			if (fetched.omitted > 0) trimmedIssues += 1;
			collector.add(
				issueDocument(conn, issue, {
					sprints: await describeSprints(issue.fields?.[sprintField], boardName),
					comments,
					omittedComments: fetched.omitted,
					changes: changes?.get(String(issue.id)) ?? [],
				}),
			);
		}
	}

	const documents = [...collector.documents.values()];
	if (stoppedEarly || collector.tooLarge > 0) {
		const total = await attempt(warnings, "The number of left-out issues is unknown", () => countIssues(conn, jql));
		const left = total === null ? "Some" : `About ${Math.max(collector.tooLarge, total - documents.length - hidden.issues)}`;
		warnings.push(`${left} issue(s) were left out because of the 16 MB limit. The ${documents.length} most recently updated issues that fit are searchable. Narrow projectKeys or monthsBack to cover the rest.`);
	}
	if (trimmedIssues > 0) warnings.push(`${trimmedIssues} issue(s) have more than ${MAX_COMMENTS} comments; only the newest ${MAX_COMMENTS} of each are searchable.`);
	if (hidden.issues + hidden.comments > 0) {
		warnings.push(`Left out ${hidden.issues} restricted issue(s) and ${hidden.comments} restricted comment(s), because includeRestricted is off.`);
	}
	if (documents.length === 0 && hidden.issues === 0 && collector.tooLarge === 0) {
		warnings.push(`Connected to ${conn.site}, but no issue matches the current settings (${summary}).`);
	}
	writeResponse({ ok: true, changed: true, documents, ...(warnings.length > 0 ? { warnings } : {}) });
}

async function handleHealthcheck(config) {
	const conn = await connect(config);
	const warnings = [expiryWarning(config)].filter((warning) => warning.length > 0);
	const { jql, summary } = await resolveScope(conn, config, warnings);
	const count = await countIssues(conn, jql);
	writeResponse({
		ok: true,
		message: [`Connected to ${conn.site} as ${personName(conn.me) || "your account"}. About ${count ?? "an unknown number of"} issue(s) match (${summary}).`, ...warnings].join(" "),
	});
}

async function handleOptions(config, params) {
	const field = typeof params?.field === "string" ? params.field.trim() : "";
	if (field !== "projectKeys") throw new JiraError("invalid-data", `Unsupported options field: ${field}`);
	const projects = await listProjects(await connect(config));
	if (projects.length === 0) throw new JiraError("empty", "This account cannot see any Jira project.");
	writeResponse({ ok: true, options: projects.map(({ key, name }) => ({ value: key, label: name, description: key })) });
}

function handlePreview(config, params) {
	const source = typeof params?.source === "string" ? params.source : "";
	const key = /issue-([A-Z][A-Z0-9_]*-\d+)/u.exec(source)?.[1];
	if (key === undefined) {
		writeResponse({ ok: true, preview: null });
		return;
	}
	const { origin } = resolveSite(config.baseUrl);
	writeResponse({
		ok: true,
		preview: {
			kind: "web",
			title: key,
			url: `${origin}/browse/${key}`,
			domain: new URL(origin).hostname,
			excerpt: `Jira issue ${key}`,
		},
	});
}

try {
	const req = readRequest();
	const config = req.config && typeof req.config === "object" ? req.config : {};
	accountEmail = typeof config.email === "string" ? config.email.trim() : "";
	interactive = req.op !== "fetch";
	if (req.op === "healthcheck") await handleHealthcheck(config);
	else if (req.op === "fetch") await handleFetch(config);
	else if (req.op === "options") await handleOptions(config, req.params);
	else if (req.op === "preview") handlePreview(config, req.params);
	else throw new JiraError("invalid-data", `Unsupported op: ${String(req.op)}`);
} catch (error) {
	writeResponse({
		ok: false,
		reason: error instanceof JiraError ? error.reason : "api-error",
		message: error instanceof Error ? error.message : String(error),
	});
}
