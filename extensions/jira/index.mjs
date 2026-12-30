import { readFileSync } from "node:fs";

const SEARCH_FIELDS = [
	"summary", "description", "status", "issuetype", "priority", "assignee", "reporter", "labels", "duedate",
	"created", "updated", "project", "parent", "issuelinks", "attachment", "comment", "security",
];
const SPRINT_FIELD_TYPE = "com.pyxis.greenhopper.jira:gh-sprint";
const INLINE_COMMENT_LIMIT = 20;
const MAX_STATUS_CHANGES = 5;
const MAX_OUTPUT_BYTES = 15 * 1024 * 1024;
const MAX_ATTEMPTS = 5;
const MAX_WAIT_SECONDS = { fetch: 120, interactive: 5 };
const TOKEN_HELP =
	"Create a token at https://id.atlassian.com/manage-profile/security/api-tokens with the read:jira-work and read:jira-user scopes.";
const BLOCK_NODES = new Set(["paragraph", "heading", "codeBlock", "listItem", "taskItem", "decisionItem", "tableRow", "rule", "media", "caption", "blockCard", "embedCard"]);

let maxWaitSeconds = MAX_WAIT_SECONDS.interactive;

class JiraError extends Error {
	constructor(reason, message, status) {
		super(message);
		this.reason = reason;
		this.status = status;
	}
}

function readRequest() {
	const raw = readFileSync(0, "utf8").trim();
	if (raw.length === 0) return { op: "healthcheck", config: {} };
	return JSON.parse(raw);
}

function writeResponse(payload) {
	process.stdout.write(`${JSON.stringify(payload)}\n`);
}

function resolveOrigin(baseUrl) {
	const url = URL.canParse(String(baseUrl ?? "").trim()) ? new URL(baseUrl.trim()) : undefined;
	const isLocal = url?.hostname === "localhost" || url?.hostname === "127.0.0.1";
	const isCloud = url?.protocol === "https:" && url.hostname.endsWith(".atlassian.net");
	if (!isLocal && !isCloud) {
		throw new JiraError(
			"not-configured",
			"Set Jira URL to your Jira Cloud address, like https://your-site.atlassian.net. Jira Data Center and custom domains are not supported.",
		);
	}
	return { origin: url.origin, gateway: isLocal ? url.origin : "https://api.atlassian.com" };
}

function resolveToken() {
	return (process.env.AUTORAG_EXT_SECRET_JIRA_API_TOKEN || process.env.JIRA_API_TOKEN || "").trim();
}

function statusToFailureReason(status) {
	if (status === 401) return "auth";
	if (status === 403) return "permission";
	if (status === 429) return "rate-limited";
	if (status >= 500) return "unavailable";
	return "api-error";
}

async function request(url, init) {
	for (let attempt = 1; ; attempt += 1) {
		let res;
		let body;
		let dropped;
		try {
			res = await fetch(url, init);
			body = await res.text();
		} catch (error) {
			dropped = new JiraError("unavailable", `Could not reach ${new URL(url).host}: ${error.cause?.message ?? error.message}`);
		}
		if (!dropped && res.ok) {
			try {
				return JSON.parse(body);
			} catch {
				throw new JiraError("invalid-data", `${url} did not return JSON. Check Jira URL.`);
			}
		}
		const wait = Number(res?.headers.get("retry-after")) || 2 ** (attempt - 1);
		const canRetry = dropped !== undefined || res.status === 429 || res.status >= 500;
		if (!canRetry || attempt === MAX_ATTEMPTS || wait > maxWaitSeconds) {
			if (dropped) throw dropped;
			const later = canRetry ? ` Try again in ${Math.ceil(wait / 60)} minute(s) or later.` : "";
			const message = `Jira answered ${res.status} on ${new URL(url).pathname}: ${body.slice(0, 200)}${later}`;
			throw new JiraError(statusToFailureReason(res.status), message, res.status);
		}
		await new Promise((done) => setTimeout(done, wait * 1000));
	}
}

function jiraGet(conn, path) {
	return request(`${conn.api}${path}`, { headers: conn.headers });
}

function jiraPost(conn, path, body) {
	return request(`${conn.api}${path}`, {
		method: "POST",
		headers: { ...conn.headers, "Content-Type": "application/json" },
		body: JSON.stringify(body),
	});
}

async function connect(config) {
	const { origin, gateway } = resolveOrigin(config.baseUrl);
	const token = resolveToken();
	const email = String(config.email ?? "").trim();
	if (email.length === 0) throw new JiraError("not-configured", "Set the email of the Atlassian account that created the token.");
	if (token.length === 0) throw new JiraError("auth", `Missing JIRA_API_TOKEN secret. ${TOKEN_HELP}`);
	const headers = { Authorization: `Basic ${Buffer.from(`${email}:${token}`).toString("base64")}`, Accept: "application/json" };
	const { cloudId } = await request(`${origin}/_edge/tenant_info`, {}).catch((error) => {
		if (error.status !== 404) throw error;
		throw new JiraError("not-configured", `No Jira Cloud site was found at ${origin}. Check Jira URL for typing errors.`);
	});
	const failures = [];
	for (const api of [`${gateway}/ex/jira/${cloudId}`, origin]) {
		try {
			const conn = { api, origin, headers };
			return { ...conn, me: await jiraGet(conn, "/rest/api/3/myself") };
		} catch (error) {
			if (![401, 403, 404].includes(error.status)) throw error;
			failures.push(error);
		}
	}
	const { reason, status } = failures.find((failure) => failure.status === 403) ?? failures.at(-1);
	throw new JiraError(reason, failures.map((failure) => failure.message).join(" / "), status);
}

function buildJql(config) {
	const projects = (Array.isArray(config.projectKeys) ? config.projectKeys : []).map((key) => String(key).trim()).filter(Boolean);
	const months = Number(config.monthsBack ?? 6);
	const clauses = [
		projects.length > 0 ? `project in (${projects.map((key) => JSON.stringify(key)).join(", ")})` : "",
		months > 0 ? `updated >= -${Math.ceil(months * 30.5)}d` : "",
		config.onlyMine !== false ? "(assignee = currentUser() OR reporter = currentUser() OR watcher = currentUser())" : "",
	].filter(Boolean);
	return `${clauses.join(" AND ") || 'created >= "1970-01-01"'} ORDER BY updated DESC`;
}

function dateText(timestamp) {
	const date = new Date(Number(timestamp));
	return Number.isNaN(date.getTime()) ? String(timestamp) : date.toISOString().slice(0, 10);
}

function personName(person) {
	return person?.displayName?.replace(/(\S)@\S+/gu, "$1");
}

function richText(node) {
	if (typeof node === "string") return node;
	if (node?.type === "doc") return (node.content ?? []).map((block) => richText(block).trim()).filter(Boolean).join("\n\n");
	const attrs = node?.attrs ?? {};
	const href = node?.marks?.find((mark) => mark.type === "link")?.attrs?.href;
	let own = node?.text ?? attrs.text ?? attrs.url ?? attrs.alt ?? attrs.shortName ?? "";
	if (node?.type === "hardBreak") own = "\n";
	if (node?.type === "date") own = dateText(attrs.timestamp);
	if (node?.type === "taskItem") own = attrs.state === "DONE" ? "[x] " : "[ ] ";
	if (node?.type === "decisionItem") own = "Decision: ";
	if (["expand", "nestedExpand"].includes(node?.type) && attrs.title) own = `${attrs.title}\n`;
	if (["status", "date", "inlineCard"].includes(node?.type)) own += " ";
	if (href && href !== own) own += ` ${href}`;
	const text = own + (node?.content ?? []).map(richText).join(node?.type === "tableRow" ? " " : "");
	return BLOCK_NODES.has(node?.type) ? `${text.trimEnd()}\n` : text;
}

function minute(raw) {
	return String(raw ?? "").slice(0, 16).replace("T", " ");
}

function byCreated(a, b) {
	return Date.parse(a.created) - Date.parse(b.created);
}

function parseEpoch(raw) {
	const ms = Date.parse(raw ?? "");
	return Number.isFinite(ms) ? ms : undefined;
}

function isRestricted(comment) {
	return Boolean(comment.visibility) || comment.jsdPublic === false;
}

async function fetchComments(conn, issue) {
	const inline = issue.fields.comment?.comments ?? [];
	const total = issue.fields.comment?.total ?? inline.length;
	if (inline.length >= total && inline.length < INLINE_COMMENT_LIMIT) return inline;
	const comments = [];
	for (;;) {
		const page = await jiraGet(conn, `/rest/api/3/issue/${issue.id}/comment?startAt=${comments.length}&maxResults=100`);
		comments.push(...(page.comments ?? []));
		if (!page.comments?.length || comments.length >= page.total) return comments;
	}
}

function statusChanges(issue, statusNames) {
	return [...(issue.changelog?.histories ?? [])]
		.sort(byCreated)
		.flatMap((history) =>
			(history.items ?? [])
				.filter((item) => item.field === "status")
				.map((item) => [statusNames.get(item.from) ?? item.fromString, statusNames.get(item.to) ?? item.toString])
				.filter(([from, to]) => from !== to)
				.map(([from, to]) => `- ${minute(history.created)} ${from} -> ${to} by ${personName(history.author) ?? "unknown"}`),
		)
		.slice(-MAX_STATUS_CHANGES);
}

function linkLine(link, showDetails) {
	const other = link.outwardIssue ?? link.inwardIssue;
	const relation = link.outwardIssue ? link.type?.outward : link.type?.inward;
	if (!showDetails) return `- ${relation} ${other?.key}`;
	return `- ${relation} ${other?.key} ${other?.fields?.summary ?? ""} (${other?.fields?.status?.name ?? "unknown"})`;
}

function issueDocument(conn, issue, { comments, sprints, statusNames, includeRestricted }) {
	const { key, fields } = issue;
	const project = fields.project ?? {};
	const title = `${key}: ${fields.summary ?? ""}`;
	const url = `${conn.origin}/browse/${key}`;
	const links = (fields.issuelinks ?? []).map((link) => linkLine(link, includeRestricted));
	const changes = statusChanges(issue, statusNames);
	const lines = [
		`# ${title}`,
		`Project: ${project.name} (${project.key})`,
		`Type: ${fields.issuetype?.name}`,
		`Status: ${fields.status?.name}`,
		fields.priority ? `Priority: ${fields.priority.name}` : "",
		`Assignee: ${personName(fields.assignee) ?? "unassigned"}`,
		fields.reporter ? `Reporter: ${personName(fields.reporter)}` : "",
		fields.labels?.length > 0 ? `Labels: ${[...fields.labels].sort().join(", ")}` : "",
		fields.duedate ? `Due: ${fields.duedate}` : "Due: none",
		`Created: ${minute(fields.created)}`,
		fields.parent ? `Parent: ${fields.parent.key} ${includeRestricted ? (fields.parent.fields?.summary ?? "") : ""}`.trimEnd() : "",
		sprints.length > 0 ? `Sprint: ${sprints.map(({ name, state }) => `${name} (${state})`).join(", ")}` : "",
		fields.security ? `Security level: ${fields.security.name}` : "",
		fields.attachment?.length > 0 ? `Attachments (names only): ${fields.attachment.map((file) => file.filename).sort().join(", ")}` : "",
		fields.description ? `\n${richText(fields.description).trim()}` : "",
		links.length > 0 ? `\nLinked issues:\n${links.join("\n")}` : "",
		changes.length > 0 ? `\nRecent status changes:\n${changes.join("\n")}` : "",
		...comments.map(
			(comment) =>
				`\nComment by ${personName(comment.author) ?? "unknown"}, ${minute(comment.created)}${isRestricted(comment) ? " [restricted]" : ""}:\n${richText(comment.body).trim()}`,
		),
	].filter((line) => line.length > 0);
	const docId = `issue-${key}`;
	return {
		docId,
		hierarchy: ["projects", project.key ?? key.split("-")[0], key],
		title,
		content: lines.join("\n"),
		publishedAt: parseEpoch(fields.updated),
		metadata: {
			kind: "issue",
			docId,
			title,
			key,
			projectKey: project.key,
			projectName: project.name,
			type: fields.issuetype?.name,
			status: fields.status?.name,
			statusCategory: fields.status?.statusCategory?.key,
			assignee: personName(fields.assignee),
			authorName: personName(fields.reporter),
			labels: fields.labels ?? [],
			sprints: sprints.map(({ name }) => name),
			dueAt: fields.duedate ?? undefined,
			restricted: Boolean(fields.security) || comments.some(isRestricted),
			url,
		},
	};
}

function expiryWarning(expiresOn) {
	if (!expiresOn) return [];
	const days = Math.ceil((Date.parse(expiresOn) - Date.now()) / 86_400_000);
	if (Number.isNaN(days)) return [`Token Expiry Date "${expiresOn}" is not a date. Write it like 2027-12-30.`];
	return days <= 14 ? [`The Jira API token expires on ${expiresOn}. ${TOKEN_HELP}`] : [];
}

async function handleHealthcheck(config) {
	const conn = await connect(config);
	await jiraPost(conn, "/rest/api/3/search/jql", { jql: buildJql(config), maxResults: 1 });
	writeResponse({ ok: true, message: `Connected to ${conn.origin} as ${personName(conn.me)}` });
}

async function handleFetch(config) {
	const conn = await connect(config);
	const allFields = await jiraGet(conn, "/rest/api/3/field");
	const sprintField = allFields.find((field) => field.schema?.custom === SPRINT_FIELD_TYPE)?.id;
	const statuses = await jiraGet(conn, "/rest/api/3/status");
	const statusNames = new Map(statuses.map(({ id, name }) => [id, name]));
	const includeRestricted = config.includeRestricted !== false;
	const jql = buildJql(config);
	const fields = [...SEARCH_FIELDS, ...(sprintField ? [sprintField] : [])];
	const documents = [];
	const warnings = expiryWarning(config.tokenExpiresOn);
	let bytes = 0;
	let nextPageToken;

	do {
		const page = await jiraPost(conn, "/rest/api/3/search/jql", { jql, fields, expand: "changelog", maxResults: 100, nextPageToken });
		for (const issue of page.issues) {
			if (!includeRestricted && issue.fields.security) continue;
			const comments = (await fetchComments(conn, issue))
				.filter((comment) => includeRestricted || !isRestricted(comment))
				.sort(byCreated);
			const sprints = issue.fields[sprintField] ?? [];
			const document = issueDocument(conn, issue, { comments, sprints, statusNames, includeRestricted });
			bytes += Buffer.byteLength(JSON.stringify(document)) + 1;
			if (bytes > MAX_OUTPUT_BYTES) {
				throw new JiraError(
					"not-configured",
					`Too many issues for one refresh: only the newest ${documents.length}, updated since ${minute(issue.fields.updated).slice(0, 10)}, would fit; stopped at ${issue.key}. The previous index was kept. Choose fewer Projects, lower Months Back, or turn on Only My Issues.`,
				);
			}
			documents.push(document);
		}
		if (page.nextPageToken && page.nextPageToken === nextPageToken) {
			throw new JiraError("invalid-data", "Jira returned the same page of search results twice. The previous index was kept. Try again later.");
		}
		nextPageToken = page.nextPageToken ?? undefined;
	} while (nextPageToken !== undefined);

	writeResponse({ ok: true, changed: true, documents, ...(warnings.length > 0 ? { warnings } : {}) });
}

function handleSearchFilters() {
	const openFilters = {
		assignee: "Filter by part of the assignee's display name",
		label: "Filter by exact label",
		sprint: "Filter by part of a sprint name",
		due: "Filter by the start of the due date: 2027-01-08 for a day, 2027-01 for a month, or several days for a week",
	};
	writeResponse({
		ok: true,
		filters: Object.entries(openFilters).map(([name, description]) => ({ name, description, values: [] })),
	});
}

async function handleOptions(config, params) {
	if (params?.field !== "projectKeys") throw new JiraError("invalid-data", `Unsupported options field: ${params?.field}`);
	const conn = await connect(config);
	const options = [];
	for (let page; page === undefined || page.isLast === false; ) {
		page = await jiraGet(conn, `/rest/api/3/project/search?startAt=${options.length}&maxResults=50`);
		options.push(...page.values.map(({ key, name }) => ({ value: key, label: name, description: key })));
	}
	writeResponse({ ok: true, options });
}

function handlePreview(config, params) {
	const key = /issue-([A-Z][A-Z0-9_]*-\d+)/u.exec(params?.source ?? "")?.[1];
	if (key === undefined) {
		writeResponse({ ok: true, preview: null });
		return;
	}
	const { origin } = resolveOrigin(config.baseUrl);
	writeResponse({
		ok: true,
		preview: { kind: "web", title: key, url: `${origin}/browse/${key}`, domain: new URL(origin).hostname, excerpt: `Jira issue ${key}` },
	});
}

try {
	const req = readRequest();
	const config = req.config && typeof req.config === "object" ? req.config : {};
	if (req.op === "fetch") maxWaitSeconds = MAX_WAIT_SECONDS.fetch;
	if (req.op === "healthcheck") await handleHealthcheck(config);
	else if (req.op === "fetch") await handleFetch(config);
	else if (req.op === "options") await handleOptions(config, req.params);
	else if (req.op === "searchFilters") handleSearchFilters();
	else if (req.op === "preview") handlePreview(config, req.params);
	else writeResponse({ ok: false, reason: "invalid-data", message: `Unsupported op: ${String(req.op)}` });
} catch (error) {
	const message = error instanceof Error ? error.message : String(error);
	writeResponse({
		ok: false,
		reason: error.reason ?? "api-error",
		message: error.status === 401 ? `Jira did not accept the email and token. The token may have expired, been revoked, or lack a scope. ${TOKEN_HELP} (${message})` : message,
	});
}
