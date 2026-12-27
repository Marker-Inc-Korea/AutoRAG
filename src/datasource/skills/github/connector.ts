import type { ConnectorDocument, ConnectorFetchResult, DatasourceConnector } from "../../connector.ts";
import {
	asArray,
	asNumber,
	asRecord,
	asString,
	type HttpJsonResult,
	type HttpRequestOptions,
	httpJson,
	parseEpochMs,
	resolveToken,
} from "../../http.ts";

export interface GitHubConnectorOptions {
	readonly baseUrl?: string;
	readonly token?: string;
	readonly tokenEnv?: string;
	readonly repos?: readonly string[];
	readonly timeoutMs?: number;
	readonly fetchImpl?: typeof fetch;
	readonly maxPages?: number;
	readonly maxDocuments?: number;
}

type HttpFailure = Extract<HttpJsonResult, { ok: false }>;

interface CommentedRepo {
	readonly label: string;
	readonly url: string;
	readonly documentIndexes: ReadonlyMap<number, number>;
	readonly oldestCreatedAt: number;
}

const DEFAULT_BASE_URL = "https://api.github.com";
const DEFAULT_TOKEN_ENV = "GITHUB_TOKEN";
const DEFAULT_MAX_PAGES = 10;
const DEFAULT_MAX_DOCUMENTS = 500;

export class GitHubConnector implements DatasourceConnector {
	private readonly options: GitHubConnectorOptions;

	constructor(options: GitHubConnectorOptions = {}) {
		this.options = options;
	}

	async fetch(signal?: AbortSignal): Promise<ConnectorFetchResult> {
		const repos = this.options.repos ?? [];
		if (repos.length === 0) return { ok: false, reason: "not-configured", message: "no repositories configured" };
		const token = resolveToken(this.options.token, this.options.tokenEnv ?? DEFAULT_TOKEN_ENV);
		const baseUrl = this.options.baseUrl ?? DEFAULT_BASE_URL;
		const request = {
			headers: {
				Accept: "application/vnd.github+json",
				"X-GitHub-Api-Version": "2022-11-28",
				"User-Agent": "autorag-datasource",
				...(token !== undefined ? { Authorization: `Bearer ${token}` } : {}),
			},
			timeoutMs: this.options.timeoutMs,
			fetchImpl: this.options.fetchImpl,
			signal,
		};
		const maxPages = this.options.maxPages ?? DEFAULT_MAX_PAGES;
		const maxDocuments = this.options.maxDocuments ?? DEFAULT_MAX_DOCUMENTS;

		const documents: ConnectorDocument[] = [];
		const warnings: string[] = [];
		const commentedRepos: CommentedRepo[] = [];
		for (const repo of repos) {
			if (documents.length >= maxDocuments) break;
			const [owner, name] = repo.split("/", 2);
			if (owner === undefined || name === undefined || owner.length === 0 || name.length === 0) {
				warnings.push(`repository entry ${repos.indexOf(repo) + 1} is not owner/repo`);
				continue;
			}
			const documentIndexes = new Map<number, number>();
			let oldestCreatedAt = Number.POSITIVE_INFINITY;
			for (let page = 1; page <= maxPages && documents.length < maxDocuments; page += 1) {
				const url = `${baseUrl}/repos/${owner}/${name}/issues?state=all&per_page=100&page=${page}`;
				const result = await httpJson(url, request);
				if (!result.ok) {
					if (result.reason === "auth") return { ok: false, reason: "auth", message: "github: unauthorized" };
					if (result.reason === "rate-limited" || result.reason === "permission") {
						return { ok: false, reason: "rate-limited", message: "github: rate limited or forbidden" };
					}
					warnings.push(`repo ${owner}-${name} fetch failed: ${result.message}`);
					break;
				}
				const items = asArray(result.json);
				if (items.length === 0) break;
				for (const raw of items) {
					if (documents.length >= maxDocuments) break;
					const item = asRecord(raw);
					const number = asNumber(item?.number);
					const title = asString(item?.title);
					if (item === undefined || number === undefined || title === undefined) continue;
					const isPull = asRecord(item.pull_request) !== undefined;
					const body = asString(item.body) ?? "";
					const labels = asArray(item.labels)
						.map((label) => asString(asRecord(label)?.name))
						.filter((label): label is string => label !== undefined);
					if ((asNumber(item.comments) ?? 0) > 0) {
						documentIndexes.set(number, documents.length);
						oldestCreatedAt = Math.min(oldestCreatedAt, parseEpochMs(item.created_at) ?? 0);
					}
					documents.push({
						docId: `${owner}-${name}-${number}`,
						hierarchy: [owner, name, isPull ? "pulls" : "issues"],
						title: `#${number} ${title}`,
						content: body.length > 0 ? `${title}\n\n${body}` : title,
						publishedAt: parseEpochMs(item.updated_at),
						metadata: {
							state: asString(item.state) ?? "unknown",
							number,
							kind: isPull ? "pull" : "issue",
							labels,
						},
					});
				}
				if (items.length < 100) break;
			}
			if (documentIndexes.size > 0) {
				commentedRepos.push({
					label: `${owner}-${name}`,
					url: `${baseUrl}/repos/${owner}/${name}`,
					documentIndexes,
					oldestCreatedAt,
				});
			}
		}

		let rejected: HttpFailure | undefined;
		for (const repo of commentedRepos) {
			const threads = new Map<number, string[]>();
			const failure = rejected ?? (await fetchCommentThreads(repo, threads, maxPages, request));
			if (failure !== undefined) {
				warnings.push(`repo ${repo.label} comments fetch failed: ${failure.message}`);
				if (failure.reason === "auth" || failure.reason === "rate-limited" || failure.reason === "permission") {
					rejected = failure;
				}
			}
			for (const [number, index] of repo.documentIndexes) {
				const thread = threads.get(number);
				const document = documents[index];
				if (thread === undefined || document === undefined) continue;
				documents[index] = {
					...document,
					content: `${document.content}\n\n## Comments\n\n${thread.reverse().join("\n\n")}`,
				};
			}
		}

		return { ok: true, documents, ...(warnings.length > 0 ? { warnings } : {}) };
	}
}

async function fetchCommentThreads(
	repo: CommentedRepo,
	threads: Map<number, string[]>,
	maxPages: number,
	request: HttpRequestOptions,
): Promise<HttpFailure | undefined> {
	const since = encodeURIComponent(new Date(repo.oldestCreatedAt).toISOString());
	const seen = new Set<number>();
	for (let page = 1; page <= maxPages; page += 1) {
		const url = `${repo.url}/issues/comments?sort=created&direction=desc&per_page=100&page=${page}&since=${since}`;
		const result = await httpJson(url, request);
		if (!result.ok) return result;
		const items = asArray(result.json);
		for (const raw of items) {
			const comment = asRecord(raw);
			const id = asNumber(comment?.id);
			const number = commentIssueNumber(comment);
			const text = formatComment(comment);
			if (id === undefined || number === undefined || text === undefined || seen.has(id)) continue;
			seen.add(id);
			const thread = threads.get(number);
			if (thread === undefined) threads.set(number, [text]);
			else thread.push(text);
		}
		if (items.length < 100) break;
	}
	return undefined;
}

function commentIssueNumber(comment: Record<string, unknown> | undefined): number | undefined {
	const match = /\/issues\/(\d+)$/.exec(asString(comment?.issue_url) ?? "");
	return match?.[1] === undefined ? undefined : Number(match[1]);
}

function formatComment(comment: Record<string, unknown> | undefined): string | undefined {
	const body = asString(comment?.body)?.trim() ?? "";
	if (body.length === 0) return undefined;
	const author = asString(asRecord(comment?.user)?.login) ?? "unknown";
	const createdOn = asString(comment?.created_at)?.slice(0, 10);
	const link = asString(comment?.html_url);
	const heading = [
		`@${author} commented`,
		...(createdOn !== undefined ? [`on ${createdOn}`] : []),
		...(link !== undefined ? [`(${link})`] : []),
	].join(" ");
	return `${heading}:\n${body}`;
}
