import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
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
	readonly statePath?: string;
	readonly includeReviewComments?: boolean;
	readonly timeoutMs?: number;
	readonly fetchImpl?: typeof fetch;
	readonly maxPages?: number;
	readonly maxDocuments?: number;
}

type HttpFailure = Extract<HttpJsonResult, { ok: false }>;

interface RepoSyncState {
	readonly syncedAt: string;
	readonly docs: Record<string, string>;
}

interface GitHubSyncState {
	readonly version: number;
	readonly repos: Record<string, RepoSyncState>;
}

interface CommentedRepo {
	readonly repoKey: string;
	readonly label: string;
	readonly url: string;
	readonly incremental: boolean;
	readonly documentIndexes: ReadonlyMap<number, number>;
	readonly pullDocumentIndexes: ReadonlyMap<number, number>;
	readonly oldestCreatedAt: number;
	readonly oldestPullCreatedAt: number;
}

const DEFAULT_BASE_URL = "https://api.github.com";
const DEFAULT_TOKEN_ENV = "GITHUB_TOKEN";
const DEFAULT_MAX_PAGES = 10;
const DEFAULT_MAX_DOCUMENTS = 500;
const STATE_VERSION = 1;
const INCREMENTAL_PER_ISSUE_THRESHOLD = 10;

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
		const request: HttpRequestOptions = {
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
		const includeReviewComments = this.options.includeReviewComments !== false;
		const stateful = this.options.statePath !== undefined;
		const previousState = stateful ? this.loadState() : { version: STATE_VERSION, repos: {} };
		const nextReposState: Record<string, RepoSyncState> = {};
		const activeRepoKeys = new Set<string>();

		const documents: ConnectorDocument[] = [];
		const warnings: string[] = [];
		const commentedRepos: CommentedRepo[] = [];
		const repoPendingCursor = new Map<
			string,
			{
				readonly prior: RepoSyncState | undefined;
				readonly docs: Record<string, string>;
				readonly latestUpdatedAtMs: number;
				readonly failed: boolean;
			}
		>();

		for (const repo of repos) {
			if (documents.length >= maxDocuments) break;
			const [owner, name] = repo.split("/", 2);
			if (owner === undefined || name === undefined || owner.length === 0 || name.length === 0) {
				warnings.push(`repository entry ${repos.indexOf(repo) + 1} is not owner/repo`);
				continue;
			}
			const repoKey = `${owner}/${name}`;
			activeRepoKeys.add(repoKey);
			const prior = stateful ? previousState.repos[repoKey] : undefined;
			const nextDocs: Record<string, string> = prior ? { ...prior.docs } : {};
			let latestUpdatedAtMs = prior ? (parseEpochMs(prior.syncedAt) ?? 0) : 0;
			let repoFailed = false;
			const documentIndexes = new Map<number, number>();
			const pullDocumentIndexes = new Map<number, number>();
			let oldestCreatedAt = Number.POSITIVE_INFINITY;
			let oldestPullCreatedAt = Number.POSITIVE_INFINITY;

			for (let page = 1; page <= maxPages && documents.length < maxDocuments; page += 1) {
				const sinceParam = prior ? `&since=${encodeURIComponent(prior.syncedAt)}` : "";
				const url = `${baseUrl}/repos/${owner}/${name}/issues?state=all&sort=updated&direction=desc&per_page=100&page=${page}${sinceParam}`;
				const result = await httpJson(url, request);
				if (!result.ok) {
					if (result.reason === "auth") return { ok: false, reason: "auth", message: "github: unauthorized" };
					if (result.reason === "rate-limited" || result.reason === "permission") {
						return { ok: false, reason: "rate-limited", message: "github: rate limited or forbidden" };
					}
					warnings.push(`repo ${owner}-${name} fetch failed: ${result.message}`);
					repoFailed = true;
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
					const docId = `${owner}-${name}-${number}`;
					const updatedAtRaw = asString(item.updated_at) ?? "";
					const updatedAtMs = parseEpochMs(item.updated_at);
					if (updatedAtMs !== undefined && updatedAtMs > latestUpdatedAtMs) {
						latestUpdatedAtMs = updatedAtMs;
					}
					if (prior !== undefined && updatedAtRaw.length > 0 && prior.docs[docId] === updatedAtRaw) {
						continue;
					}
					const isPull = asRecord(item.pull_request) !== undefined;
					const body = asString(item.body) ?? "";
					const author = asString(asRecord(item.user)?.login);
					const htmlUrl = asString(item.html_url);
					const labels = asArray(item.labels)
						.map((label) => asString(asRecord(label)?.name))
						.filter((label): label is string => label !== undefined);
					const docIndex = documents.length;
					if ((asNumber(item.comments) ?? 0) > 0) {
						documentIndexes.set(number, docIndex);
						oldestCreatedAt = Math.min(oldestCreatedAt, parseEpochMs(item.created_at) ?? 0);
					}
					if (includeReviewComments && isPull) {
						pullDocumentIndexes.set(number, docIndex);
						oldestPullCreatedAt = Math.min(oldestPullCreatedAt, parseEpochMs(item.created_at) ?? 0);
					}
					nextDocs[docId] = updatedAtRaw;
					documents.push({
						docId,
						hierarchy: [owner, name, isPull ? "pulls" : "issues"],
						title: `#${number} ${title}`,
						content: body.length > 0 ? `${title}\n\n${body}` : title,
						publishedAt: updatedAtMs,
						metadata: {
							state: asString(item.state) ?? "unknown",
							number,
							kind: isPull ? "pull" : "issue",
							repo: repoKey,
							labels,
							...(author !== undefined ? { author } : {}),
							...(htmlUrl !== undefined ? { url: htmlUrl } : {}),
						},
					});
				}
				if (items.length < 100) break;
			}

			repoPendingCursor.set(repoKey, {
				prior,
				docs: nextDocs,
				latestUpdatedAtMs,
				failed: repoFailed,
			});

			if (documentIndexes.size > 0 || pullDocumentIndexes.size > 0) {
				commentedRepos.push({
					repoKey,
					label: `${owner}-${name}`,
					url: `${baseUrl}/repos/${owner}/${name}`,
					incremental: prior !== undefined,
					documentIndexes,
					pullDocumentIndexes,
					oldestCreatedAt,
					oldestPullCreatedAt,
				});
			}
		}

		let rejected: HttpFailure | undefined;
		const commentFailedRepos = new Set<string>();
		for (const repo of commentedRepos) {
			let repoCommentRejected = false;
			if (repo.documentIndexes.size > 0) {
				const threads = new Map<number, string[]>();
				const failure =
					rejected ??
					(repo.incremental && repo.documentIndexes.size <= INCREMENTAL_PER_ISSUE_THRESHOLD
						? await fetchPerIssueComments(repo, threads, maxPages, request)
						: await fetchCommentThreads(repo, threads, maxPages, request));
				if (failure !== undefined) {
					warnings.push(`repo ${repo.label} comments fetch failed: ${failure.message}`);
					commentFailedRepos.add(repo.repoKey);
					if (failure.reason === "auth" || failure.reason === "rate-limited" || failure.reason === "permission") {
						rejected = failure;
						repoCommentRejected = true;
					}
				}
				for (const [number, index] of repo.documentIndexes) {
					const thread = threads.get(number);
					const document = documents[index];
					if (thread === undefined || thread.length === 0 || document === undefined) continue;
					documents[index] = {
						...document,
						content: `${document.content}\n\n## Comments\n\n${thread.join("\n\n")}`,
					};
				}
			}

			if (includeReviewComments && repo.pullDocumentIndexes.size > 0 && !repoCommentRejected) {
				const reviewThreads = new Map<number, string[]>();
				const failure =
					rejected ??
					(repo.incremental && repo.pullDocumentIndexes.size <= INCREMENTAL_PER_ISSUE_THRESHOLD
						? await fetchPerPullReviewComments(repo, reviewThreads, maxPages, request)
						: await fetchPullReviewThreads(repo, reviewThreads, maxPages, request));
				if (failure !== undefined && failure.message !== "http-404") {
					warnings.push(`repo ${repo.label} review comments fetch failed: ${failure.message}`);
					commentFailedRepos.add(repo.repoKey);
					if (failure.reason === "auth" || failure.reason === "rate-limited" || failure.reason === "permission") {
						rejected = failure;
					}
				}
				for (const [number, index] of repo.pullDocumentIndexes) {
					const thread = reviewThreads.get(number);
					const document = documents[index];
					if (thread === undefined || thread.length === 0 || document === undefined) continue;
					documents[index] = {
						...document,
						content: `${document.content}\n\n## Review Comments\n\n${thread.join("\n\n")}`,
					};
				}
			}
		}

		if (stateful) {
			const deletedDocIds: string[] = [];
			for (const [repoKey, priorRepo] of Object.entries(previousState.repos)) {
				if (!activeRepoKeys.has(repoKey)) {
					deletedDocIds.push(...Object.keys(priorRepo.docs));
				}
			}
			for (const [repoKey, pending] of repoPendingCursor) {
				if (pending.failed || commentFailedRepos.has(repoKey)) {
					if (pending.prior !== undefined) nextReposState[repoKey] = pending.prior;
					continue;
				}
				const syncedAt =
					pending.latestUpdatedAtMs > 0
						? new Date(pending.latestUpdatedAtMs).toISOString()
						: (pending.prior?.syncedAt ?? new Date().toISOString());
				nextReposState[repoKey] = { syncedAt, docs: pending.docs };
			}
			this.saveState({ version: STATE_VERSION, repos: nextReposState });
			const changed = documents.length > 0 || deletedDocIds.length > 0;
			return {
				ok: true,
				documents,
				changed,
				deletedDocIds,
				...(warnings.length > 0 ? { warnings } : {}),
			};
		}

		return { ok: true, documents, ...(warnings.length > 0 ? { warnings } : {}) };
	}

	private loadState(): GitHubSyncState {
		const statePath = this.options.statePath;
		if (statePath === undefined || !existsSync(statePath)) return { version: STATE_VERSION, repos: {} };
		try {
			const parsed = JSON.parse(readFileSync(statePath, "utf8")) as GitHubSyncState;
			if (parsed.version !== STATE_VERSION || typeof parsed.repos !== "object" || parsed.repos === null) {
				return { version: STATE_VERSION, repos: {} };
			}
			const repos: Record<string, RepoSyncState> = {};
			for (const [key, value] of Object.entries(parsed.repos)) {
				if (
					typeof value === "object" &&
					value !== null &&
					typeof value.syncedAt === "string" &&
					typeof value.docs === "object" &&
					value.docs !== null
				) {
					const docs: Record<string, string> = {};
					for (const [docId, updatedAt] of Object.entries(value.docs)) {
						if (typeof updatedAt === "string") docs[docId] = updatedAt;
					}
					repos[key] = { syncedAt: value.syncedAt, docs };
				}
			}
			return { version: STATE_VERSION, repos };
		} catch {
			return { version: STATE_VERSION, repos: {} };
		}
	}

	private saveState(state: GitHubSyncState): void {
		const statePath = this.options.statePath;
		if (statePath === undefined) return;
		try {
			mkdirSync(dirname(statePath), { recursive: true });
			writeFileSync(statePath, `${JSON.stringify(state)}\n`, "utf8");
		} catch {}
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
	let failure: HttpFailure | undefined;
	for (let page = 1; page <= maxPages; page += 1) {
		const url = `${repo.url}/issues/comments?sort=created&direction=desc&per_page=100&page=${page}&since=${since}`;
		const result = await httpJson(url, request);
		if (!result.ok) {
			failure = result;
			break;
		}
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
	for (const thread of threads.values()) thread.reverse();
	return failure;
}

async function fetchPerIssueComments(
	repo: CommentedRepo,
	threads: Map<number, string[]>,
	maxPages: number,
	request: HttpRequestOptions,
): Promise<HttpFailure | undefined> {
	for (const number of repo.documentIndexes.keys()) {
		const seen = new Set<number>();
		const list: string[] = [];
		for (let page = 1; page <= maxPages; page += 1) {
			const url = `${repo.url}/issues/${number}/comments?per_page=100&page=${page}`;
			const result = await httpJson(url, request);
			if (!result.ok) return result;
			const items = asArray(result.json);
			for (const raw of items) {
				const comment = asRecord(raw);
				const id = asNumber(comment?.id);
				const text = formatComment(comment);
				if (id === undefined || text === undefined || seen.has(id)) continue;
				seen.add(id);
				list.push(text);
			}
			if (items.length < 100) break;
		}
		if (list.length > 0) threads.set(number, list);
	}
	return undefined;
}

async function fetchPullReviewThreads(
	repo: CommentedRepo,
	threads: Map<number, string[]>,
	maxPages: number,
	request: HttpRequestOptions,
): Promise<HttpFailure | undefined> {
	const since = encodeURIComponent(new Date(repo.oldestPullCreatedAt).toISOString());
	const seen = new Set<number>();
	let failure: HttpFailure | undefined;
	for (let page = 1; page <= maxPages; page += 1) {
		const url = `${repo.url}/pulls/comments?sort=created&direction=desc&per_page=100&page=${page}&since=${since}`;
		const result = await httpJson(url, request);
		if (!result.ok) {
			failure = result;
			break;
		}
		const items = asArray(result.json);
		for (const raw of items) {
			const comment = asRecord(raw);
			const id = asNumber(comment?.id);
			const number = reviewCommentPullNumber(comment);
			const text = formatReviewComment(comment);
			if (id === undefined || number === undefined || text === undefined || seen.has(id)) continue;
			seen.add(id);
			const thread = threads.get(number);
			if (thread === undefined) threads.set(number, [text]);
			else thread.push(text);
		}
		if (items.length < 100) break;
	}
	for (const thread of threads.values()) thread.reverse();
	return failure;
}

async function fetchPerPullReviewComments(
	repo: CommentedRepo,
	threads: Map<number, string[]>,
	maxPages: number,
	request: HttpRequestOptions,
): Promise<HttpFailure | undefined> {
	for (const number of repo.pullDocumentIndexes.keys()) {
		const seen = new Set<number>();
		const list: string[] = [];
		for (let page = 1; page <= maxPages; page += 1) {
			const url = `${repo.url}/pulls/${number}/comments?per_page=100&page=${page}`;
			const result = await httpJson(url, request);
			if (!result.ok) return result;
			const items = asArray(result.json);
			for (const raw of items) {
				const comment = asRecord(raw);
				const id = asNumber(comment?.id);
				const text = formatReviewComment(comment);
				if (id === undefined || text === undefined || seen.has(id)) continue;
				seen.add(id);
				list.push(text);
			}
			if (items.length < 100) break;
		}
		if (list.length > 0) threads.set(number, list);
	}
	return undefined;
}

function commentIssueNumber(comment: Record<string, unknown> | undefined): number | undefined {
	const match = /\/issues\/(\d+)$/.exec(asString(comment?.issue_url) ?? "");
	return match?.[1] === undefined ? undefined : Number(match[1]);
}

function reviewCommentPullNumber(comment: Record<string, unknown> | undefined): number | undefined {
	const match = /\/pulls\/(\d+)$/.exec(asString(comment?.pull_request_url) ?? "");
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

function formatReviewComment(comment: Record<string, unknown> | undefined): string | undefined {
	const body = asString(comment?.body)?.trim() ?? "";
	if (body.length === 0) return undefined;
	const author = asString(asRecord(comment?.user)?.login) ?? "unknown";
	const filePath = asString(comment?.path);
	const createdOn = asString(comment?.created_at)?.slice(0, 10);
	const link = asString(comment?.html_url);
	const heading = [
		`@${author} reviewed`,
		...(filePath !== undefined ? [`on ${filePath}`] : []),
		...(createdOn !== undefined ? [`on ${createdOn}`] : []),
		...(link !== undefined ? [`(${link})`] : []),
	].join(" ");
	return `${heading}:\n${body}`;
}
