export const GITHUB_ERROR_BODY_CHARS = 500;

export interface GitHubRepoRef {
	readonly owner: string;
	readonly name: string;
}

export interface GitHubPublishRequest {
	readonly apiBase: string;
	readonly token: string;
	readonly repo: GitHubRepoRef;
	readonly branch?: string;
	readonly folder: string;
	readonly path: string;
	readonly content: string;
	readonly message: string;
	readonly allowPublicRepo: boolean;
	readonly overwrite: boolean;
	readonly confirmCreateFolder?: (folder: string, repo: string, branch: string) => Promise<boolean>;
	readonly preflight?: GitHubPreflight;
}

export type GitHubFolderState = "exists" | "missing";

export type GitHubTarget = Omit<GitHubPublishRequest, "path" | "content" | "message">;

export interface GitHubPreflight {
	readonly repo: string;
	readonly branch: string;
	readonly isPrivate: boolean;
	readonly folderState: GitHubFolderState;
}

export interface GitHubPublishResult {
	readonly repo: string;
	readonly branch: string;
	readonly path: string;
	readonly url: string;
	readonly created: boolean;
	readonly folderCreated: boolean;
	readonly isPrivate: boolean;
}

export type GitHubFetch = (url: string, init: RequestInit) => Promise<Response>;

export class GitHubPublishError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "GitHubPublishError";
	}
}

const REPO_PATTERN = /^([A-Za-z0-9-]+)\/([A-Za-z0-9._-]+)$/u;

export function parseGitHubRepo(value: string): GitHubRepoRef | undefined {
	const match = REPO_PATTERN.exec(value.trim());
	if (match?.[1] === undefined || match[2] === undefined) return undefined;
	return { owner: match[1], name: match[2] };
}

export function githubContentsPath(path: string): string {
	return path
		.split("/")
		.filter((segment) => segment.length > 0)
		.map((segment) => encodeURIComponent(segment))
		.join("/");
}

function bounded(text: string): string {
	return text.length <= GITHUB_ERROR_BODY_CHARS ? text : `${text.slice(0, GITHUB_ERROR_BODY_CHARS)}…`;
}

function headers(token: string): Record<string, string> {
	return {
		accept: "application/vnd.github+json",
		authorization: `Bearer ${token}`,
		"x-github-api-version": "2022-11-28",
		"user-agent": "autorag-retro",
	};
}

function statusHint(status: number, repoName: string): string {
	if (status === 401) {
		return "\nThe token was rejected (expired, revoked, or not a GitHub token). Fix or unset GITHUB_TOKEN; when it is unset the gh login token is used.";
	}
	if (status === 403)
		return `\nThe token cannot write to ${repoName}; it needs contents write access (classic scope: repo).`;
	if (status === 404) {
		return `\n${repoName} was not found, or the token cannot see it. Create it with: gh repo create ${repoName} --private --add-readme`;
	}
	return "";
}

async function call(
	fetchImpl: GitHubFetch,
	url: string,
	init: RequestInit,
	repoName: string,
	allowNotFound = false,
): Promise<Record<string, unknown> | undefined> {
	const response = await fetchImpl(url, init);
	const text = await response.text();
	if (allowNotFound && response.status === 404) return undefined;
	if (!response.ok) {
		throw new GitHubPublishError(
			`GitHub ${init.method ?? "GET"} ${url} returned HTTP ${response.status}: ${bounded(text)}${statusHint(response.status, repoName)}`,
		);
	}
	try {
		return JSON.parse(text) as Record<string, unknown>;
	} catch {
		throw new GitHubPublishError(`GitHub ${url} returned non-JSON: ${bounded(text)}`);
	}
}

function repoParts(target: GitHubTarget): { repoName: string; repoUrl: string; auth: Record<string, string> } {
	return {
		repoName: `${target.repo.owner}/${target.repo.name}`,
		repoUrl: `${target.apiBase}/repos/${target.repo.owner}/${target.repo.name}`,
		auth: headers(target.token),
	};
}

export async function preflightGitHub(target: GitHubTarget, fetchImpl: GitHubFetch = fetch): Promise<GitHubPreflight> {
	const { repoName, repoUrl, auth } = repoParts(target);
	const repo = await call(fetchImpl, repoUrl, { method: "GET", headers: auth }, repoName);
	const isPrivate = repo?.private === true;
	if (!isPrivate && !target.allowPublicRepo) {
		throw new GitHubPublishError(
			`${repoName} is a public repository; pass --public to publish the retrospective there anyway.`,
		);
	}
	const branch =
		target.branch ?? (typeof repo?.default_branch === "string" ? repo.default_branch : undefined) ?? "main";

	const folderUrl = `${repoUrl}/contents/${githubContentsPath(target.folder)}?ref=${encodeURIComponent(branch)}`;
	const folderResponse = await fetchImpl(folderUrl, { method: "GET", headers: auth });
	const folderText = await folderResponse.text();
	let folderState: GitHubFolderState;
	if (folderResponse.status === 404) {
		folderState = "missing";
	} else if (!folderResponse.ok) {
		throw new GitHubPublishError(
			`GitHub GET ${folderUrl} returned HTTP ${folderResponse.status}: ${bounded(folderText)}${statusHint(folderResponse.status, repoName)}`,
		);
	} else if (folderText.trimStart().startsWith("[")) {
		folderState = "exists";
	} else {
		throw new GitHubPublishError(`${repoName}:${target.folder} is a file, not a folder.`);
	}
	if (folderState === "missing") {
		if (target.confirmCreateFolder === undefined) {
			throw new GitHubPublishError(
				`${repoName} has no folder "${target.folder}" on ${branch}. Run interactively to confirm creating it, or create it on GitHub first.`,
			);
		}
		if (!(await target.confirmCreateFolder(target.folder, repoName, branch))) {
			throw new GitHubPublishError(
				`Not publishing: "${target.folder}" was not created in ${repoName}. Set publish.github.folder to the folder you already use.`,
			);
		}
	}
	return { repo: repoName, branch, isPrivate, folderState };
}

export async function publishGitHubFile(
	request: GitHubPublishRequest,
	fetchImpl: GitHubFetch = fetch,
): Promise<GitHubPublishResult> {
	const { repoName, repoUrl, auth } = repoParts(request);
	const { branch, isPrivate, folderState } = request.preflight ?? (await preflightGitHub(request, fetchImpl));

	const contentsUrl = `${repoUrl}/contents/${githubContentsPath(request.path)}`;
	const existing = await call(
		fetchImpl,
		`${contentsUrl}?ref=${encodeURIComponent(branch)}`,
		{ method: "GET", headers: auth },
		repoName,
		true,
	);
	const sha = typeof existing?.sha === "string" ? existing.sha : undefined;
	if (sha !== undefined && !request.overwrite) {
		throw new GitHubPublishError(
			`${repoName}:${request.path} already exists on ${branch}; pass --force to replace it.`,
		);
	}

	const written = await call(
		fetchImpl,
		contentsUrl,
		{
			method: "PUT",
			headers: { ...auth, "content-type": "application/json" },
			body: JSON.stringify({
				message: request.message,
				content: Buffer.from(request.content, "utf8").toString("base64"),
				branch,
				...(sha === undefined ? {} : { sha }),
			}),
		},
		repoName,
	);
	const content = written?.content as Record<string, unknown> | undefined;
	const url =
		typeof content?.html_url === "string"
			? content.html_url
			: `https://github.com/${repoName}/blob/${branch}/${request.path}`;
	return {
		repo: repoName,
		branch,
		path: request.path,
		url,
		created: sha === undefined,
		folderCreated: folderState === "missing",
		isPrivate,
	};
}

export interface GitHubAuth {
	readonly apiBase: string;
	readonly token: string;
}

export const GITHUB_PRIVATE_REPO_LIST_LIMIT = 100;

export async function githubLogin(auth: GitHubAuth, fetchImpl: GitHubFetch = fetch): Promise<string> {
	const user = await call(fetchImpl, `${auth.apiBase}/user`, { method: "GET", headers: headers(auth.token) }, "user");
	if (typeof user?.login !== "string") throw new GitHubPublishError(`GitHub ${auth.apiBase}/user returned no login.`);
	return user.login;
}

export async function listPrivateRepos(auth: GitHubAuth, fetchImpl: GitHubFetch = fetch): Promise<string[]> {
	const url = `${auth.apiBase}/user/repos?visibility=private&affiliation=owner&sort=pushed&per_page=${GITHUB_PRIVATE_REPO_LIST_LIMIT}`;
	const response = await fetchImpl(url, { method: "GET", headers: headers(auth.token) });
	const text = await response.text();
	if (!response.ok) {
		throw new GitHubPublishError(`GitHub GET ${url} returned HTTP ${response.status}: ${bounded(text)}`);
	}
	let parsed: unknown;
	try {
		parsed = JSON.parse(text);
	} catch {
		throw new GitHubPublishError(`GitHub ${url} returned non-JSON: ${bounded(text)}`);
	}
	if (!Array.isArray(parsed)) return [];
	return parsed.flatMap((repo) =>
		typeof repo === "object" && repo !== null && repo.private === true && typeof repo.full_name === "string"
			? [repo.full_name as string]
			: [],
	);
}

export async function createPrivateRepo(
	auth: GitHubAuth,
	repo: GitHubRepoRef,
	login: string,
	fetchImpl: GitHubFetch = fetch,
): Promise<string> {
	const repoName = `${repo.owner}/${repo.name}`;
	const url = repo.owner === login ? `${auth.apiBase}/user/repos` : `${auth.apiBase}/orgs/${repo.owner}/repos`;
	const created = await call(
		fetchImpl,
		url,
		{
			method: "POST",
			headers: { ...headers(auth.token), "content-type": "application/json" },
			body: JSON.stringify({
				name: repo.name,
				private: true,
				auto_init: true,
				description: "Work logs and retrospectives from autorag retro",
			}),
		},
		repoName,
	);
	if (created?.private !== true) {
		throw new GitHubPublishError(
			`GitHub created ${repoName} but did not report it as private; check its visibility.`,
		);
	}
	return typeof created.full_name === "string" ? created.full_name : repoName;
}

export type GitHubRepoVisibility = "private" | "public" | "missing";

export async function githubRepoVisibility(
	auth: GitHubAuth,
	repo: GitHubRepoRef,
	fetchImpl: GitHubFetch = fetch,
): Promise<GitHubRepoVisibility> {
	const repoName = `${repo.owner}/${repo.name}`;
	const found = await call(
		fetchImpl,
		`${auth.apiBase}/repos/${repoName}`,
		{ method: "GET", headers: headers(auth.token) },
		repoName,
		true,
	);
	if (found === undefined) return "missing";
	return found.private === true ? "private" : "public";
}
