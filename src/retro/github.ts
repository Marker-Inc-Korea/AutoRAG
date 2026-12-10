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
}

export type GitHubFolderState = "exists" | "missing";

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

async function call(
	fetchImpl: GitHubFetch,
	url: string,
	init: RequestInit,
	allowNotFound = false,
): Promise<Record<string, unknown> | undefined> {
	const response = await fetchImpl(url, init);
	const text = await response.text();
	if (allowNotFound && response.status === 404) return undefined;
	if (!response.ok) {
		throw new GitHubPublishError(
			`GitHub ${init.method ?? "GET"} ${url} returned HTTP ${response.status}: ${bounded(text)}`,
		);
	}
	try {
		return JSON.parse(text) as Record<string, unknown>;
	} catch {
		throw new GitHubPublishError(`GitHub ${url} returned non-JSON: ${bounded(text)}`);
	}
}

export async function publishGitHubFile(
	request: GitHubPublishRequest,
	fetchImpl: GitHubFetch = fetch,
): Promise<GitHubPublishResult> {
	const repoName = `${request.repo.owner}/${request.repo.name}`;
	const repoUrl = `${request.apiBase}/repos/${request.repo.owner}/${request.repo.name}`;
	const auth = headers(request.token);

	const repo = await call(fetchImpl, repoUrl, { method: "GET", headers: auth });
	const isPrivate = repo?.private === true;
	if (!isPrivate && !request.allowPublicRepo) {
		throw new GitHubPublishError(
			`${repoName} is a public repository; pass --public to publish the retrospective there anyway.`,
		);
	}
	const branch =
		request.branch ?? (typeof repo?.default_branch === "string" ? repo.default_branch : undefined) ?? "main";

	const folderUrl = `${repoUrl}/contents/${githubContentsPath(request.folder)}?ref=${encodeURIComponent(branch)}`;
	const folderResponse = await fetchImpl(folderUrl, { method: "GET", headers: auth });
	const folderText = await folderResponse.text();
	let folderState: GitHubFolderState;
	if (folderResponse.status === 404) {
		folderState = "missing";
	} else if (!folderResponse.ok) {
		throw new GitHubPublishError(
			`GitHub GET ${folderUrl} returned HTTP ${folderResponse.status}: ${bounded(folderText)}`,
		);
	} else if (folderText.trimStart().startsWith("[")) {
		folderState = "exists";
	} else {
		throw new GitHubPublishError(`${repoName}:${request.folder} is a file, not a folder.`);
	}
	if (folderState === "missing") {
		if (request.confirmCreateFolder === undefined) {
			throw new GitHubPublishError(
				`${repoName} has no folder "${request.folder}" on ${branch}. Run interactively to confirm creating it, or create it on GitHub first.`,
			);
		}
		if (!(await request.confirmCreateFolder(request.folder, repoName, branch))) {
			throw new GitHubPublishError(
				`Not publishing: "${request.folder}" was not created in ${repoName}. Set publish.github.folder to the folder you already use.`,
			);
		}
	}

	const contentsUrl = `${repoUrl}/contents/${githubContentsPath(request.path)}`;
	const existing = await call(
		fetchImpl,
		`${contentsUrl}?ref=${encodeURIComponent(branch)}`,
		{ method: "GET", headers: auth },
		true,
	);
	const sha = typeof existing?.sha === "string" ? existing.sha : undefined;
	if (sha !== undefined && !request.overwrite) {
		throw new GitHubPublishError(
			`${repoName}:${request.path} already exists on ${branch}; pass --force to replace it.`,
		);
	}

	const written = await call(fetchImpl, contentsUrl, {
		method: "PUT",
		headers: { ...auth, "content-type": "application/json" },
		body: JSON.stringify({
			message: request.message,
			content: Buffer.from(request.content, "utf8").toString("base64"),
			branch,
			...(sha === undefined ? {} : { sha }),
		}),
	});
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
