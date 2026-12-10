export const VELOG_POST_HOST = "https://velog.io";

export const VELOG_ERROR_BODY_CHARS = 500;

const WRITE_POST_MUTATION = `mutation WritePost($title: String, $body: String, $tags: [String], $is_markdown: Boolean, $is_temp: Boolean, $is_private: Boolean, $url_slug: String, $thumbnail: String, $meta: JSON, $series_id: ID, $token: String) {
  writePost(title: $title, body: $body, tags: $tags, is_markdown: $is_markdown, is_temp: $is_temp, is_private: $is_private, url_slug: $url_slug, thumbnail: $thumbnail, meta: $meta, series_id: $series_id, token: $token) {
    id
    user { id username }
    url_slug
  }
}`;

export interface VelogCredentials {
	readonly accessToken: string;
	readonly refreshToken?: string;
}

export interface VelogPostRequest {
	readonly endpoint: string;
	readonly credentials: VelogCredentials;
	readonly title: string;
	readonly body: string;
	readonly tags: readonly string[];
	readonly urlSlug: string;
	readonly isPrivate: boolean;
}

export interface VelogPostResult {
	readonly id: string;
	readonly username: string;
	readonly urlSlug: string;
	readonly url: string;
	readonly isPrivate: boolean;
}

export type VelogFetch = (url: string, init: RequestInit) => Promise<Response>;

export class VelogPublishError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "VelogPublishError";
	}
}

export function velogCookie(credentials: VelogCredentials): string {
	const parts = [`access_token=${credentials.accessToken}`];
	if (credentials.refreshToken !== undefined) parts.push(`refresh_token=${credentials.refreshToken}`);
	return parts.join("; ");
}

export function velogPostUrl(username: string, urlSlug: string): string {
	return `${VELOG_POST_HOST}/@${encodeURIComponent(username)}/${encodeURIComponent(urlSlug)}`;
}

export function velogWritePostBody(request: VelogPostRequest): string {
	return JSON.stringify({
		operationName: "WritePost",
		query: WRITE_POST_MUTATION,
		variables: {
			title: request.title,
			body: request.body,
			tags: [...request.tags],
			is_markdown: true,
			is_temp: false,
			is_private: request.isPrivate,
			url_slug: request.urlSlug,
			thumbnail: null,
			meta: {},
			series_id: null,
		},
	});
}

function bounded(text: string): string {
	return text.length <= VELOG_ERROR_BODY_CHARS ? text : `${text.slice(0, VELOG_ERROR_BODY_CHARS)}…`;
}

interface WritePostPayload {
	readonly data?: {
		readonly writePost?: {
			readonly id?: unknown;
			readonly url_slug?: unknown;
			readonly user?: { readonly username?: unknown } | null;
		} | null;
	} | null;
	readonly errors?: readonly { readonly message?: unknown }[];
}

export async function publishVelogPost(
	request: VelogPostRequest,
	fetchImpl: VelogFetch = fetch,
): Promise<VelogPostResult> {
	const response = await fetchImpl(request.endpoint, {
		method: "POST",
		headers: {
			"content-type": "application/json",
			cookie: velogCookie(request.credentials),
		},
		body: velogWritePostBody(request),
	});
	const text = await response.text();
	if (!response.ok) {
		throw new VelogPublishError(`velog ${request.endpoint} returned HTTP ${response.status}: ${bounded(text)}`);
	}
	let payload: WritePostPayload;
	try {
		payload = JSON.parse(text) as WritePostPayload;
	} catch {
		throw new VelogPublishError(`velog ${request.endpoint} returned non-JSON: ${bounded(text)}`);
	}
	const messages = (payload.errors ?? []).map((error) => String(error.message ?? "unknown error"));
	if (messages.length > 0) throw new VelogPublishError(`velog writePost failed: ${bounded(messages.join("; "))}`);
	const post = payload.data?.writePost;
	const username = post?.user?.username;
	if (typeof post?.id !== "string" || typeof post.url_slug !== "string" || typeof username !== "string") {
		throw new VelogPublishError(
			`velog writePost returned no post; the access token may be expired or invalid: ${bounded(text)}`,
		);
	}
	return {
		id: post.id,
		username,
		urlSlug: post.url_slug,
		url: velogPostUrl(username, post.url_slug),
		isPrivate: request.isPrivate,
	};
}
