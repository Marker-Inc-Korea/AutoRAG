import { AUTHORIZE_PATH, normalizeBaseUrl, OAUTH_CLIENT_ID } from "./config.ts";

export interface AuthorizeUrlParams {
	baseUrl: string;
	redirectUri: string;
	state: string;
	codeChallenge: string;
}

export function buildAuthorizeUrl(params: AuthorizeUrlParams): string {
	const url = new URL(`${normalizeBaseUrl(params.baseUrl)}${AUTHORIZE_PATH}`);
	url.searchParams.set("client", OAUTH_CLIENT_ID);
	url.searchParams.set("redirect_uri", params.redirectUri);
	url.searchParams.set("state", params.state);
	url.searchParams.set("code_challenge", params.codeChallenge);
	url.searchParams.set("code_challenge_method", "S256");
	return url.toString();
}
