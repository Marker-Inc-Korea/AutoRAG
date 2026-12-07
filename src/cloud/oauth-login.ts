import type { OAuthCredentials, OAuthLoginCallbacks } from "@earendil-works/pi-ai";
import { buildAuthorizeUrl } from "./authorize.ts";
import { parseCallbackInput, parseCallbackQuery, requireAuthorizationCode } from "./callback.ts";
import { DEFAULT_LOGIN_TIMEOUT_MS, startCallbackServer } from "./callback-server.ts";
import { createPkcePair, createState } from "./pkce.ts";
import { exchangeCodeForToken } from "./token.ts";

export interface LoginOptions {
	baseUrl: string;
	timeoutMs?: number;
	fetchImpl?: typeof fetch;
}

export function refreshDazziCredentials(credentials: OAuthCredentials): OAuthCredentials {
	return credentials;
}

export async function loginDazzi(callbacks: OAuthLoginCallbacks, options: LoginOptions): Promise<OAuthCredentials> {
	const { verifier, challenge } = createPkcePair();
	const state = createState();
	const server = await startCallbackServer({
		state,
		timeoutMs: options.timeoutMs ?? DEFAULT_LOGIN_TIMEOUT_MS,
		signal: callbacks.signal,
	});

	try {
		callbacks.onAuth({
			url: buildAuthorizeUrl({
				baseUrl: options.baseUrl,
				redirectUri: server.redirectUri,
				state,
				codeChallenge: challenge,
			}),
			instructions: `Waiting for the Dazzi Models sign-in callback on ${server.redirectUri}. If the browser cannot reach this machine, paste the final redirect URL or the code instead.`,
		});
		callbacks.onProgress?.(`Listening for the Dazzi Models sign-in callback on ${server.redirectUri}`);

		const outcome = await Promise.race([
			server.waitForCallback().then((params) => ({ params }) as const),
			callbacks
				.onPrompt({
					message:
						"Complete the Dazzi Models sign-in in your browser, or paste the final redirect URL / authorization code here:",
					placeholder: server.redirectUri,
					allowEmpty: true,
				})
				.then((value) => ({ value }) as const),
		]);

		const parsed = "params" in outcome ? parseCallbackQuery(outcome.params) : parseCallbackInput(outcome.value);
		const { code } = requireAuthorizationCode(parsed, state);

		const token = await exchangeCodeForToken({
			baseUrl: options.baseUrl,
			code,
			codeVerifier: verifier,
			redirectUri: server.redirectUri,
			signal: callbacks.signal,
			fetchImpl: options.fetchImpl,
		});

		return {
			access: token.accessToken,
			refresh: "",
			expires: Number.MAX_SAFE_INTEGER,
			...(token.email !== undefined ? { email: token.email } : {}),
		};
	} finally {
		server.close();
	}
}
