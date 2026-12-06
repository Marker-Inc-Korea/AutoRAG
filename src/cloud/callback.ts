import { DazziOAuthError } from "./errors.ts";

export interface CallbackResult {
	code?: string;
	error?: string;
	state?: string;
}

export function parseCallbackQuery(params: URLSearchParams): CallbackResult {
	const result: CallbackResult = {};
	const code = params.get("code");
	const error = params.get("error");
	const state = params.get("state");
	if (code !== null && code !== "") result.code = code;
	if (error !== null && error !== "") result.error = error;
	if (state !== null && state !== "") result.state = state;
	return result;
}

export function parseCallbackInput(input: string): CallbackResult {
	const trimmed = input.trim();
	if (trimmed === "") {
		throw new DazziOAuthError("Dazzi Models sign-in failed: nothing was pasted.");
	}
	if (/^https?:\/\//i.test(trimmed)) {
		try {
			return parseCallbackQuery(new URL(trimmed).searchParams);
		} catch {
			throw new DazziOAuthError("Dazzi Models sign-in failed: the pasted URL is not valid.");
		}
	}
	const query = trimmed.startsWith("?") ? trimmed.slice(1) : trimmed;
	if (!query.includes(" ")) {
		const params = new URLSearchParams(query);
		if (params.has("code") || params.has("error") || params.has("state")) {
			return parseCallbackQuery(params);
		}
	}
	return { code: trimmed };
}

export function requireAuthorizationCode(result: CallbackResult, expectedState: string): { code: string } {
	if (result.state !== undefined && result.state !== expectedState) {
		throw new DazziOAuthError(
			"Dazzi Models sign-in failed: state mismatch (the callback did not originate from this login attempt).",
		);
	}
	if (result.error !== undefined) {
		throw new DazziOAuthError(
			result.error === "access_denied"
				? "Dazzi Models sign-in was cancelled in the browser."
				: `Dazzi Models sign-in failed: ${result.error}.`,
		);
	}
	if (result.code === undefined) {
		throw new DazziOAuthError("Dazzi Models sign-in failed: the callback carried no authorization code.");
	}
	return { code: result.code };
}
