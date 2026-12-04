import type { SecretStore } from "../types.ts";
import { type GoogleClient, GoogleOAuthError, RELOGIN_HINT, refreshAccessToken } from "./oauth.ts";

export { osSecretStore } from "./secret-store.ts";

/** One keychain service for every Gmail login; the account is the address, so two mailboxes never collide. */
export const GMAIL_KEYCHAIN_SERVICE = "autorag-gmail-oauth";

export interface StoredGmailLogin {
	readonly version: 1;
	readonly email: string;
	readonly clientId: string;
	readonly clientSecret: string;
	readonly refreshToken: string;
	readonly accessToken?: string;
	/** Epoch milliseconds. */
	readonly expiresAt?: number;
	readonly scopes: readonly string[];
}

export function memorySecretStore(): SecretStore {
	const values = new Map<string, string>();
	const key = (service: string, account: string) => `${service}\u0000${account}`;
	return {
		async get(service, account) {
			return values.get(key(service, account));
		},
		async set(service, account, value) {
			values.set(key(service, account), value);
		},
		async delete(service, account) {
			values.delete(key(service, account));
		},
	};
}

export interface GmailTokenSourceOptions {
	readonly store: SecretStore;
	readonly fetch: typeof fetch;
	readonly email: string;
	readonly now?: () => number;
}

export interface GmailTokenSource {
	read(): Promise<StoredGmailLogin | undefined>;
	save(login: StoredGmailLogin): Promise<void>;
	forget(): Promise<void>;
	/** A token that is good for at least a minute; `force` asks Google for a new one first. */
	accessToken(options?: { readonly force?: boolean }): Promise<string>;
}

const MARGIN_MS = 60_000;

/** The stored login for one mailbox, and a way to get a working access token from it (refreshing, one request at a time). */
export function createGmailTokenSource(options: GmailTokenSourceOptions): GmailTokenSource {
	const { store, email } = options;
	const now = options.now ?? Date.now;
	let refreshing: Promise<string> | undefined;

	const read = async (): Promise<StoredGmailLogin | undefined> => {
		const raw = await store.get(GMAIL_KEYCHAIN_SERVICE, email);
		if (raw === undefined) return undefined;
		try {
			const parsed = JSON.parse(raw) as StoredGmailLogin;
			return parsed.version === 1 && typeof parsed.refreshToken === "string" ? parsed : undefined;
		} catch {
			return undefined;
		}
	};
	const save = (login: StoredGmailLogin) => store.set(GMAIL_KEYCHAIN_SERVICE, email, JSON.stringify(login));

	const refresh = async (login: StoredGmailLogin): Promise<string> => {
		const client: GoogleClient = { clientId: login.clientId, clientSecret: login.clientSecret };
		const fresh = await refreshAccessToken(options.fetch, client, login.refreshToken, now);
		await save({ ...login, accessToken: fresh.accessToken, expiresAt: fresh.expiresAt });
		return fresh.accessToken;
	};

	return {
		read,
		save,
		forget: () => store.delete(GMAIL_KEYCHAIN_SERVICE, email),
		async accessToken(call = {}) {
			const login = await read();
			if (login === undefined) {
				throw new GoogleOAuthError(`There is no Gmail login for ${email}. ${RELOGIN_HINT}`, true);
			}
			if (call.force !== true && login.accessToken !== undefined && (login.expiresAt ?? 0) - MARGIN_MS > now()) {
				return login.accessToken;
			}
			refreshing ??= refresh(login).finally(() => {
				refreshing = undefined;
			});
			return refreshing;
		},
	};
}
