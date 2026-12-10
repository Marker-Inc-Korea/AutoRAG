import {
	type GoogleClient,
	GoogleOAuthError,
	type GoogleTokens,
	refreshAccessToken,
} from "../../../messaging/gmail/oauth.ts";
import { osSecretStore } from "../../../messaging/gmail/secret-store.ts";
import type { SecretStore } from "../../../messaging/types.ts";
import { asRecord } from "../../http.ts";

export const DRIVE_SCOPE = "https://www.googleapis.com/auth/drive.readonly";
export const DRIVE_SERVICE = "autorag-google-drive-oauth";
export const DRIVE_LOGIN_HINT =
	"Run autorag connect google-drive --client-json FILE (optionally select --folder FOLDER_ID).";
export function isDriveId(value: unknown): value is string {
	return typeof value === "string" && /^[A-Za-z0-9_-]+$/.test(value) && value !== "root";
}

export async function saveDriveLogin(folderId: string, client: GoogleClient, tokens: GoogleTokens, store: SecretStore) {
	if (!isDriveId(folderId)) throw new Error("Invalid Google Drive folder ID.");
	await store.set(DRIVE_SERVICE, folderId, JSON.stringify({ ...client, refreshToken: tokens.refreshToken }));
}

export function driveAccessToken(folderId: string, store = osSecretStore(), fetchImpl = globalThis.fetch) {
	let cached: { accessToken: string; expiresAt: number } | undefined;
	let pending: Promise<{ accessToken: string; expiresAt: number }> | undefined;
	async function refresh() {
		if (!isDriveId(folderId)) throw new GoogleOAuthError(DRIVE_LOGIN_HINT, true);
		const raw = await store.get(DRIVE_SERVICE, folderId);
		if (!raw) throw new GoogleOAuthError(DRIVE_LOGIN_HINT, true);
		let login: Record<string, unknown> | undefined;
		try {
			login = asRecord(JSON.parse(raw));
		} catch {}
		if (
			!login ||
			typeof login.clientId !== "string" ||
			typeof login.clientSecret !== "string" ||
			typeof login.refreshToken !== "string"
		) {
			throw new GoogleOAuthError(`Invalid saved Drive login. ${DRIVE_LOGIN_HINT}`, true);
		}
		return refreshAccessToken(
			fetchImpl,
			{ clientId: login.clientId, clientSecret: login.clientSecret },
			login.refreshToken,
			Date.now,
			DRIVE_LOGIN_HINT,
		);
	}
	return async (force = false) => {
		if (!force && cached && cached.expiresAt - Date.now() > 60_000) return cached.accessToken;
		pending ??= refresh().finally(() => {
			pending = undefined;
		});
		cached = await pending;
		return cached.accessToken;
	};
}
