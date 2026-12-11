import { existsSync } from "node:fs";
import { asRecord } from "../../datasource/http.ts";
import { DRIVE_LOGIN_HINT, DRIVE_SCOPE, isDriveId, saveDriveLogin } from "../../datasource/skills/google-drive/auth.ts";
import { DriveClient } from "../../datasource/skills/google-drive/client.ts";
import { openInBrowser, resolveGoogleClient } from "../../messaging/gmail/login.ts";
import { loginWithBrowser } from "../../messaging/gmail/oauth.ts";
import { osSecretStore } from "../../messaging/gmail/secret-store.ts";
import { runCommand } from "../../messaging/run-command.ts";
import { readRawConfigObject, writeConfigObject } from "../config.ts";
import type { CommandContext } from "./types.ts";

export async function connectGoogleDrive(
	ctx: CommandContext,
	configPath: string,
	env: Record<string, string | undefined>,
) {
	if (ctx.flags.logout || ctx.flags.draft || ctx.flags.email)
		throw new Error("The --logout, --draft and --email options apply to Gmail.");
	const requestedFolder = ctx.flags.folder ?? "root";
	if (requestedFolder !== "root" && !isDriveId(requestedFolder))
		throw new Error("--folder needs the ID from a Google Drive folder URL.");
	const clientJson = ctx.flags["client-json"];
	const client = resolveGoogleClient({ env, ...(typeof clientJson === "string" ? { clientJson } : {}) });
	const tokens = await loginWithBrowser({
		client,
		fetch: globalThis.fetch,
		requiredScope: DRIVE_SCOPE,
		reloginHint: DRIVE_LOGIN_HINT,
		openUrl: async (url) => {
			ctx.stderr(`Open this address to authorize Google Drive:\n${url}`);
			if (ctx.flags["no-browser"] !== true) await openInBrowser(url, process.platform, runCommand);
		},
	});
	let folderId: string;
	try {
		folderId = (await new DriveClient(requestedFolder, async () => tokens.accessToken).checkFolder()).id;
	} catch (error) {
		const reason = error instanceof Error ? error.message : String(error);
		throw new Error(
			`${reason} No new login was saved. Retry with an accessible folder, or remove this authorization in your Google Account's connected apps.`,
		);
	}
	const raw = existsSync(configPath) ? readRawConfigObject(configPath) : { searchPaths: [] };
	const datasources = asRecord(raw.datasources) ?? {};
	const existing = asRecord(datasources["google-drive"]);
	const connector = asRecord(existing?.connector);
	if (existing?.type !== undefined && existing.type !== "google-drive")
		throw new Error("The google-drive connection name is in use by another datasource.");
	await saveDriveLogin(folderId, client, tokens, osSecretStore());
	writeConfigObject(configPath, {
		...raw,
		datasources: {
			...datasources,
			"google-drive": { ...existing, enabled: true, connector: { ...connector, folderId } },
		},
	});
	const next = "autorag refresh --method datasources";
	ctx.stdout(
		ctx.json
			? JSON.stringify({ datasource: "google-drive", folderId, next })
			: `Google Drive folder connected. Run ${next}.`,
	);
	return 0;
}
