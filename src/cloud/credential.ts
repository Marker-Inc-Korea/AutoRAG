import { join } from "node:path";
import { getAgentDir, readStoredCredential } from "@earendil-works/pi-coding-agent";
import { PROVIDER_ID } from "./config.ts";
import { resolveCredentialKey } from "./models.ts";

export const DAZZI_LOGIN_REQUIRED_MESSAGE =
	"Dazzi Models needs a sign-in: run `autorag tui`, then `/login` and choose Dazzi Models.";

export function readDazziLoginToken(agentDir: string = getAgentDir()): string | undefined {
	if (process.env.AUTORAG_AUTH_MODE === "environment") return undefined;
	return resolveCredentialKey(readStoredCredential(PROVIDER_ID, join(agentDir, "auth.json")));
}

export function isDazziSignedIn(agentDir: string = getAgentDir()): boolean {
	return readDazziLoginToken(agentDir) !== undefined;
}
