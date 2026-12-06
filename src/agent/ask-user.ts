import { createRequire } from "node:module";
import { dirname, join } from "node:path";

export const ASK_USER_TOOL_NAME = "ask_user";

export function resolveAskUserExtensionPath(): string {
	const manifest = createRequire(import.meta.url).resolve("pi-ask-user/package.json");
	return join(dirname(manifest), "index.ts");
}
