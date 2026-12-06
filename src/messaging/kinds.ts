import { gmailKind } from "./channels/gmail.ts";
import { registerChannelKind } from "./registry.ts";

let registered = false;

export function registerBuiltinChannelKinds(): void {
	if (registered) return;
	registered = true;
	registerChannelKind(gmailKind);
}
