import type { KeyPair } from "./crypto.ts";
import type { WebSocketLike } from "./protocol.ts";

export interface RelayUrlOptions {
	readonly relayUrl: string;
	readonly accountToken: string;
	readonly deviceId: string;
	readonly deviceName: string;
	readonly platform: string;
	readonly gatewayId?: string;
	readonly identity: KeyPair;
	/** Also send the token as `?token=` for runtimes whose WebSocket cannot set headers. Off by default: URLs get logged. */
	readonly tokenInQuery?: boolean;
}

export function defaultSocket(url: string, headers: Record<string, string>): WebSocketLike {
	const Ctor = globalThis.WebSocket as unknown as new (
		url: string,
		init: { headers: Record<string, string> },
	) => WebSocketLike;
	return new Ctor(url, { headers });
}

export const clearing =
	<A>(timer: ReturnType<typeof setTimeout>, settle: (arg: A) => void) =>
	(arg: A): void => {
		clearTimeout(timer);
		settle(arg);
	};

export function buildRelayUrl(options: RelayUrlOptions): string {
	const base = new URL(options.relayUrl);
	base.protocol = base.protocol === "https:" ? "wss:" : base.protocol === "http:" ? "ws:" : base.protocol;
	base.pathname = `${base.pathname.replace(/\/+$/, "")}/ws`;
	const query = base.searchParams;
	query.set("deviceId", options.deviceId);
	query.set("deviceName", options.deviceName);
	query.set("platform", options.platform);
	query.set("idPub", options.identity.publicKey);
	if (options.gatewayId !== undefined) query.set("gatewayId", options.gatewayId);
	if (options.tokenInQuery === true) query.set("token", options.accountToken);
	return base.toString();
}
