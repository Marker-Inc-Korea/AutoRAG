import { z } from "zod";

const peerSchema = z.object({
	deviceId: z.string(),
	deviceName: z.string().optional(),
	platform: z.string().optional(),
	idPub: z.string(),
	gatewayId: z.string().optional(),
});

/** Set by the relay itself on `/mcp` calls it authenticated with an OAuth grant; never derived from HTTP headers. */
const principalSchema = z.object({
	kind: z.literal("oauth-grant"),
	grantId: z.string(),
	clientId: z.string(),
	clientName: z.string(),
});

const handshakeBase = { sessionId: z.string(), from: z.string(), to: z.string(), nonce: z.string(), sig: z.string() };

const relayWireSchema = z.discriminatedUnion("type", [
	z.object({ type: z.literal("welcome"), peers: z.array(peerSchema) }),
	z.object({ type: z.literal("peer_joined"), peer: peerSchema }),
	z.object({ type: z.literal("peer_left"), deviceId: z.string() }),
	z.object({ type: z.literal("handshake_init"), ...handshakeBase, ephPub: z.string() }),
	z.object({
		type: z.literal("handshake_ack"),
		...handshakeBase,
		ephPub: z.string(),
		initEphPub: z.string(),
		initNonce: z.string(),
	}),
	z.object({
		type: z.literal("cipher"),
		sessionId: z.string(),
		from: z.string(),
		to: z.string(),
		seq: z.number().int(),
		iv: z.string(),
		ct: z.string(),
	}),
	z.object({
		type: z.literal("tunnel_http_req"),
		reqId: z.string().optional(),
		id: z.string().optional(),
		from: z.string().optional(),
		method: z.string(),
		path: z.string(),
		headers: z.record(z.string(), z.string()).default({}),
		bodyBase64: z.string().optional(),
		body: z.string().optional(),
		principal: principalSchema.optional(),
	}),
	z.object({
		type: z.literal("tunnel_http_res"),
		reqId: z.string().optional(),
		id: z.string().optional(),
		to: z.string().optional(),
		status: z.number().int(),
		headers: z.record(z.string(), z.string()),
		bodyBase64: z.string().optional(),
		body: z.string().optional(),
	}),
]);

export type RelayWire = z.infer<typeof relayWireSchema>;
export type RelayPeer = z.infer<typeof peerSchema>;
export type RelayPrincipal = z.infer<typeof principalSchema>;

export interface RpcResponse {
	readonly kind: "rpc_res";
	readonly id: string;
	readonly ok: boolean;
	readonly result?: unknown;
	readonly error?: string;
}

export interface RpcRequest {
	readonly from: string;
	readonly target: string;
	readonly method: string;
	readonly args: unknown;
}

export type RpcRequestHandler = (request: RpcRequest) => Promise<unknown>;

export interface TunnelHttpRequest {
	readonly method: string;
	readonly path: string;
	readonly headers: Readonly<Record<string, string>>;
	readonly body?: string;
	/** Present only when the relay authenticated the caller (an AI app's OAuth grant for this machine). */
	readonly principal?: RelayPrincipal;
}

export interface TunnelHttpResponse {
	readonly status: number;
	readonly headers: Record<string, string>;
	readonly body: string;
}

export type HttpTunnelHandler = (request: TunnelHttpRequest) => Promise<TunnelHttpResponse>;

export interface WebSocketLike {
	onmessage: ((event: { data: unknown }) => void) | null;
	onerror: ((event: unknown) => void) | null;
	onclose: ((event: unknown) => void) | null;
	send(data: string): void;
	close(): void;
}

/** Returns `undefined` for frames that are not valid relay messages; the relay is untrusted input. */
export function parseRelayMessage(data: unknown): RelayWire | undefined {
	if (typeof data !== "string") return undefined;
	try {
		const parsed = relayWireSchema.safeParse(JSON.parse(data));
		return parsed.success ? parsed.data : undefined;
	} catch {
		return undefined;
	}
}
