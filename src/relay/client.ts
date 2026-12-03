import { randomUUID } from "node:crypto";
import type { CipherFrame, E2eeSession, KeyPair } from "./crypto.ts";
import {
	type AckMessage,
	acceptHandshake,
	beginHandshake,
	finishHandshake,
	type InitiatorState,
	type InitMessage,
} from "./handshake.ts";
import {
	type HttpTunnelHandler,
	parseRelayMessage,
	type RelayPeer,
	type RelayWire,
	type RpcRequestHandler,
	type RpcResponse,
	type WebSocketLike,
} from "./protocol.ts";
import { buildRelayUrl, clearing, defaultSocket, type RelayUrlOptions } from "./socket.ts";

export interface RelayClientOptions extends RelayUrlOptions {
	readonly requestTimeoutMs?: number;
	readonly createSocket?: (url: string, headers: Record<string, string>) => WebSocketLike;
	readonly onError?: (error: Error) => void;
}

interface PendingHandshake {
	readonly state: InitiatorState;
	readonly resolve: (session: E2eeSession) => void;
	readonly reject: (error: Error) => void;
}

interface PendingCall {
	readonly resolve: (value: unknown) => void;
	readonly reject: (error: Error) => void;
}

const DEFAULT_TIMEOUT_MS = 30_000;

export class RelayClient {
	private readonly options: RelayClientOptions;
	private readonly peerMap = new Map<string, RelayPeer>();
	private readonly sessions = new Map<string, E2eeSession>();
	private readonly handshakes = new Map<string, PendingHandshake>();
	private readonly calls = new Map<string, PendingCall>();
	private rpcHandler: RpcRequestHandler | undefined;
	private httpHandler: HttpTunnelHandler | undefined;
	private socket: WebSocketLike | undefined;

	constructor(options: RelayClientOptions) {
		this.options = options;
	}

	get peers(): readonly RelayPeer[] {
		return [...this.peerMap.values()];
	}

	onRpcRequest(handler: RpcRequestHandler): void {
		this.rpcHandler = handler;
	}

	onHttpTunnel(handler: HttpTunnelHandler): void {
		this.httpHandler = handler;
	}

	connect(): Promise<void> {
		const headers = { Authorization: `Bearer ${this.options.accountToken}` };
		const socket = (this.options.createSocket ?? defaultSocket)(buildRelayUrl(this.options), headers);
		this.socket = socket;
		return new Promise<void>((resolve, reject) => {
			const timer = setTimeout(() => reject(new Error("Relay connection timed out.")), this.timeout());
			socket.onerror = () => {
				clearTimeout(timer);
				reject(new Error("Relay connection failed."));
			};
			socket.onclose = () => {
				clearTimeout(timer);
				this.failAll(new Error("Relay connection closed."));
				reject(new Error("Relay connection closed before welcome."));
			};
			socket.onmessage = (event) => {
				const message = parseRelayMessage(event.data);
				if (message === undefined) return;
				if (message.type === "welcome") {
					clearTimeout(timer);
					resolve();
				}
				void this.dispatch(message).catch((error: unknown) => this.report(error));
			};
		});
	}

	close(): void {
		this.socket?.close();
		this.failAll(new Error("Relay client closed."));
	}

	async callPeer(peerDeviceId: string, target: string, method: string, args: unknown): Promise<unknown> {
		const session = await this.ensureSession(peerDeviceId);
		const id = randomUUID();
		const response = new Promise<unknown>((resolve, reject) => {
			const timer = setTimeout(() => {
				this.calls.delete(id);
				reject(new Error(`RPC ${target}.${method} timed out.`));
			}, this.timeout());
			this.calls.set(id, {
				resolve: clearing(timer, resolve),
				reject: clearing(timer, reject),
			});
		});
		this.sendCipher(peerDeviceId, session, { kind: "rpc_req", reqId: id, id, target, method, args });
		return response;
	}

	private timeout(): number {
		return this.options.requestTimeoutMs ?? DEFAULT_TIMEOUT_MS;
	}

	private report(error: unknown): void {
		this.options.onError?.(error instanceof Error ? error : new Error(String(error)));
	}

	private failAll(error: Error): void {
		for (const pending of this.handshakes.values()) pending.reject(error);
		for (const call of this.calls.values()) call.reject(error);
		this.handshakes.clear();
		this.calls.clear();
	}

	private send(message: RelayWire): void {
		if (this.socket === undefined) throw new Error("Relay client is not connected.");
		this.socket.send(JSON.stringify(message));
	}

	private sendCipher(to: string, session: E2eeSession, payload: object): void {
		const frame = session.encrypt(JSON.stringify(payload));
		this.send({ type: "cipher", sessionId: session.sessionId, from: this.options.deviceId, to, ...frame });
	}

	private ensureSession(peerId: string): Promise<E2eeSession> {
		const cached = this.sessions.get(peerId);
		if (cached !== undefined) return Promise.resolve(cached);
		const peer = this.peerMap.get(peerId);
		if (peer === undefined) return Promise.reject(new Error(`Peer ${peerId} is not online.`));
		const { state, message } = beginHandshake(this.self(), peerId);
		return new Promise<E2eeSession>((resolve, reject) => {
			const timer = setTimeout(() => {
				this.handshakes.delete(peerId);
				reject(new Error(`Handshake with ${peerId} timed out.`));
			}, this.timeout());
			this.handshakes.set(peerId, { state, resolve: clearing(timer, resolve), reject: clearing(timer, reject) });
			this.send(message);
		});
	}

	private self(): { deviceId: string; identity: KeyPair } {
		return { deviceId: this.options.deviceId, identity: this.options.identity };
	}

	private async dispatch(message: RelayWire): Promise<void> {
		switch (message.type) {
			case "welcome":
				this.peerMap.clear();
				for (const peer of message.peers) this.peerMap.set(peer.deviceId, peer);
				return;
			case "peer_joined":
				this.peerMap.set(message.peer.deviceId, message.peer);
				return;
			case "peer_left":
				this.peerMap.delete(message.deviceId);
				this.sessions.delete(message.deviceId);
				return;
			case "handshake_init":
				return this.onHandshakeInit(message);
			case "handshake_ack":
				return this.onHandshakeAck(message);
			case "cipher":
				return this.onCipher(message);
			case "tunnel_http_req":
				return this.onTunnel(message);
		}
	}

	private onHandshakeInit(message: InitMessage): void {
		const peer = this.peerMap.get(message.from);
		if (peer === undefined) throw new Error("Handshake from unknown peer.");
		const { session, ack } = acceptHandshake(this.self(), peer, message);
		this.sessions.set(message.from, session);
		this.send(ack);
	}

	private onHandshakeAck(message: AckMessage): void {
		const pending = this.handshakes.get(message.from);
		const peer = this.peerMap.get(message.from);
		if (pending === undefined || peer === undefined || pending.state.sessionId !== message.sessionId) return;
		this.handshakes.delete(message.from);
		try {
			const session = finishHandshake(this.self(), peer, pending.state, message);
			this.sessions.set(message.from, session);
			pending.resolve(session);
		} catch (error) {
			pending.reject(error instanceof Error ? error : new Error(String(error)));
		}
	}

	private async onCipher(message: Extract<RelayWire, { type: "cipher" }>): Promise<void> {
		const session = this.sessions.get(message.from);
		if (session === undefined || session.sessionId !== message.sessionId)
			throw new Error("Cipher frame without session.");
		const frame: CipherFrame = { seq: message.seq, iv: message.iv, ct: message.ct };
		const payload: unknown = JSON.parse(session.decryptText(frame));
		if (typeof payload !== "object" || payload === null) throw new Error("Malformed cipher payload.");
		const kind = Reflect.get(payload, "kind");
		if (kind === "rpc_res") {
			const resObj = payload as {
				reqId?: string;
				id?: string;
				ok: boolean;
				result?: unknown;
				error?: string | { message?: string };
			};
			const resolvedId = resObj.reqId ?? resObj.id ?? "";
			const errMsg = typeof resObj.error === "string" ? resObj.error : resObj.error?.message;
			return this.settle({ kind: "rpc_res", id: resolvedId, ok: resObj.ok, result: resObj.result, error: errMsg });
		}
		if (kind !== "rpc_req") return;
		const reqObj = payload as { reqId?: string; id?: string; target: string; method: string; args: unknown };
		const reqId = reqObj.reqId ?? reqObj.id ?? "";
		let reply: object;
		try {
			if (this.rpcHandler === undefined) throw new Error("No RPC handler registered.");
			reply = {
				kind: "rpc_res",
				reqId,
				id: reqId,
				ok: true,
				result: await this.rpcHandler({
					from: message.from,
					target: reqObj.target,
					method: reqObj.method,
					args: reqObj.args,
				}),
			};
		} catch (error) {
			const msg = error instanceof Error ? error.message : String(error);
			reply = { kind: "rpc_res", reqId, id: reqId, ok: false, error: { code: "rpc_error", message: msg } };
		}
		this.sendCipher(message.from, session, reply);
	}

	private settle(response: RpcResponse): void {
		const call = this.calls.get(response.id);
		if (call === undefined) return;
		this.calls.delete(response.id);
		if (response.ok) call.resolve(response.result);
		else call.reject(new Error(response.error ?? "Remote call failed."));
	}

	private async onTunnel(message: Extract<RelayWire, { type: "tunnel_http_req" }>): Promise<void> {
		let status = 501;
		let headers: Record<string, string> = {};
		let body = JSON.stringify({ error: "no_http_handler" });
		const decodedBody =
			message.bodyBase64 !== undefined ? Buffer.from(message.bodyBase64, "base64").toString("utf8") : message.body;
		if (this.httpHandler !== undefined) {
			try {
				({ status, headers, body } = await this.httpHandler({
					method: message.method,
					path: message.path,
					headers: message.headers,
					body: decodedBody,
					...(message.principal === undefined ? {} : { principal: message.principal }),
				}));
			} catch (error) {
				status = 500;
				headers = {};
				body = JSON.stringify({ error: error instanceof Error ? error.message : String(error) });
			}
		}
		const reqId = message.reqId ?? message.id ?? "";
		this.send({
			type: "tunnel_http_res",
			reqId,
			id: reqId,
			to: message.from,
			status,
			headers,
			bodyBase64: Buffer.from(body, "utf8").toString("base64"),
		});
	}
}
