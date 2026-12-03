import { describe, expect, it } from "vitest";
import { RelayClient, type RelayClientOptions } from "../../src/relay/client.ts";
import { generateIdentityKeyPair } from "../../src/relay/crypto.ts";
import type { WebSocketLike } from "../../src/relay/protocol.ts";

type Peer = { deviceId: string; idPub: string };

class FakeRelay {
	private readonly sockets = new Map<string, WebSocketLike>();
	private readonly peers: Peer[] = [];
	readonly frames: string[] = [];

	socketFor(peer: Peer): (url: string, headers: Record<string, string>) => WebSocketLike {
		return (url, headers) => {
			expect(headers.Authorization).toBe("Bearer account-token");
			expect(new URL(url).searchParams.get("idPub")).toBe(peer.idPub);
			const socket: WebSocketLike = {
				onmessage: null,
				onerror: null,
				onclose: null,
				send: (data) => {
					this.frames.push(data);
					const message = JSON.parse(data) as { to?: string };
					const target = message.to === undefined ? undefined : this.sockets.get(message.to);
					queueMicrotask(() => target?.onmessage?.({ data }));
				},
				close: () => {},
			};
			this.sockets.set(peer.deviceId, socket);
			queueMicrotask(() => {
				const others = this.peers.filter((other) => other.deviceId !== peer.deviceId);
				socket.onmessage?.({ data: JSON.stringify({ type: "welcome", peers: others }) });
				for (const other of others) {
					this.sockets.get(other.deviceId)?.onmessage?.({ data: JSON.stringify({ type: "peer_joined", peer }) });
				}
			});
			return socket;
		};
	}

	register(peer: Peer): void {
		this.peers.push(peer);
	}
}

function makeClient(relay: FakeRelay, deviceId: string, extra: Partial<RelayClientOptions> = {}) {
	const identity = generateIdentityKeyPair();
	relay.register({ deviceId, idPub: identity.publicKey });
	const errors: Error[] = [];
	const client = new RelayClient({
		relayUrl: "http://relay.test",
		accountToken: "account-token",
		deviceId,
		deviceName: deviceId,
		platform: "test",
		identity,
		requestTimeoutMs: 2000,
		onError: (error) => errors.push(error),
		createSocket: relay.socketFor({ deviceId, idPub: identity.publicKey }),
		...extra,
	});
	return { client, errors };
}

describe("relay client", () => {
	it("handshakes on demand, and tunnels encrypted RPC", async () => {
		const relay = new FakeRelay();
		const gateway = makeClient(relay, "gateway");
		const agent = makeClient(relay, "agent");
		gateway.client.onRpcRequest(async ({ from, target, method, args }) => ({ from, target, method, echo: args }));
		gateway.client.onHttpTunnel(async (request) => ({
			status: 200,
			headers: { "content-type": "text/plain" },
			body: `${request.method} ${request.path}`,
		}));
		await gateway.client.connect();
		await agent.client.connect();
		expect(agent.client.peers.map((peer) => peer.deviceId)).toEqual(["gateway"]);
		await new Promise<void>((resolve) => queueMicrotask(resolve));
		expect(gateway.client.peers.map((peer) => peer.deviceId)).toEqual(["agent"]);

		const first = await agent.client.callPeer("gateway", "search", "run", { q: "비밀 secret" });
		const second = await agent.client.callPeer("gateway", "search", "run", { q: "again" });
		expect(first).toEqual({ from: "agent", target: "search", method: "run", echo: { q: "비밀 secret" } });
		expect(second).toMatchObject({ echo: { q: "again" } });
		expect(relay.frames.filter((frame) => frame.includes('"handshake_init"'))).toHaveLength(1);
		expect(relay.frames.filter((frame) => frame.includes("secret"))).toHaveLength(0);
		expect(relay.frames.filter((frame) => frame.includes('"type":"cipher"'))).toHaveLength(4);
		expect(gateway.errors).toEqual([]);
		expect(agent.errors).toEqual([]);
	});

	it("rejects an RPC to a peer that is not online and surfaces handler errors", async () => {
		const relay = new FakeRelay();
		const gateway = makeClient(relay, "gateway");
		const agent = makeClient(relay, "agent");
		gateway.client.onRpcRequest(async () => {
			throw new Error("boom");
		});
		await gateway.client.connect();
		await agent.client.connect();
		await expect(agent.client.callPeer("ghost", "t", "m", {})).rejects.toThrow(/not online/);
		await expect(agent.client.callPeer("gateway", "t", "m", {})).rejects.toThrow("boom");
	});

	it("hands the relay's principal on a tunnelled request to the HTTP handler", async () => {
		const relay = new FakeRelay();
		const { client } = makeClient(relay, "gw");
		const seen: unknown[] = [];
		client.onHttpTunnel(async (request) => {
			seen.push(request.principal);
			return { status: 200, headers: {}, body: "ok" };
		});
		await client.connect();
		const principal = { kind: "oauth-grant", grantId: "g_1", clientId: "c", clientName: "Claude" };
		const socket = (client as unknown as { socket: WebSocketLike }).socket;
		socket.onmessage?.({
			data: JSON.stringify({
				type: "tunnel_http_req",
				reqId: "r1",
				method: "POST",
				path: "/mcp",
				headers: {},
				bodyBase64: "",
				principal,
			}),
		});
		socket.onmessage?.({
			data: JSON.stringify({
				type: "tunnel_http_req",
				reqId: "r2",
				method: "POST",
				path: "/mcp",
				headers: {},
				bodyBase64: "",
			}),
		});
		await new Promise((resolve) => setTimeout(resolve, 20));
		expect(seen).toEqual([principal, undefined]);
		client.close();
	});
});
