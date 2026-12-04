import { randomUUID } from "node:crypto";
import { chmodSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { hostname } from "node:os";
import { join } from "node:path";
import { z } from "zod";
import { resolveAutoRAGHome } from "../config/home.ts";
import type { AutoRAGLite } from "../core.ts";
import { RelayClient } from "./client.ts";
import { generateIdentityKeyPair } from "./crypto.ts";
import { createOutboundGateway, type GatewayAccessMode } from "./outbound-gateway.ts";
import type { TunnelHttpRequest } from "./protocol.ts";

const IDENTITY_FILE = "relay-identity.json";

export interface RelayConfig {
	readonly url: string;
	readonly accountToken: string;
	readonly gatewayId: string;
	/** Optional bearer for the per-gateway `/agent/<id>/` path; AI apps paired by link code need none. */
	readonly agentToken?: string;
	readonly accessMode: GatewayAccessMode;
}

export interface RelayFlagValues {
	readonly relay?: string;
	readonly "relay-account-token"?: string;
	readonly "relay-gateway-id"?: string;
	readonly "relay-agent-token"?: string;
	readonly "relay-access-mode"?: string;
}

const identitySchema = z.object({
	deviceId: z.string(),
	publicKey: z.string(),
	privateKey: z.string(),
});

const nonEmpty = (value: string | undefined): string | undefined =>
	value === undefined || value.trim() === "" ? undefined : value.trim();

/** Flags win over the environment. Returns `undefined` when relay mode is not requested at all. */
export function resolveRelayConfig(values: RelayFlagValues, env: NodeJS.ProcessEnv): RelayConfig | undefined {
	const url = nonEmpty(values.relay) ?? nonEmpty(env.AUTORAG_RELAY_URL);
	const accountToken = nonEmpty(values["relay-account-token"]) ?? nonEmpty(env.AUTORAG_RELAY_ACCOUNT_TOKEN);
	const gatewayId = nonEmpty(values["relay-gateway-id"]) ?? nonEmpty(env.AUTORAG_RELAY_GATEWAY_ID);
	const agentToken = nonEmpty(values["relay-agent-token"]) ?? nonEmpty(env.AUTORAG_RELAY_AGENT_TOKEN);
	const accessMode =
		nonEmpty(values["relay-access-mode"]) ?? nonEmpty(env.AUTORAG_RELAY_ACCESS_MODE) ?? "pii-redacted";
	if (url === undefined) {
		if ([accountToken, gatewayId, agentToken, values["relay-access-mode"]].some((value) => value !== undefined)) {
			throw new Error("--relay-* options need --relay <url> (or AUTORAG_RELAY_URL).");
		}
		return undefined;
	}
	if (accountToken === undefined)
		throw new Error("--relay needs --relay-account-token (or AUTORAG_RELAY_ACCOUNT_TOKEN).");
	if (accessMode !== "pii-redacted" && accessMode !== "full-access") {
		throw new Error(`Invalid --relay-access-mode: ${accessMode} (use pii-redacted or full-access).`);
	}
	return {
		url,
		accountToken,
		gatewayId: gatewayId ?? `autorag-${hostname()}`,
		...(agentToken === undefined ? {} : { agentToken }),
		accessMode,
	};
}

export interface LinkCode {
	readonly code: string;
	/** The one URL every AI app adds: `<relay>/mcp`. */
	readonly mcpUrl: string;
	readonly expiresAt: string;
}

/**
 * Asks the relay for a short-lived code that pairs an AI app with this gateway. The person types it on the relay's
 * consent page after adding `<relay>/mcp` to Claude, ChatGPT or Grok. The gateway must be connected already.
 */
export async function requestLinkCode(config: RelayConfig, fetchImpl: typeof fetch = fetch): Promise<LinkCode> {
	const response = await fetchImpl(`${config.url.replace(/\/+$/, "")}/oauth/link-code`, {
		method: "POST",
		headers: { authorization: `Bearer ${config.accountToken}`, "content-type": "application/json" },
		body: JSON.stringify({ gatewayId: config.gatewayId }),
	});
	const body = (await response.json().catch(() => ({}))) as Partial<LinkCode> & { error?: string };
	if (response.status === 403) {
		throw new Error(
			`Gateway ${config.gatewayId} is not connected to the relay; start autorag-mcp with --relay first.`,
		);
	}
	if (!response.ok || typeof body.code !== "string" || typeof body.mcpUrl !== "string") {
		throw new Error(`The relay refused a link code (${response.status} ${body.error ?? ""}).`.trim());
	}
	return { code: body.code, mcpUrl: body.mcpUrl, expiresAt: String(body.expiresAt ?? "") };
}

function loadIdentity(env: NodeJS.ProcessEnv): z.infer<typeof identitySchema> {
	const home = resolveAutoRAGHome(env);
	const file = join(home, IDENTITY_FILE);
	try {
		return identitySchema.parse(JSON.parse(readFileSync(file, "utf8")));
	} catch {
		const created = { deviceId: randomUUID(), ...generateIdentityKeyPair() };
		mkdirSync(home, { recursive: true });
		writeFileSync(file, `${JSON.stringify(created)}\n`, { mode: 0o600 });
		chmodSync(file, 0o600);
		return created;
	}
}

/** Connects this AutoRAG to the relay and serves tunneled HTTP and E2EE RPC calls through the outbound gateway. */
export async function startRelay(
	config: RelayConfig,
	lite: AutoRAGLite,
	env: NodeJS.ProcessEnv,
	onError: (error: Error) => void,
): Promise<RelayClient> {
	const identity = loadIdentity(env);
	const gateway = createOutboundGateway({
		lite,
		tokens:
			config.agentToken === undefined
				? []
				: [{ id: config.gatewayId, label: "relay agent", token: config.agentToken, mode: config.accessMode }],
		defaultMode: config.accessMode,
	});
	const client = new RelayClient({
		relayUrl: config.url,
		accountToken: config.accountToken,
		deviceId: identity.deviceId,
		deviceName: hostname(),
		platform: process.platform,
		gatewayId: config.gatewayId,
		identity: { publicKey: identity.publicKey, privateKey: identity.privateKey },
		onError,
	});
	client.onHttpTunnel(gateway);
	client.onRpcRequest(async ({ target, method, args }) => {
		if (target !== "gateway" || method !== "http") throw new Error(`Unsupported RPC ${target}.${method}`);
		return gateway(args as TunnelHttpRequest);
	});
	await client.connect();
	return client;
}
