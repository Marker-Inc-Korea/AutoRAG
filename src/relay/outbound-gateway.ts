import { createHash, timingSafeEqual } from "node:crypto";
import { createMcpHandler } from "@modelcontextprotocol/server";
import type { AutoRAGLite } from "../core.ts";
import { createAutoRAGMcpServer } from "../mcp/server.ts";
import { handleApi } from "./gateway-api.ts";
import { type AsyncRedactOptions, type PiiLanguage, redactJsonAsync, redactTextAsync } from "./pii-redactor.ts";
import type { HttpTunnelHandler, TunnelHttpRequest, TunnelHttpResponse } from "./protocol.ts";

export type GatewayAccessMode = "pii-redacted" | "full-access";

export interface GatewayToken {
	readonly id: string;
	readonly label: string;
	readonly token: string;
	/** Falls back to the gateway's `defaultMode`. */
	readonly mode?: GatewayAccessMode;
	readonly languages?: readonly PiiLanguage[];
}

export interface McpFetchHandler {
	fetch(request: Request): Promise<Response>;
}

export interface OutboundGatewayOptions {
	readonly lite: AutoRAGLite;
	/** Local Streamable HTTP MCP handler; defaults to a read-only AutoRAG MCP server over `lite`. */
	readonly mcpHandler?: McpFetchHandler;
	readonly tokens: readonly GatewayToken[];
	readonly defaultMode?: GatewayAccessMode;
	readonly customRedactor?: (text: string) => Promise<string>;
	/**
	 * Serve `/mcp` calls the relay authenticated with an OAuth grant (an AI app paired with this machine through a
	 * link code), in `defaultMode`. Default true. The grant arrives in the tunnel frame, which only the relay writes.
	 */
	readonly acceptRelayGrants?: boolean;
}

interface Principal {
	readonly mode: GatewayAccessMode;
	readonly options: AsyncRedactOptions;
}

const digest = (value: string): Buffer => createHash("sha256").update(value).digest();

function json(status: number, body: unknown, extra: Record<string, string> = {}): TunnelHttpResponse {
	return {
		status,
		headers: { "content-type": "application/json", "cache-control": "no-store", ...extra },
		body: JSON.stringify(body),
	};
}

function headerOf(headers: Readonly<Record<string, string>>, name: string): string | undefined {
	const key = Object.keys(headers).find((candidate) => candidate.toLowerCase() === name);
	return key === undefined ? undefined : headers[key];
}

function authenticate(
	options: OutboundGatewayOptions,
	headers: Readonly<Record<string, string>>,
): GatewayToken | undefined {
	const match = /^Bearer (\S+)$/.exec(headerOf(headers, "authorization") ?? "");
	if (match?.[1] === undefined) return undefined;
	const presented = digest(match[1]);
	let found: GatewayToken | undefined;
	for (const entry of options.tokens) {
		if (timingSafeEqual(presented, digest(entry.token)) && found === undefined) found = entry;
	}
	return found;
}

async function redactSse(body: string, principal: Principal): Promise<{ body: string; count: number }> {
	let count = 0;
	const lines = await Promise.all(
		body.split("\n").map(async (line) => {
			if (!line.startsWith("data:")) return line;
			const payload = line.slice(5).trimStart();
			try {
				const redacted = await redactJsonAsync(JSON.parse(payload) as unknown, principal.options);
				count += redacted.totalRedacted;
				return `data: ${JSON.stringify(redacted.value)}`;
			} catch {
				const redacted = await redactTextAsync(payload, principal.options);
				count += redacted.totalRedacted;
				return `data: ${redacted.text}`;
			}
		}),
	);
	return { body: lines.join("\n"), count };
}

async function redactBody(
	body: string,
	contentType: string,
	principal: Principal,
): Promise<{ body: string; count: number }> {
	if (contentType.includes("text/event-stream")) return redactSse(body, principal);
	if (contentType.includes("json")) {
		try {
			const redacted = await redactJsonAsync(JSON.parse(body) as unknown, principal.options);
			return { body: JSON.stringify(redacted.value), count: redacted.totalRedacted };
		} catch {
			// Mislabelled JSON falls through to plain-text redaction.
		}
	}
	const redacted = await redactTextAsync(body, principal.options);
	return { body: redacted.text, count: redacted.totalRedacted };
}

function finish(response: TunnelHttpResponse, principal: Principal, count: number): TunnelHttpResponse {
	return {
		...response,
		headers: {
			...response.headers,
			"x-dazzi-access-mode": principal.mode,
			"x-dazzi-pii-redacted-count": String(count),
		},
	};
}

export function createOutboundGateway(options: OutboundGatewayOptions): HttpTunnelHandler {
	const defaultMode = options.defaultMode ?? "pii-redacted";
	const mcp: McpFetchHandler =
		options.mcpHandler ??
		createMcpHandler(() => createAutoRAGMcpServer(options.lite, { readOnly: true }), { legacy: "stateless" });

	const forwardMcp = async (request: TunnelHttpRequest): Promise<TunnelHttpResponse> => {
		const headers = new Headers();
		for (const [name, value] of Object.entries(request.headers)) {
			if (!["authorization", "host", "content-length"].includes(name.toLowerCase())) headers.set(name, value);
		}
		const response = await mcp.fetch(
			new Request("http://localhost/mcp", { method: "POST", headers, body: request.body ?? "" }),
		);
		const responseHeaders = Object.fromEntries(response.headers);
		delete responseHeaders["content-length"];
		delete responseHeaders["content-encoding"];
		return { status: response.status, headers: responseHeaders, body: await response.text() };
	};

	const route = async (request: TunnelHttpRequest): Promise<TunnelHttpResponse> => {
		const path = request.path.split("?")[0] ?? request.path;
		if (path === "/mcp" && request.method === "POST") return forwardMcp(request);
		const isStatus = path === "/api/status" && request.method === "GET";
		const isPost = ["/api/search", "/api/files", "/api/read"].includes(path) && request.method === "POST";
		if (!isStatus && !isPost) return json(404, { ok: false, error: "not_found" });
		let input: unknown;
		if (isPost) {
			try {
				input = JSON.parse(request.body ?? "");
			} catch {
				return json(400, { ok: false, error: "invalid_json" });
			}
		}
		const result = await handleApi(options.lite, path, input);
		return json(result.status, result.body);
	};

	const isMcp = (request: TunnelHttpRequest): boolean => (request.path.split("?")[0] ?? request.path) === "/mcp";

	return async (request) => {
		const grant: GatewayToken | undefined =
			options.acceptRelayGrants !== false && request.principal?.kind === "oauth-grant" && isMcp(request)
				? { id: request.principal.grantId, label: request.principal.clientName, token: "" }
				: undefined;
		const entry = grant ?? authenticate(options, request.headers);
		if (entry === undefined) {
			return json(401, { ok: false, error: "unauthorized" }, { "www-authenticate": 'Bearer realm="autorag"' });
		}
		const mode = entry.mode ?? defaultMode;
		const principal: Principal = {
			mode,
			options: {
				...(entry.languages === undefined ? {} : { languages: entry.languages }),
				...(options.customRedactor === undefined ? {} : { customRedactor: options.customRedactor }),
			},
		};
		let response: TunnelHttpResponse;
		try {
			response = await route(request);
		} catch (error) {
			response = json(500, {
				ok: false,
				error: "internal_error",
				message: error instanceof Error ? error.message : String(error),
			});
		}
		if (mode === "full-access") return finish(response, principal, 0);
		const redacted = await redactBody(response.body, headerOf(response.headers, "content-type") ?? "", principal);
		return finish({ ...response, body: redacted.body }, principal, redacted.count);
	};
}
