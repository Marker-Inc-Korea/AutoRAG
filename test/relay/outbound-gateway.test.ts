import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { AutoRAGLite } from "../../src/core.ts";
import { createOutboundGateway, type McpFetchHandler } from "../../src/relay/outbound-gateway.ts";
import type { TunnelHttpRequest } from "../../src/relay/protocol.ts";

const PII = "Reach kim@corp.kr or 010-1234-5678";
const REDACTED = "Reach [EMAIL] or [KR_PHONE]";

let root: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-relay-gw-"));
	mkdirSync(join(root, "docs"));
	writeFileSync(join(root, "docs", "contact.txt"), `${PII}\n`);
	writeFileSync(join(root, "outside.txt"), "secret");
});

afterEach(() => rmSync(root, { recursive: true, force: true }));

function fakeLite(metadata: Record<string, unknown> = {}): AutoRAGLite {
	return {
		config: { searchPaths: [join(root, "docs")], excludePaths: [], workspacePath: root },
		getRefreshStatus: async () => ({
			state: "success",
			inFlight: false,
			stale: false,
			diagnostics: [{ message: PII }],
		}),
		searchSelected: async () => ({
			results: [{ id: "m:1", source: join(root, "docs", "contact.txt"), score: 1, content: PII, metadata }],
			diagnostics: [],
			unsearched: [],
		}),
	} as unknown as AutoRAGLite;
}

const mcpHandler: McpFetchHandler = {
	fetch: async (request) => {
		const wantsSse =
			request.headers.get("accept")?.includes("text/event-stream") === true && request.headers.get("x-sse") === "1";
		const message = { jsonrpc: "2.0", id: 1, result: { content: [{ type: "text", text: PII }] } };
		return wantsSse
			? new Response(`event: message\ndata: ${JSON.stringify(message)}\n\n`, {
					headers: { "content-type": "text/event-stream" },
				})
			: Response.json(message);
	},
};

function gateway(defaultMode?: "pii-redacted" | "full-access", acceptRelayGrants?: boolean) {
	return createOutboundGateway({
		lite: fakeLite(),
		mcpHandler,
		defaultMode,
		...(acceptRelayGrants === undefined ? {} : { acceptRelayGrants }),
		tokens: [
			{ id: "a", label: "redacted agent", token: "token-redacted" },
			{ id: "b", label: "full agent", token: "token-full", mode: "full-access" },
			{ id: "c", label: "ko only", token: "token-ko", languages: ["ko"] },
		],
	});
}

const call = (
	token: string | undefined,
	method: string,
	path: string,
	body?: unknown,
	extra: Record<string, string> = {},
) => {
	const request: TunnelHttpRequest = {
		method,
		path,
		headers: {
			...(token === undefined ? {} : { Authorization: `Bearer ${token}` }),
			"content-type": "application/json",
			...extra,
		},
		...(body === undefined ? {} : { body: JSON.stringify(body) }),
	};
	return request;
};

describe("outbound gateway", () => {
	it("rejects missing, malformed and wrong tokens with 401", async () => {
		const handle = gateway();
		for (const token of [undefined, "wrong", "token-redacted "]) {
			const response = await handle(call(token, "GET", "/api/status"));
			expect(response.status).toBe(401);
			expect(JSON.parse(response.body)).toEqual({ ok: false, error: "unauthorized" });
			expect(response.headers["x-dazzi-access-mode"]).toBeUndefined();
		}
	});

	it("redacts /mcp JSON-RPC responses in pii-redacted mode and sets headers", async () => {
		const response = await gateway()(
			call("token-redacted", "POST", "/mcp", { jsonrpc: "2.0", id: 1, method: "tools/call" }),
		);
		expect(response.status).toBe(200);
		expect(JSON.parse(response.body).result.content[0].text).toBe(REDACTED);
		expect(response.headers["x-dazzi-access-mode"]).toBe("pii-redacted");
		expect(response.headers["x-dazzi-pii-redacted-count"]).toBe("2");
	});

	it("redacts SSE data frames from /mcp", async () => {
		const response = await gateway()(
			call(
				"token-redacted",
				"POST",
				"/mcp",
				{ jsonrpc: "2.0", id: 1 },
				{ accept: "application/json, text/event-stream", "x-sse": "1" },
			),
		);
		expect(response.headers["content-type"]).toContain("text/event-stream");
		expect(response.body).toContain(`"text":"${REDACTED}"`);
		expect(response.body).not.toContain("kim@corp.kr");
		expect(response.headers["x-dazzi-pii-redacted-count"]).toBe("2");
	});

	it("passes /mcp through untouched in full-access mode", async () => {
		const response = await gateway()(call("token-full", "POST", "/mcp", { jsonrpc: "2.0", id: 1 }));
		expect(JSON.parse(response.body).result.content[0].text).toBe(PII);
		expect(response.headers["x-dazzi-access-mode"]).toBe("full-access");
		expect(response.headers["x-dazzi-pii-redacted-count"]).toBe("0");
	});

	it("serves /api/status, /api/search, /api/files and /api/read with redaction by mode", async () => {
		const handle = gateway();
		const status = await handle(call("token-redacted", "GET", "/api/status"));
		expect(JSON.parse(status.body).diagnostics[0].message).toBe(REDACTED);

		const search = await handle(call("token-redacted", "POST", "/api/search", { query: "contact", topK: 3 }));
		expect(JSON.parse(search.body).results[0].content).toBe(REDACTED);
		const fullSearch = await handle(call("token-full", "POST", "/api/search", { query: "contact" }));
		expect(JSON.parse(fullSearch.body).results[0].content).toBe(PII);

		const files = await handle(call("token-redacted", "POST", "/api/files", { query: "contact" }));
		const found = JSON.parse(files.body);
		expect(found.results.map((hit: { path: string }) => hit.path.endsWith("contact.txt"))).toContain(true);
		expect(found.results.some((hit: { path: string }) => hit.path.endsWith("outside.txt"))).toBe(false);

		const read = await handle(call("token-redacted", "POST", "/api/read", { path: "contact.txt" }));
		expect(JSON.parse(read.body).text).toBe(`${REDACTED}\n`);
		expect(read.headers["x-dazzi-pii-redacted-count"]).toBe("2");
		const fullRead = await handle(
			call("token-full", "POST", "/api/read", { path: join(root, "docs", "contact.txt"), maxChars: 5 }),
		);
		expect(JSON.parse(fullRead.body)).toMatchObject({ text: "Reach", truncated: true });
	});

	it.each(["full-access", "pii-redacted"] as const)(
		"never returns slipbox lines from /api/search or /mcp in %s mode",
		async (mode) => {
			mkdirSync(join(root, ".autorag"));
			writeFileSync(
				join(root, ".autorag", "refresh-complete.json"),
				JSON.stringify({ version: 1, completed: true, parsed: true }),
			);
			const lite = {
				...fakeLite({ section: "Contact", slipbox: ["candidate #1: /b"] }),
				listDatasources: () => [],
				getRetrievalEngine: () => ({ getMethodRegistry: () => ({ list: () => [] }) }),
			} as unknown as AutoRAGLite;
			const handle = createOutboundGateway({ lite, tokens: [{ id: "t", label: "t", token: "token", mode }] });

			const rest = await handle(call("token", "POST", "/api/search", { query: "contact" }));
			expect(JSON.parse(rest.body).results[0].metadata).toEqual({ section: "Contact" });

			const mcp = await handle(
				call(
					"token",
					"POST",
					"/mcp",
					{
						jsonrpc: "2.0",
						id: 1,
						method: "tools/call",
						params: { name: "autorag.search", arguments: { query: "contact" } },
					},
					{ accept: "application/json, text/event-stream" },
				),
			);
			const payload = mcp.body.startsWith("{") ? mcp.body : (/^data: (.+)$/mu.exec(mcp.body)?.[1] ?? "");
			expect(JSON.parse(payload).result.structuredContent.results[0].metadata).toEqual({ section: "Contact" });
		},
	);

	it("refuses reads outside the configured roots and invalid requests", async () => {
		const handle = gateway();
		const outside = await handle(call("token-full", "POST", "/api/read", { path: join(root, "outside.txt") }));
		expect(outside.status).toBe(403);
		const traversal = await handle(call("token-full", "POST", "/api/read", { path: "../outside.txt" }));
		expect(traversal.status).toBe(403);
		expect((await handle(call("token-full", "POST", "/api/search", { topK: 2 }))).status).toBe(400);
		expect((await handle({ ...call("token-full", "POST", "/api/search"), body: "{" })).status).toBe(400);
		expect((await handle(call("token-full", "GET", "/nope"))).status).toBe(404);
	});

	it("honours per-token languages and the gateway default mode", async () => {
		const ko = await gateway()(call("token-ko", "POST", "/api/search", { query: "x" }));
		expect(JSON.parse(ko.body).results[0].content).toBe("Reach [EMAIL] or [KR_PHONE]");
		const open = await gateway("full-access")(call("token-redacted", "GET", "/api/status"));
		expect(open.headers["x-dazzi-access-mode"]).toBe("full-access");
		expect(JSON.parse(open.body).diagnostics[0].message).toBe(PII);
	});

	describe("calls the relay vouches for with an OAuth grant", () => {
		const principal = { kind: "oauth-grant" as const, grantId: "g_1", clientId: "dzc_1", clientName: "Claude" };
		const mcpCall = (extra: Partial<TunnelHttpRequest> = {}) => ({
			...call(undefined, "POST", "/mcp", { jsonrpc: "2.0", id: 1, method: "tools/call" }),
			...extra,
		});

		it("are served without a bearer, in the gateway's default mode", async () => {
			const redacted = await gateway()(mcpCall({ principal }));
			expect(redacted.status).toBe(200);
			expect(JSON.parse(redacted.body).result.content[0].text).toBe(REDACTED);
			expect(redacted.headers["x-dazzi-access-mode"]).toBe("pii-redacted");
			const full = await gateway("full-access")(mcpCall({ principal }));
			expect(JSON.parse(full.body).result.content[0].text).toBe(PII);
		});

		it("only reach /mcp, not the REST routes", async () => {
			const response = await gateway()({ ...call(undefined, "GET", "/api/status"), principal });
			expect(response.status).toBe(401);
		});

		it("cannot be forged with a header", async () => {
			const forged = await gateway()(
				mcpCall({
					headers: { "x-dazzi-relay-principal": JSON.stringify(principal), "content-type": "application/json" },
				}),
			);
			expect(forged.status).toBe(401);
		});

		it("are refused when the gateway turned relay grants off", async () => {
			expect((await gateway(undefined, false)(mcpCall({ principal }))).status).toBe(401);
		});
	});
});
