import { describe, expect, it } from "vitest";
import { requestLinkCode, resolveRelayConfig } from "../../src/relay/runtime.ts";

describe("relay runtime config", () => {
	it("needs no agent token: AI apps can pair through the universal /mcp endpoint instead", () => {
		const config = resolveRelayConfig(
			{ relay: "https://relay.test", "relay-account-token": "dz_acct", "relay-gateway-id": "gw-1" },
			{},
		);
		expect(config).toMatchObject({ url: "https://relay.test", gatewayId: "gw-1", accessMode: "pii-redacted" });
		expect(config?.agentToken).toBeUndefined();
	});

	it("still requires the account token", () => {
		expect(() => resolveRelayConfig({ relay: "https://relay.test" }, {})).toThrow(/relay-account-token/);
	});
});

describe("link codes", () => {
	it("asks the relay for a code bound to this gateway with the account token", async () => {
		const calls: Array<{ url: string; init: RequestInit }> = [];
		const fetchImpl = (async (url: string, init: RequestInit) => {
			calls.push({ url, init });
			return Response.json({
				code: "ABCD-EFGH",
				mcpUrl: "https://relay.test/mcp",
				expiresAt: "2026-12-03T00:10:00.000Z",
			});
		}) as unknown as typeof fetch;
		const link = await requestLinkCode(
			{ url: "https://relay.test/", accountToken: "dz_acct", gatewayId: "gw-1", accessMode: "pii-redacted" },
			fetchImpl,
		);
		expect(link).toEqual({
			code: "ABCD-EFGH",
			mcpUrl: "https://relay.test/mcp",
			expiresAt: "2026-12-03T00:10:00.000Z",
		});
		expect(calls[0]?.url).toBe("https://relay.test/oauth/link-code");
		expect(new Headers(calls[0]?.init.headers).get("authorization")).toBe("Bearer dz_acct");
		expect(JSON.parse(String(calls[0]?.init.body))).toEqual({ gatewayId: "gw-1" });
	});

	it("explains a gateway that is not connected yet", async () => {
		const fetchImpl = (async () =>
			Response.json({ error: "gateway_not_connected" }, { status: 403 })) as unknown as typeof fetch;
		await expect(
			requestLinkCode(
				{ url: "https://relay.test", accountToken: "dz", gatewayId: "gw-1", accessMode: "pii-redacted" },
				fetchImpl,
			),
		).rejects.toThrow(/not connected/);
	});
});
