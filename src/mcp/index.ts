#!/usr/bin/env node
import { randomBytes } from "node:crypto";
import { chmodSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import type { AutoRAGAgentOptions } from "../agent/agent.ts";
import { enforceSupportedRuntime } from "../cli/runtime-check.ts";
import { resolveAutoRAGHome } from "../config/home.ts";
import type { PreflightResult } from "./preflight.ts";
import type { AutoRAGMcpAskHandler } from "./server.ts";

function parseBoolean(value: string | undefined, fallback = false): boolean {
	if (value === undefined) return fallback;
	const normalized = value.trim().toLowerCase();
	if (normalized === "") return fallback;
	if (normalized === "1" || normalized === "true") return true;
	if (normalized === "0" || normalized === "false") return false;
	return fallback;
}

function resolveToggle(
	enableFlag: boolean | undefined,
	disableFlag: boolean | undefined,
	envValue: string | undefined,
	fallback: boolean,
	name: string,
): boolean {
	if (enableFlag === true && disableFlag === true) {
		throw new Error(`Do not combine --${name} and --no-${name}.`);
	}
	if (disableFlag === true) return false;
	if (enableFlag === true) return true;
	return parseBoolean(envValue, fallback);
}

function parseTools(value: string | undefined): readonly string[] | undefined {
	if (value === undefined || value.trim() === "") return undefined;
	return value
		.split(",")
		.map((tool) => tool.trim())
		.filter((tool) => tool.length > 0);
}

function isInvokedDirectly(): boolean {
	const entry = process.argv[1];
	if (entry === undefined) return false;
	try {
		return realpathSync(entry) === realpathSync(fileURLToPath(import.meta.url));
	} catch {
		return false;
	}
}

const TOKEN_FILE = "mcp-http-token";

const USAGE = `autorag-mcp - AutoRAG MCP server

  autorag-mcp                       stdio (default; what Hermes, Claude Code and Codex spawn)
  autorag-mcp --http [options]      streamable HTTP, for agents that run in a cloud and reach you through a URL
  autorag-mcp --check URL [--json]  replay a cloud agent's connect sequence against URL (e.g. your tunnel's /mcp)

Options:
  --no-code          disable autorag.code (enabled by default; also AUTORAG_MCP_CODE=0; --code forces on)
  --no-agent         disable autorag.ask (enabled by default for reload-free agent calls; also AUTORAG_MCP_AGENT=0;
                     --agent forces on)

HTTP options:
  --host HOST        interface to bind (default 127.0.0.1)
  --port PORT        port (default 8765; 0 picks a free one)
  --public-url URL   https origin the agent reaches this server at (tunnel/proxy); enables the OAuth endpoints
                     connector-only clients need. Also AUTORAG_MCP_PUBLIC_URL.
  --allow-write      also offer autorag.refresh, autorag.report and autorag.convert (default: read-only)

Relay (E2EE tunnel to a Dazzi relay, any mode; also AUTORAG_RELAY_URL, _ACCOUNT_TOKEN, _GATEWAY_ID, _AGENT_TOKEN, _ACCESS_MODE):
  --relay URL                    relay to connect to
  --relay-account-token TOKEN    account bearer token for the relay
  --relay-gateway-id ID          name this gateway is reachable as (default autorag-<hostname>)
  --relay-agent-token TOKEN      optional bearer for the per-gateway /agent/<id>/ path
  --relay-access-mode MODE       pii-redacted (default) or full-access
  --relay-link-code              print a code that pairs an AI app with the running gateway, then exit
                                 (add <relay>/mcp to Claude, ChatGPT or Grok and type the code when asked)

Auth: every request needs "Authorization: Bearer <owner token>". The token is AUTORAG_MCP_TOKEN (at least 32
characters) or, when unset, a random one kept at $AUTORAG_HOME/${TOKEN_FILE} (owner-only).
--check exits 1 if any step fails. It reads the owner token from AUTORAG_MCP_TOKEN (or the token file) and never prints it.
Env: AUTORAG_MCP_TOOLS, AUTORAG_MCP_READ_ONLY (stdio), AUTORAG_MCP_AGENT, AUTORAG_MCP_CODE, AUTORAG_CONFIG, AUTORAG_HOME.`;

export function createMcpAskHandler(
	options: { readonly env?: NodeJS.ProcessEnv; readonly readOnly?: boolean } = {},
): AutoRAGMcpAskHandler {
	return async (request) => {
		const env = options.env ?? process.env;
		const [
			{ AutoRAGAgent },
			{
				buildAgentOptions,
				resolveAgentModel,
				resolveConfig,
				resolveQueryDecompositionModel,
				resolveSllmDecisionModel,
			},
		] = await Promise.all([import("../agent/agent.ts"), import("../cli/config.ts")]);
		const config = resolveConfig({ flags: {}, env });
		const resolvedModel = await resolveAgentModel(config, { env });
		const decompositionModel = await resolveQueryDecompositionModel(config, { env });
		const decisionSllm = await resolveSllmDecisionModel(config, { env });
		const baseOptions = buildAgentOptions(config, undefined, env);
		const agentOptions: AutoRAGAgentOptions = {
			...baseOptions,
			hostContext: { surface: "mcp", mcpReadOnly: options.readOnly === true },
			model: resolvedModel.model,
			...(resolvedModel.apiKey !== undefined ? { apiKey: resolvedModel.apiKey } : {}),
			...(resolvedModel.providerApiKeys !== undefined ? { providerApiKeys: resolvedModel.providerApiKeys } : {}),
			...(decompositionModel !== undefined ? { queryDecomposition: decompositionModel } : {}),
			...(decisionSllm !== undefined ? { jev: { ...baseOptions.jev, sllm: decisionSllm } } : {}),
			...(options.readOnly === true ? { permissionMode: "readonly" } : {}),
			...(request.approveSend === undefined ? {} : { approveSend: request.approveSend }),
		};
		const agent = new AutoRAGAgent(agentOptions);
		return agent.searchDocuments(request.query, {
			...(request.routeOverride === undefined ? {} : { routeOverride: request.routeOverride }),
			...(request.topK === undefined ? {} : { topK: request.topK }),
			...(request.scope === undefined ? {} : { scope: request.scope }),
			...(request.since === undefined ? {} : { since: request.since }),
			...(request.until === undefined ? {} : { until: request.until }),
			...(request.signal === undefined ? {} : { signal: request.signal }),
		});
	};
}

function resolveOwnerToken(env: NodeJS.ProcessEnv): { token: string; file?: string } {
	const fromEnv = env.AUTORAG_MCP_TOKEN?.trim();
	if (fromEnv !== undefined && fromEnv !== "") return { token: fromEnv };
	const home = resolveAutoRAGHome(env);
	const file = join(home, TOKEN_FILE);
	try {
		const existing = readFileSync(file, "utf8").trim();
		if (existing !== "") return { token: existing, file };
	} catch {}
	mkdirSync(home, { recursive: true });
	const token = randomBytes(32).toString("base64url");
	writeFileSync(file, `${token}\n`, { mode: 0o600, flag: "wx" });
	chmodSync(file, 0o600);
	return { token, file };
}

function existingOwnerToken(env: NodeJS.ProcessEnv): string | undefined {
	const fromEnv = env.AUTORAG_MCP_TOKEN?.trim();
	if (fromEnv !== undefined && fromEnv !== "") return fromEnv;
	try {
		const stored = readFileSync(join(resolveAutoRAGHome(env), TOKEN_FILE), "utf8").trim();
		return stored === "" ? undefined : stored;
	} catch {
		return undefined;
	}
}

function renderPreflight(result: PreflightResult): string {
	const width = Math.max(...result.steps.map((step) => step.name.length));
	const lines = result.steps.map((step) => `${step.status.padEnd(4)}  ${step.name.padEnd(width)}  ${step.detail}`);
	return `${lines.join("\n")}\n${result.ok ? "OK" : "FAILED"}\n`;
}

export async function main(argv: readonly string[] = process.argv.slice(2)): Promise<void> {
	const { values } = parseArgs({
		args: [...argv],
		strict: true,
		options: {
			http: { type: "boolean" },
			host: { type: "string" },
			port: { type: "string" },
			"public-url": { type: "string" },
			"allow-write": { type: "boolean" },
			agent: { type: "boolean" },
			"no-agent": { type: "boolean" },
			code: { type: "boolean" },
			"no-code": { type: "boolean" },
			check: { type: "string" },
			json: { type: "boolean" },
			relay: { type: "string" },
			"relay-account-token": { type: "string" },
			"relay-gateway-id": { type: "string" },
			"relay-agent-token": { type: "string" },
			"relay-access-mode": { type: "string" },
			"relay-link-code": { type: "boolean" },
			help: { type: "boolean", short: "h" },
		},
	});
	if (values.help === true) {
		process.stdout.write(`${USAGE}\n`);
		return;
	}
	if (values.check !== undefined) {
		if (values.http === true) throw new Error("--check inspects a running server; do not combine it with --http.");
		const { runPreflight } = await import("./preflight.ts");
		const result = await runPreflight(values.check, { token: existingOwnerToken(process.env) });
		process.stdout.write(values.json === true ? `${JSON.stringify(result, null, 2)}\n` : renderPreflight(result));
		if (!result.ok) process.exitCode = 1;
		return;
	}
	if (values.json === true) throw new Error("--json only applies with --check.");
	const [{ setSecretRedactionSurface }, { requestLinkCode, resolveRelayConfig, startRelay }] = await Promise.all([
		import("../privacy/index.ts"),
		import("../relay/runtime.ts"),
	]);
	setSecretRedactionSurface("mcp");
	const relayConfig = resolveRelayConfig(values, process.env);
	if (values["relay-link-code"] === true) {
		if (relayConfig === undefined) throw new Error("--relay-link-code needs --relay <url> (or AUTORAG_RELAY_URL).");
		const link = await requestLinkCode(relayConfig);
		process.stdout.write(
			`Add this MCP server to your AI app: ${link.mcpUrl}\nWhen it asks, enter the code: ${link.code} (valid until ${link.expiresAt})\n`,
		);
		return;
	}
	const tools = parseTools(process.env.AUTORAG_MCP_TOOLS);
	if (values.http !== true) {
		for (const flag of ["host", "port", "public-url", "allow-write"] as const) {
			if (values[flag] !== undefined) throw new Error(`--${flag} only applies with --http.`);
		}
	}
	const readOnly =
		values.http === true ? values["allow-write"] !== true : parseBoolean(process.env.AUTORAG_MCP_READ_ONLY);
	const enableAgent = resolveToggle(values.agent, values["no-agent"], process.env.AUTORAG_MCP_AGENT, true, "agent");
	const ask = enableAgent ? createMcpAskHandler({ env: process.env, readOnly }) : undefined;
	const code = resolveToggle(values.code, values["no-code"], process.env.AUTORAG_MCP_CODE, true, "code");
	const [{ createAutoRAGLite }, { configSignature, createReloadingLite }] = await Promise.all([
		import("../core.ts"),
		import("./reloading-lite.ts"),
	]);
	const lite = createReloadingLite({
		create: () => createAutoRAGLite({ env: process.env, readOnly }),
		signature: () => configSignature(process.env),
		onError: (error) =>
			process.stderr.write(`autorag-mcp: keeping the previous config, the new one failed: ${error.message}\n`),
	});
	const connectRelay = async (): Promise<void> => {
		if (relayConfig === undefined) return;
		await startRelay(relayConfig, lite, process.env, (error) =>
			process.stderr.write(`autorag-mcp: relay: ${error.message}\n`),
		);
		process.stderr.write(`autorag-mcp: relay connected as ${relayConfig.gatewayId} (${relayConfig.accessMode})\n`);
		process.stderr.write(
			`autorag-mcp: AI apps connect at ${relayConfig.url.replace(/\/+$/, "")}/mcp; run with --relay-link-code for a pairing code\n`,
		);
	};
	if (values.http !== true) {
		const [{ StdioServerTransport }, { createAutoRAGMcpServer }] = await Promise.all([
			import("@modelcontextprotocol/server/stdio"),
			import("./server.ts"),
		]);
		const server = createAutoRAGMcpServer(lite, { readOnly, tools, ask, code });
		await server.connect(new StdioServerTransport());
		await connectRelay();
		return;
	}
	await connectRelay();
	const port = values.port === undefined ? 8765 : Number(values.port);
	if (!Number.isInteger(port) || port < 0 || port > 65535) throw new Error(`Invalid --port: ${values.port}`);
	const owner = resolveOwnerToken(process.env);
	process.stderr.write(
		owner.file === undefined
			? "autorag-mcp: owner token from AUTORAG_MCP_TOKEN\n"
			: `autorag-mcp: owner token stored at ${owner.file}\n`,
	);
	const { startMcpHttpServer } = await import("./http.ts");
	const http = await startMcpHttpServer({
		lite,
		host: values.host,
		port,
		publicUrl: values["public-url"] ?? process.env.AUTORAG_MCP_PUBLIC_URL?.trim() ?? undefined,
		ownerToken: owner.token,
		readOnly,
		tools,
		ask,
		code,
		onError: (error) => process.stderr.write(`autorag-mcp: ${error.message}\n`),
	});
	if (http.publicMcpUrl !== undefined) process.stderr.write(`autorag-mcp: public endpoint ${http.publicMcpUrl}\n`);
	process.stderr.write(`autorag-mcp: listening on ${http.url} (${readOnly ? "read-only" : "read-write"})\n`);
	const stop = (): void => {
		http.close().finally(() => process.exit(0));
	};
	process.once("SIGTERM", stop);
	process.once("SIGINT", stop);
}

if (isInvokedDirectly()) {
	enforceSupportedRuntime()
		.then((handled) => (handled ? undefined : main()))
		.catch((error: unknown) => {
			process.stderr.write(`${error instanceof Error ? (error.stack ?? error.message) : String(error)}\n`);
			process.exitCode = 1;
		});
}
