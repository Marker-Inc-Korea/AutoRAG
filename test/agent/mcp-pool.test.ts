import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import type { McpTransportFactory } from "@earendil-works/pi-coding-agent";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { SharedStdioMcpPool } from "../../src/agent/mcp-pool.ts";

const ECHO_SERVER = join(dirname(fileURLToPath(import.meta.url)), "..", "helpers", "echo-mcp-server.ts");

type Entry = Parameters<McpTransportFactory>[0];
type Transport = ReturnType<McpTransportFactory>;

function stdioEntry(name: string, env?: Record<string, string>): Entry {
	return {
		name,
		config: {
			command: process.execPath,
			args: [ECHO_SERVER],
			...(env === undefined ? {} : { env }),
		},
		source: "user",
	} as unknown as Entry;
}

function sendRpc(transport: Transport, message: Record<string, unknown>): Promise<Record<string, unknown>> {
	return new Promise((resolve, reject) => {
		const id = message.id;
		const offMsg = transport.onMessage((incoming) => {
			const record = incoming as unknown as Record<string, unknown>;
			if (record.id !== id) return;
			cleanup();
			resolve(record);
		});
		const offClose = transport.onClose(() => {
			cleanup();
			reject(new Error("transport closed before response"));
		});
		const cleanup = (): void => {
			offMsg();
			offClose();
		};
		void transport.send(message as unknown as Parameters<Transport["send"]>[0]).catch((err) => {
			cleanup();
			reject(err);
		});
	});
}

function isAlive(pid: number): boolean {
	try {
		process.kill(pid, 0);
		return true;
	} catch {
		return false;
	}
}

let root: string;
let pool: SharedStdioMcpPool;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-mcp-pool-"));
	pool = new SharedStdioMcpPool();
});

afterEach(async () => {
	await pool.closeAll();
	rmSync(root, { recursive: true, force: true });
});

describe("SharedStdioMcpPool", () => {
	it("multiplexes concurrent sessions over one stdio child process and shuts down when the last closes", async () => {
		const pidFile = join(root, "shared.pid");
		const entry = stdioEntry("echo", { ECHO_MCP_PID_FILE: pidFile });
		const t1 = pool.createTransport(entry, root);
		const t2 = pool.createTransport(entry, root);

		await Promise.all([t1.start(), t2.start()]);
		expect(pool.activeProcessCount).toBe(1);

		const initReq = {
			jsonrpc: "2.0",
			id: 1,
			method: "initialize",
			params: {
				protocolVersion: "2024-11-05",
				capabilities: {},
				clientInfo: { name: "test", version: "1.0.0" },
			},
		};
		const [r1, r2] = await Promise.all([sendRpc(t1, initReq), sendRpc(t2, initReq)]);
		expect(r1.id).toBe(1);
		expect(r2.id).toBe(1);
		expect((r1.result as { serverInfo: { name: string } }).serverInfo.name).toBe("echo-fixture");
		expect((r2.result as { serverInfo: { name: string } }).serverInfo.name).toBe("echo-fixture");

		await Promise.all([
			t1.send({ jsonrpc: "2.0", method: "notifications/initialized" } as Parameters<Transport["send"]>[0]),
			t2.send({ jsonrpc: "2.0", method: "notifications/initialized" } as Parameters<Transport["send"]>[0]),
		]);

		const [c1, c2] = await Promise.all([
			sendRpc(t1, {
				jsonrpc: "2.0",
				id: 2,
				method: "tools/call",
				params: { name: "echo", arguments: { text: "alpha" } },
			}),
			sendRpc(t2, {
				jsonrpc: "2.0",
				id: 2,
				method: "tools/call",
				params: { name: "echo", arguments: { text: "beta" } },
			}),
		]);
		expect((c1.result as { content: Array<{ text: string }> }).content[0]?.text).toBe("echo-fixture:alpha");
		expect((c2.result as { content: Array<{ text: string }> }).content[0]?.text).toBe("echo-fixture:beta");

		const pid = Number(readFileSync(pidFile, "utf8").trim());
		expect(isAlive(pid)).toBe(true);

		await t1.close();
		expect(pool.activeProcessCount).toBe(1);
		expect(isAlive(pid)).toBe(true);

		const c3 = await sendRpc(t2, {
			jsonrpc: "2.0",
			id: 3,
			method: "tools/call",
			params: { name: "echo", arguments: { text: "still-alive" } },
		});
		expect((c3.result as { content: Array<{ text: string }> }).content[0]?.text).toBe("echo-fixture:still-alive");

		await t2.close();
		expect(pool.activeProcessCount).toBe(0);
		await expect.poll(() => isAlive(pid), { timeout: 5_000 }).toBe(false);
	});

	it("isolates distinct server names even when they share command and args", async () => {
		const t1 = pool.createTransport(stdioEntry("server-a"), root);
		const t2 = pool.createTransport(stdioEntry("server-b"), root);

		await Promise.all([t1.start(), t2.start()]);
		expect(pool.activeProcessCount).toBe(2);
		expect(new Set(pool.getProcessPids()).size).toBe(2);

		await Promise.all([t1.close(), t2.close()]);
		expect(pool.activeProcessCount).toBe(0);
	});

	it("keeps idle process warm during idleTtlMs and cleans up on closeAll", async () => {
		pool.setIdleTtlMs(10_000);
		const entry = stdioEntry("warm");
		const t1 = pool.createTransport(entry, root);
		await t1.start();
		const [pid] = pool.getProcessPids();
		expect(pid).toBeDefined();
		await t1.close();

		expect(pool.activeProcessCount).toBe(1);
		expect(isAlive(pid!)).toBe(true);

		const t2 = pool.createTransport(entry, root);
		await t2.start();
		expect(pool.getProcessPids()).toEqual([pid]);
		await t2.close();

		await pool.closeAll();
		expect(pool.activeProcessCount).toBe(0);
		await expect.poll(() => isAlive(pid!), { timeout: 5_000 }).toBe(false);
	});
});
