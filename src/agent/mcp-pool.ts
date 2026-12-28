import { type ChildProcess, execSync, spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import type { McpTransportFactory } from "@earendil-works/pi-coding-agent";

type PiMcpTransport = ReturnType<McpTransportFactory>;
type PiMcpMessage = Parameters<PiMcpTransport["send"]>[0];
type PiMcpSendOptions = Parameters<PiMcpTransport["send"]>[1];
type PiMcpMessageListener = Parameters<PiMcpTransport["onMessage"]>[0];
type PiMcpErrorListener = Parameters<PiMcpTransport["onError"]>[0];
type PiMcpCloseListener = Parameters<PiMcpTransport["onClose"]>[0];
type PiMcpEntry = Parameters<McpTransportFactory>[0];
type PiMcpAuthProvider = Parameters<McpTransportFactory>[2];
type JsonRpcId = string | number;

interface StreamableHttpTransportOptions {
	readonly url: string;
	readonly headers?: Readonly<Record<string, string>>;
	readonly authProvider?: PiMcpAuthProvider;
}

type StreamableHttpTransportCtor = new (options: StreamableHttpTransportOptions) => PiMcpTransport;

const PI_MCP_SPECIFIER = "@earendil-works/pi-mcp";
const PI_CODING_AGENT_SPECIFIER = "@earendil-works/pi-coding-agent";

let cachedStreamableHttpCtor: StreamableHttpTransportCtor | undefined;

async function loadStreamableHttpTransportCtor(): Promise<StreamableHttpTransportCtor> {
	if (cachedStreamableHttpCtor !== undefined) return cachedStreamableHttpCtor;
	try {
		const mod = (await import(PI_MCP_SPECIFIER)) as {
			readonly StreamableHttpTransport: StreamableHttpTransportCtor;
		};
		cachedStreamableHttpCtor = mod.StreamableHttpTransport;
		return cachedStreamableHttpCtor;
	} catch {
		const codingAgentUrl = import.meta.resolve(PI_CODING_AGENT_SPECIFIER);
		const codingAgentDir = dirname(fileURLToPath(codingAgentUrl));
		const candidates = [
			resolve(codingAgentDir, "..", "node_modules", "@earendil-works", "pi-mcp", "dist", "index.js"),
			resolve(codingAgentDir, "..", "..", "pi-mcp", "dist", "index.js"),
		];
		for (const candidate of candidates) {
			if (!existsSync(candidate)) continue;
			const mod = (await import(pathToFileURL(candidate).href)) as {
				readonly StreamableHttpTransport: StreamableHttpTransportCtor;
			};
			cachedStreamableHttpCtor = mod.StreamableHttpTransport;
			return cachedStreamableHttpCtor;
		}
		throw new Error("Unable to load StreamableHttpTransport from @earendil-works/pi-mcp");
	}
}

class LazyStreamableHttpTransport implements PiMcpTransport {
	private readonly options: StreamableHttpTransportOptions;
	private inner: PiMcpTransport | undefined;
	private startPromise: Promise<void> | undefined;
	private closed = false;
	private closeEmitted = false;
	private protocolVersion: string | undefined;
	private readonly messageListeners = new Set<PiMcpMessageListener>();
	private readonly errorListeners = new Set<PiMcpErrorListener>();
	private readonly closeListeners = new Set<PiMcpCloseListener>();
	private readonly innerUnsubs: (() => void)[] = [];

	constructor(options: StreamableHttpTransportOptions) {
		this.options = options;
	}

	async start(): Promise<void> {
		if (this.closed) throw new Error("MCP HTTP transport closed");
		if (this.startPromise !== undefined) return this.startPromise;
		this.startPromise = (async () => {
			const StreamableHttpTransport = await loadStreamableHttpTransportCtor();
			if (this.closed) throw new Error("MCP HTTP transport closed");
			const inner = new StreamableHttpTransport(this.options);
			this.innerUnsubs.push(
				inner.onMessage((message) => {
					for (const listener of this.messageListeners) listener(message);
				}),
				inner.onError((error) => {
					for (const listener of this.errorListeners) listener(error);
				}),
				inner.onClose(() => {
					this.emitCloseOnce();
				}),
			);
			if (this.protocolVersion !== undefined) inner.setProtocolVersion?.(this.protocolVersion);
			this.inner = inner;
			await inner.start();
			if (this.closed) {
				this.inner = undefined;
				try {
					await inner.close().catch(() => {});
				} finally {
					for (const unsub of this.innerUnsubs.splice(0)) unsub();
				}
			}
		})();
		return this.startPromise;
	}

	setProtocolVersion(version: string): void {
		this.protocolVersion = version;
		this.inner?.setProtocolVersion?.(version);
	}

	async send(message: PiMcpMessage, options?: PiMcpSendOptions): Promise<void> {
		if (this.inner === undefined) throw new Error("MCP HTTP transport not started");
		return this.inner.send(message, options);
	}

	async close(): Promise<void> {
		if (this.closed) return;
		this.closed = true;
		const inner = this.inner;
		this.inner = undefined;
		if (inner !== undefined) {
			try {
				await inner.close();
			} finally {
				for (const unsub of this.innerUnsubs.splice(0)) unsub();
			}
		}
		this.emitCloseOnce();
	}

	onMessage(listener: PiMcpMessageListener): () => void {
		this.messageListeners.add(listener);
		return () => {
			this.messageListeners.delete(listener);
		};
	}

	onError(listener: PiMcpErrorListener): () => void {
		this.errorListeners.add(listener);
		return () => {
			this.errorListeners.delete(listener);
		};
	}

	onClose(listener: PiMcpCloseListener): () => void {
		this.closeListeners.add(listener);
		return () => {
			this.closeListeners.delete(listener);
		};
	}

	private emitCloseOnce(): void {
		if (this.closeEmitted) return;
		this.closeEmitted = true;
		for (const listener of this.closeListeners) listener();
	}
}

const DEFAULT_IDLE_TTL_MS = 0;
const STDIN_CLOSE_GRACE_MS = 500;
const DEFAULT_CLOSE_TIMEOUT_MS = 2_000;
const MAX_MESSAGE_BYTES = 16 * 1024 * 1024;
const MAX_STDERR_BYTES = 8 * 1024;
const USE_PROCESS_GROUPS = process.platform !== "win32";
const ENV_VAR_NAME_RE = /^[A-Za-z_][A-Za-z0-9_]*$/u;
const ENV_VAR_NAME_PREFIX_RE = /^[A-Za-z_][A-Za-z0-9_]*/u;

const liveProcessGroups = new Set<number>();
let exitHookInstalled = false;

function installExitHook(): void {
	if (exitHookInstalled) return;
	exitHookInstalled = true;
	process.once("exit", () => {
		for (const pid of liveProcessGroups) {
			try {
				process.kill(-pid, "SIGTERM");
			} catch {}
		}
	});
}

function killChildTree(child: ChildProcess, signal: NodeJS.Signals): void {
	const pid = child.pid;
	if (process.platform === "win32" && pid !== undefined) {
		if (child.exitCode !== null) return;
		spawn("taskkill", ["/pid", String(pid), "/T", "/F"], { stdio: "ignore", windowsHide: true }).on(
			"error",
			() => {},
		);
		return;
	}
	if (USE_PROCESS_GROUPS && pid !== undefined) {
		try {
			process.kill(-pid, signal);
			return;
		} catch {}
	}
	try {
		child.kill(signal);
	} catch {}
}

function expandHome(value: string): string {
	if (value === "~") return homedir();
	if (value.startsWith("~/") || (process.platform === "win32" && value.startsWith("~\\"))) {
		return join(homedir(), value.slice(2));
	}
	return value;
}

function resolveEnvValueOrThrow(raw: string, description: string): string {
	if (raw.startsWith("!")) {
		const command = raw.slice(1);
		try {
			const output = execSync(command, {
				encoding: "utf8",
				timeout: 10_000,
				stdio: ["ignore", "pipe", "ignore"],
				windowsHide: true,
			}).trim();
			if (output.length > 0) return output;
		} catch {}
		throw new Error(`Failed to resolve ${description} from shell command: ${command}`);
	}
	let resolved = "";
	let index = 0;
	const missing: string[] = [];
	while (index < raw.length) {
		const dollar = raw.indexOf("$", index);
		if (dollar < 0) {
			resolved += raw.slice(index);
			break;
		}
		resolved += raw.slice(index, dollar);
		const next = raw[dollar + 1];
		if (next === "$" || next === "!") {
			resolved += next;
			index = dollar + 2;
			continue;
		}
		if (next === "{") {
			const end = raw.indexOf("}", dollar + 2);
			if (end >= 0) {
				const name = raw.slice(dollar + 2, end);
				if (ENV_VAR_NAME_RE.test(name)) {
					const val = process.env[name];
					if (val === undefined || val === "") missing.push(name);
					else resolved += val;
					index = end + 1;
					continue;
				}
			}
		}
		const match = ENV_VAR_NAME_PREFIX_RE.exec(raw.slice(dollar + 1));
		if (match !== null) {
			const name = match[0];
			const val = process.env[name];
			if (val === undefined || val === "") missing.push(name);
			else resolved += val;
			index = dollar + 1 + name.length;
			continue;
		}
		resolved += "$";
		index = dollar + 1;
	}
	if (missing.length === 1) {
		throw new Error(`Failed to resolve ${description} from environment variable: ${missing[0]}`);
	}
	if (missing.length > 1) {
		throw new Error(`Failed to resolve ${description} from environment variables: ${missing.join(", ")}`);
	}
	return resolved;
}

interface StdioSpawnSpec {
	readonly name: string;
	readonly command: string;
	readonly args: readonly string[];
	readonly cwd: string;
	readonly env: Readonly<Record<string, string>>;
}

function poolKeyForSpec(spec: StdioSpawnSpec): string {
	const sortedEnv = Object.entries(spec.env).sort(([a], [b]) => a.localeCompare(b));
	return JSON.stringify([spec.name, spec.command, spec.args, spec.cwd, sortedEnv]);
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null;
}

function isRequestMessage(message: PiMcpMessage): message is PiMcpMessage & {
	readonly id: JsonRpcId;
	readonly method: string;
	readonly params?: unknown;
} {
	return isRecord(message) && "id" in message && "method" in message && typeof message.method === "string";
}

function isNotificationMessage(message: PiMcpMessage): message is PiMcpMessage & {
	readonly method: string;
	readonly params?: unknown;
} {
	return isRecord(message) && !("id" in message) && "method" in message && typeof message.method === "string";
}

function isResponseMessage(message: PiMcpMessage): message is PiMcpMessage & {
	readonly id: JsonRpcId;
} {
	return isRecord(message) && "id" in message && !("method" in message);
}

function normalizeWireId(id: unknown): number | undefined {
	if (typeof id === "number" && Number.isInteger(id)) return id;
	if (typeof id === "string" && /^\d+$/u.test(id)) return Number.parseInt(id, 10);
	return undefined;
}

interface InflightRequest {
	readonly client: PooledClientSession;
	readonly originalId: JsonRpcId;
	readonly hadProgressToken: boolean;
}

type InitializeOutcome =
	{ readonly ok: true; readonly result: unknown } | { readonly ok: false; readonly error: unknown };

class PooledClientSession implements PiMcpTransport {
	private readonly pool: SharedStdioMcpPool;
	private readonly key: string;
	private readonly spec: StdioSpawnSpec;
	private readonly messageListeners = new Set<(message: PiMcpMessage) => void>();
	private readonly errorListeners = new Set<(error: Error) => void>();
	private readonly closeListeners = new Set<() => void>();
	private started = false;
	private closed = false;
	private closeEmitted = false;
	private proc: PooledStdioProcess | undefined;

	constructor(pool: SharedStdioMcpPool, key: string, spec: StdioSpawnSpec) {
		this.pool = pool;
		this.key = key;
		this.spec = spec;
	}

	onMessage(listener: (message: PiMcpMessage) => void): () => void {
		this.messageListeners.add(listener);
		return () => this.messageListeners.delete(listener);
	}

	onError(listener: (error: Error) => void): () => void {
		this.errorListeners.add(listener);
		return () => this.errorListeners.delete(listener);
	}

	onClose(listener: () => void): () => void {
		this.closeListeners.add(listener);
		return () => this.closeListeners.delete(listener);
	}

	deliverMessage(message: PiMcpMessage): void {
		if (this.closed) return;
		for (const listener of this.messageListeners) listener(message);
	}

	deliverError(error: Error): void {
		if (this.closed) return;
		for (const listener of this.errorListeners) listener(error);
	}

	deliverClose(): void {
		this.closed = true;
		if (this.closeEmitted) return;
		this.closeEmitted = true;
		for (const listener of this.closeListeners) listener();
	}

	async start(): Promise<void> {
		if (this.started) throw new Error("MCP stdio transport already started");
		if (this.closed) throw new Error("MCP connection closed");
		this.started = true;
		const proc = this.pool.acquire(this.key, this.spec, this);
		this.proc = proc;
		try {
			await proc.ensureStarted();
		} catch (error) {
			this.proc = undefined;
			await this.pool.release(this.key, proc, this);
			throw error;
		}
	}

	async send(message: PiMcpMessage): Promise<void> {
		if (!this.started || this.closed || this.proc === undefined) {
			throw new Error("MCP connection closed");
		}
		await this.proc.sendFromClient(this, message);
	}

	async close(): Promise<void> {
		if (this.closed) {
			this.deliverClose();
			return;
		}
		this.closed = true;
		const proc = this.proc;
		this.proc = undefined;
		this.deliverClose();
		if (proc !== undefined) {
			await this.pool.release(this.key, proc, this);
		}
	}
}

class PooledStdioProcess {
	readonly clients = new Set<PooledClientSession>();
	private readonly spec: StdioSpawnSpec;
	private readonly onClosed: () => void;
	private child: ChildProcess | undefined;
	private startPromise: Promise<void> | undefined;
	private shutdownPromise: Promise<void> | undefined;
	private closed = false;
	private stdoutBuffer = "";
	private stderrTail = "";
	private nextWireId = 1;
	private readonly inflight = new Map<number, InflightRequest>();
	private readonly serverRequests = new Map<JsonRpcId, PooledClientSession>();
	private initializeOutcome: InitializeOutcome | undefined;
	private initializeWaiters: Array<{
		readonly client: PooledClientSession;
		readonly originalId: JsonRpcId;
	}> = [];
	private initializeWireId: number | undefined;
	private initializedNotificationSent = false;
	private idleTimer: ReturnType<typeof setTimeout> | undefined;

	constructor(spec: StdioSpawnSpec, onClosed: () => void) {
		this.spec = spec;
		this.onClosed = onClosed;
	}

	get pid(): number | undefined {
		return this.child?.pid;
	}

	get isClosed(): boolean {
		return this.closed;
	}

	cancelIdleShutdown(): void {
		if (this.idleTimer !== undefined) {
			clearTimeout(this.idleTimer);
			this.idleTimer = undefined;
		}
	}

	scheduleIdleShutdown(ttlMs: number, onExpire: () => void): void {
		this.cancelIdleShutdown();
		const timer = setTimeout(() => {
			this.idleTimer = undefined;
			if (this.clients.size === 0) onExpire();
		}, ttlMs);
		timer.unref?.();
		this.idleTimer = timer;
	}

	ensureStarted(): Promise<void> {
		if (this.closed) return Promise.reject(new Error("MCP connection closed"));
		if (this.startPromise !== undefined) return this.startPromise;
		this.startPromise = this.spawnProcess();
		return this.startPromise;
	}

	private async spawnProcess(): Promise<void> {
		const env = { ...process.env, ...this.spec.env };
		const needsShell = process.platform === "win32" && /\.(?:cmd|bat)$/iu.test(this.spec.command);
		const child = spawn(this.spec.command, [...this.spec.args], {
			cwd: this.spec.cwd,
			env,
			stdio: ["pipe", "pipe", "pipe"],
			windowsHide: true,
			detached: USE_PROCESS_GROUPS,
			...(needsShell ? { shell: true } : {}),
		});
		this.child = child;
		const pid = child.pid;
		if (USE_PROCESS_GROUPS && pid !== undefined) {
			installExitHook();
			liveProcessGroups.add(pid);
			child.once("close", () => liveProcessGroups.delete(pid));
		}

		child.stdout?.on("data", (chunk: Buffer) => this.handleStdout(chunk));
		child.stdout?.on("error", (error) => this.broadcastError(error));
		child.stdin?.on("error", (error) => {
			if (!this.closed) this.broadcastError(error);
		});
		child.stderr?.on("data", (chunk: Buffer) => this.handleStderr(chunk));
		child.stderr?.on("error", (error) => this.broadcastError(error));

		await new Promise<void>((resolveSpawn, rejectSpawn) => {
			const onSpawn = (): void => {
				child.off("error", onError);
				resolveSpawn();
			};
			const onError = (error: Error): void => {
				child.off("spawn", onSpawn);
				this.closed = true;
				this.child = undefined;
				this.onClosed();
				rejectSpawn(error);
			};
			child.once("spawn", onSpawn);
			child.once("error", onError);
		});

		child.on("error", (error) => {
			if (!this.closed) this.broadcastError(error);
		});
		child.on("close", () => {
			this.handleProcessExit();
		});
	}

	private handleStderr(chunk: Buffer): void {
		this.stderrTail += chunk.toString("utf8");
		if (this.stderrTail.length > MAX_STDERR_BYTES) {
			this.stderrTail = this.stderrTail.slice(-MAX_STDERR_BYTES);
		}
	}

	private handleStdout(chunk: Buffer): void {
		this.stdoutBuffer += chunk.toString("utf8");
		if (Buffer.byteLength(this.stdoutBuffer, "utf8") > MAX_MESSAGE_BYTES) {
			this.stdoutBuffer = "";
			this.broadcastError(new Error(`MCP message exceeded ${MAX_MESSAGE_BYTES} bytes`));
			return;
		}
		for (;;) {
			const newline = this.stdoutBuffer.indexOf("\n");
			if (newline < 0) break;
			const rawLine = this.stdoutBuffer.slice(0, newline).replace(/\r$/u, "");
			this.stdoutBuffer = this.stdoutBuffer.slice(newline + 1);
			if (rawLine.trim().length === 0) continue;
			let parsed: unknown;
			try {
				parsed = JSON.parse(rawLine);
			} catch (error) {
				this.broadcastError(error instanceof Error ? error : new Error(String(error)));
				continue;
			}
			if (!isRecord(parsed)) continue;
			this.routeIncoming(parsed as unknown as PiMcpMessage);
		}
	}

	private routeIncoming(message: PiMcpMessage): void {
		if (isResponseMessage(message)) {
			const wireId = normalizeWireId(message.id);
			if (wireId === undefined) return;
			if (wireId === this.initializeWireId) {
				this.initializeWireId = undefined;
				const outcome: InitializeOutcome =
					"error" in message
						? { ok: false, error: (message as { readonly error: unknown }).error }
						: { ok: true, result: (message as { readonly result: unknown }).result };
				if (outcome.ok) this.initializeOutcome = outcome;
				const waiters = this.initializeWaiters;
				this.initializeWaiters = [];
				for (const waiter of waiters) {
					this.deliverInitializeOutcome(waiter.client, waiter.originalId, outcome);
				}
				return;
			}
			const pending = this.inflight.get(wireId);
			if (pending === undefined) return;
			this.inflight.delete(wireId);
			pending.client.deliverMessage({ ...message, id: pending.originalId } as PiMcpMessage);
			return;
		}
		if (isNotificationMessage(message)) {
			if (
				message.method === "notifications/progress" &&
				isRecord(message.params) &&
				"progressToken" in message.params
			) {
				const token = normalizeWireId(message.params.progressToken);
				if (token !== undefined) {
					const pending = this.inflight.get(token);
					if (pending?.hadProgressToken) {
						pending.client.deliverMessage({
							...message,
							params: { ...message.params, progressToken: pending.originalId },
						} as PiMcpMessage);
						return;
					}
				}
			}
			for (const client of this.clients) client.deliverMessage(message);
			return;
		}
		const req = message as unknown;
		if (isRecord(req) && "id" in req && typeof req.method === "string") {
			const target = this.clients.values().next().value;
			if (target !== undefined) {
				this.serverRequests.set(req.id as JsonRpcId, target);
				target.deliverMessage(message);
			}
		}
	}

	private deliverInitializeOutcome(
		client: PooledClientSession,
		originalId: JsonRpcId,
		outcome: InitializeOutcome,
	): void {
		if (!this.clients.has(client)) return;
		const reply = outcome.ok
			? ({ jsonrpc: "2.0", id: originalId, result: outcome.result } as PiMcpMessage)
			: ({ jsonrpc: "2.0", id: originalId, error: outcome.error } as PiMcpMessage);
		client.deliverMessage(reply);
	}

	async sendFromClient(client: PooledClientSession, message: PiMcpMessage): Promise<void> {
		if (this.closed || !this.clients.has(client)) {
			throw new Error("MCP connection closed");
		}
		if (isRequestMessage(message)) {
			if (message.method === "initialize") {
				if (this.initializeOutcome !== undefined) {
					const cached = this.initializeOutcome;
					queueMicrotask(() => this.deliverInitializeOutcome(client, message.id, cached));
					return;
				}
				this.initializeWaiters.push({ client, originalId: message.id });
				if (this.initializeWireId !== undefined) return;
				const wireId = this.nextWireId++;
				this.initializeWireId = wireId;
				try {
					await this.writeLine({ ...message, id: wireId });
				} catch (error) {
					if (this.initializeWireId === wireId) {
						this.initializeWireId = undefined;
					}
					const waiters = this.initializeWaiters.splice(0);
					const err = error instanceof Error ? error : new Error(String(error));
					for (const waiter of waiters) {
						if (waiter.client !== client) waiter.client.deliverError(err);
					}
					throw error;
				}
				return;
			}
			const wireId = this.nextWireId++;
			let params = message.params;
			let hadProgressToken = false;
			if (isRecord(params) && isRecord(params._meta) && params._meta.progressToken === message.id) {
				hadProgressToken = true;
				params = { ...params, _meta: { ...params._meta, progressToken: wireId } };
			}
			this.inflight.set(wireId, { client, originalId: message.id, hadProgressToken });
			try {
				await this.writeLine({ ...message, id: wireId, ...(params === undefined ? {} : { params }) });
			} catch (error) {
				this.inflight.delete(wireId);
				throw error;
			}
			return;
		}
		if (isNotificationMessage(message)) {
			if (message.method === "notifications/initialized") {
				if (this.initializedNotificationSent) return;
				this.initializedNotificationSent = true;
			}
			if (
				message.method === "notifications/cancelled" &&
				isRecord(message.params) &&
				"requestId" in message.params
			) {
				const targetOriginal = message.params.requestId;
				for (const [wireId, entry] of this.inflight) {
					if (entry.client === client && entry.originalId === targetOriginal) {
						await this.writeLine({ ...message, params: { ...message.params, requestId: wireId } });
						return;
					}
				}
				return;
			}
			await this.writeLine(message);
			return;
		}
		if (isResponseMessage(message)) {
			if (this.serverRequests.get(message.id) === client) {
				this.serverRequests.delete(message.id);
				await this.writeLine(message);
			}
		}
	}

	detachClient(client: PooledClientSession): void {
		this.clients.delete(client);
		for (const [wireId, entry] of this.inflight) {
			if (entry.client === client) this.inflight.delete(wireId);
		}
		for (const [reqId, owner] of this.serverRequests) {
			if (owner === client) this.serverRequests.delete(reqId);
		}
		this.initializeWaiters = this.initializeWaiters.filter((waiter) => waiter.client !== client);
	}

	private async writeLine(payload: unknown): Promise<void> {
		const stdin = this.child?.stdin;
		if (this.closed || !stdin?.writable) {
			throw new Error("MCP connection closed");
		}
		const serialized = `${JSON.stringify(payload)}\n`;
		await new Promise<void>((resolveWrite, rejectWrite) => {
			stdin.write(serialized, (error) => (error ? rejectWrite(error) : resolveWrite()));
		});
	}

	private broadcastError(error: Error): void {
		for (const client of this.clients) client.deliverError(error);
	}

	private handleProcessExit(): void {
		this.cancelIdleShutdown();
		this.closed = true;
		this.child = undefined;
		this.inflight.clear();
		this.serverRequests.clear();
		this.initializeWaiters = [];
		this.initializeWireId = undefined;
		this.onClosed();
		const remaining = [...this.clients];
		this.clients.clear();
		for (const client of remaining) client.deliverClose();
	}

	async shutdown(): Promise<void> {
		this.cancelIdleShutdown();
		if (this.shutdownPromise !== undefined) return this.shutdownPromise;
		this.closed = true;
		this.onClosed();
		const child = this.child;
		if (child === undefined) return;
		if (!USE_PROCESS_GROUPS && (child.exitCode !== null || child.signalCode !== null)) {
			child.stdin?.end();
			this.child = undefined;
			return;
		}
		this.shutdownPromise = new Promise<void>((resolveShutdown) => {
			const timers: Array<ReturnType<typeof setTimeout>> = [];
			const done = (): void => {
				for (const timer of timers) clearTimeout(timer);
				killChildTree(child, "SIGTERM");
				resolveShutdown();
			};
			child.once("close", done);
			const grace = Math.min(STDIN_CLOSE_GRACE_MS, DEFAULT_CLOSE_TIMEOUT_MS);
			const t1 = setTimeout(() => killChildTree(child, "SIGTERM"), grace);
			const t2 = setTimeout(() => killChildTree(child, "SIGKILL"), grace + DEFAULT_CLOSE_TIMEOUT_MS);
			const t3 = setTimeout(
				() => {
					child.off("close", done);
					resolveShutdown();
				},
				grace + DEFAULT_CLOSE_TIMEOUT_MS + 1_000,
			);
			t1.unref?.();
			t2.unref?.();
			t3.unref?.();
			timers.push(t1, t2, t3);
			child.stdin?.end();
		});
		await this.shutdownPromise;
	}
}

export interface PooledMcpTransportOptions {
	readonly idleTtlMs?: number;
}

export class SharedStdioMcpPool {
	private readonly processes = new Map<string, PooledStdioProcess>();
	private idleTtlMs: number;

	constructor(options: PooledMcpTransportOptions = {}) {
		this.idleTtlMs = Math.max(0, options.idleTtlMs ?? DEFAULT_IDLE_TTL_MS);
	}

	get activeProcessCount(): number {
		return this.processes.size;
	}

	getProcessPids(): number[] {
		const pids: number[] = [];
		for (const proc of this.processes.values()) {
			if (proc.pid !== undefined) pids.push(proc.pid);
		}
		return pids;
	}

	setIdleTtlMs(idleTtlMs: number): void {
		this.idleTtlMs = Math.max(0, idleTtlMs);
	}

	acquire(key: string, spec: StdioSpawnSpec, client: PooledClientSession): PooledStdioProcess {
		let proc = this.processes.get(key);
		if (proc === undefined || proc.isClosed) {
			proc = new PooledStdioProcess(spec, () => {
				if (this.processes.get(key) === proc) this.processes.delete(key);
			});
			this.processes.set(key, proc);
		}
		proc.cancelIdleShutdown();
		proc.clients.add(client);
		return proc;
	}

	async release(key: string, proc: PooledStdioProcess, client: PooledClientSession): Promise<void> {
		proc.detachClient(client);
		if (proc.clients.size > 0 || proc.isClosed) return;
		if (this.idleTtlMs <= 0) {
			if (this.processes.get(key) === proc) this.processes.delete(key);
			await proc.shutdown();
			return;
		}
		proc.scheduleIdleShutdown(this.idleTtlMs, () => {
			if (this.processes.get(key) === proc) this.processes.delete(key);
			void proc.shutdown();
		});
	}

	createTransport(entry: PiMcpEntry, cwd: string, authProvider?: PiMcpAuthProvider): PiMcpTransport {
		const config = entry.config;
		if ("url" in config) {
			const headers: Record<string, string> = {};
			for (const [key, value] of Object.entries(config.headers ?? {})) {
				headers[key] = resolveEnvValueOrThrow(value, `MCP server "${entry.name}" header "${key}"`);
			}
			return new LazyStreamableHttpTransport({
				url: config.url,
				headers,
				...(authProvider === undefined ? {} : { authProvider }),
			});
		}
		const env: Record<string, string> = {};
		for (const [key, value] of Object.entries(config.env ?? {})) {
			env[key] = resolveEnvValueOrThrow(value, `MCP server "${entry.name}" env "${key}"`);
		}
		const spec: StdioSpawnSpec = {
			name: entry.name,
			command: expandHome(config.command),
			args: (config.args ?? []).map(expandHome),
			cwd: resolve(cwd, expandHome(config.cwd ?? ".")),
			env,
		};
		return new PooledClientSession(this, poolKeyForSpec(spec), spec);
	}

	async closeAll(): Promise<void> {
		const entries = [...this.processes.values()];
		this.processes.clear();
		await Promise.allSettled(entries.map((proc) => proc.shutdown()));
	}
}

let sharedPool: SharedStdioMcpPool | undefined;

export function getSharedMcpPool(): SharedStdioMcpPool {
	sharedPool ??= new SharedStdioMcpPool();
	return sharedPool;
}

export function createPooledMcpTransportFactory(
	options?: PooledMcpTransportOptions & { readonly pool?: SharedStdioMcpPool },
): McpTransportFactory {
	const pool = options?.pool ?? getSharedMcpPool();
	if (options?.idleTtlMs !== undefined) pool.setIdleTtlMs(options.idleTtlMs);
	return (entry, cwd, authProvider) => pool.createTransport(entry, cwd, authProvider);
}

export async function closeSharedMcpPool(): Promise<void> {
	if (sharedPool === undefined) return;
	await sharedPool.closeAll();
}
