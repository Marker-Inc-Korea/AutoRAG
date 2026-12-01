import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createServer, type Server } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ModelRuntime } from "@earendil-works/pi-coding-agent";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { refreshDazziCatalog } from "../../src/cloud/catalog-refresh.ts";
import { buildStoreEntry, mapServerModels } from "../../src/cloud/models.ts";
import { registerDazziProvider } from "../../src/cloud/provider.ts";
import { type FakeServer, startFakeServer } from "./helpers/fake-server.ts";

let root: string;
let agentDir: string;
let server: FakeServer | undefined;
let hanging: Server | undefined;
const savedAuthMode = process.env.AUTORAG_AUTH_MODE;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-catalog-refresh-"));
	agentDir = join(root, "agent");
	mkdirSync(agentDir, { recursive: true });
});

afterEach(async () => {
	await server?.close();
	server = undefined;
	await new Promise<void>((resolve) => {
		if (hanging === undefined) return resolve();
		hanging.closeAllConnections();
		hanging.close(() => resolve());
		hanging = undefined;
	});
	if (savedAuthMode === undefined) delete process.env.AUTORAG_AUTH_MODE;
	else process.env.AUTORAG_AUTH_MODE = savedAuthMode;
	rmSync(root, { recursive: true, force: true });
});

const entry = (id: string): Record<string, unknown> => ({
	id,
	name: id,
	context_window: 200_000,
	max_output_tokens: 8_192,
	input_modalities: ["text", "image"],
	reasoning: true,
	pricing: { input: 1, output: 2 },
});

/** Persist the catalog snapshot an earlier `/v1/models` refresh left behind. */
function seedSnapshot(ids: readonly string[]): void {
	const models = mapServerModels({ object: "list", data: ids.map(entry) });
	writeFileSync(
		join(agentDir, "models-store.json"),
		JSON.stringify({ dazzi: buildStoreEntry(models, "dazzi", "https://api.dazziapp.com/v1") }),
	);
}

const signIn = (): void =>
	writeFileSync(
		join(agentDir, "auth.json"),
		JSON.stringify({ dazzi: { type: "oauth", access: "dz_login", refresh: "", expires: Number.MAX_SAFE_INTEGER } }),
	);

async function serve(ids: readonly string[]): Promise<FakeServer> {
	server = await startFakeServer((request) =>
		request.url === "/v1/models" ? { body: { object: "list", data: ids.map(entry) } } : { status: 404 },
	);
	return server;
}

/** The runtime the CLI and the app open: offline, with the Dazzi provider registered from its snapshot. */
async function openRuntime(baseUrl: string): Promise<ModelRuntime> {
	const runtime = await ModelRuntime.create({
		authPath: join(agentDir, "auth.json"),
		modelsPath: join(agentDir, "models.json"),
		allowModelNetwork: false,
	});
	await registerDazziProvider(runtime, { AUTORAG_BASE_URL: baseUrl });
	return runtime;
}

const ids = (runtime: ModelRuntime): string[] => runtime.getModels("dazzi").map((model) => model.id);

describe("refreshDazziCatalog", () => {
	it("reads the server's list into an offline runtime: a model added since the snapshot appears", async () => {
		seedSnapshot(["vendor/main"]);
		signIn();
		const plan = await serve(["vendor/main", "qwen/qwen3.8-flash"]);
		const runtime = await openRuntime(plan.url);
		expect(ids(runtime)).toEqual(["vendor/main"]);

		await refreshDazziCatalog(runtime, agentDir);

		expect(ids(runtime)).toEqual(["vendor/main", "qwen/qwen3.8-flash"]);
		expect(plan.requests).toHaveLength(1);
		expect(plan.requests[0]?.headers.authorization).toBe("Bearer dz_login");
	});

	it("persists the list, so the next process starts from it", async () => {
		seedSnapshot(["vendor/main"]);
		signIn();
		const plan = await serve(["vendor/main", "qwen/qwen3.8-flash"]);
		await refreshDazziCatalog(await openRuntime(plan.url), agentDir);

		expect(ids(await openRuntime(plan.url))).toEqual(["vendor/main", "qwen/qwen3.8-flash"]);
	});

	it("makes no request when signed out", async () => {
		seedSnapshot(["vendor/main"]);
		const plan = await serve(["vendor/main", "qwen/qwen3.8-flash"]);
		const runtime = await openRuntime(plan.url);

		await refreshDazziCatalog(runtime, agentDir);

		expect(plan.requests).toHaveLength(0);
		expect(ids(runtime)).toEqual(["vendor/main"]);
	});

	it("makes no request when stored credentials are switched off", async () => {
		seedSnapshot(["vendor/main"]);
		signIn();
		process.env.AUTORAG_AUTH_MODE = "environment";
		const plan = await serve(["vendor/main", "qwen/qwen3.8-flash"]);

		await refreshDazziCatalog(await openRuntime(plan.url), agentDir);

		expect(plan.requests).toHaveLength(0);
	});

	it("asks once inside the throttle window, and again after it or when forced", async () => {
		seedSnapshot(["vendor/main"]);
		signIn();
		const plan = await serve(["vendor/main"]);
		const runtime = await openRuntime(plan.url);
		let clock = 1_000;
		const throttled = { minIntervalMs: 30_000, now: () => clock };

		await refreshDazziCatalog(runtime, agentDir, throttled);
		clock += 29_000;
		await refreshDazziCatalog(runtime, agentDir, throttled);
		expect(plan.requests).toHaveLength(1);

		await refreshDazziCatalog(runtime, agentDir, { ...throttled, force: true });
		expect(plan.requests).toHaveLength(2);

		clock += 31_000;
		await refreshDazziCatalog(runtime, agentDir, throttled);
		expect(plan.requests).toHaveLength(3);
	});

	it("shares one request between callers that overlap", async () => {
		seedSnapshot(["vendor/main"]);
		signIn();
		const plan = await serve(["vendor/main"]);
		const runtime = await openRuntime(plan.url);

		await Promise.all([1, 2, 3].map(() => refreshDazziCatalog(runtime, agentDir)));

		expect(plan.requests).toHaveLength(1);
	});

	it("keeps the snapshot when the server is down", async () => {
		seedSnapshot(["vendor/main", "vendor/cheap"]);
		signIn();
		const plan = await serve(["vendor/main"]);
		const runtime = await openRuntime(plan.url);
		await server?.close();
		server = undefined;

		await refreshDazziCatalog(runtime, agentDir);

		expect(ids(runtime)).toEqual(["vendor/main", "vendor/cheap"]);
	});

	it("gives up on a server that never answers once the timeout passes", async () => {
		seedSnapshot(["vendor/main"]);
		signIn();
		hanging = createServer(() => undefined);
		await new Promise<void>((resolve) => hanging?.listen(0, "127.0.0.1", resolve));
		const address = hanging.address();
		const port = typeof address === "object" && address !== null ? address.port : 0;
		const runtime = await openRuntime(`http://127.0.0.1:${port}`);

		const started = Date.now();
		await refreshDazziCatalog(runtime, agentDir, { timeoutMs: 100 });

		expect(Date.now() - started).toBeLessThan(3_000);
		expect(ids(runtime)).toEqual(["vendor/main"]);
	});
});
