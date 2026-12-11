import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
	findPackagedMultiVectorWorkspace,
	MultiVectorMethod,
	normalizeMultiVectorOptions,
} from "../../src/retrieval/multivector.ts";

let root: string;
let method: MultiVectorMethod | undefined;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-multivector-"));
	mkdirSync(join(root, "multivector"));
	writeFileSync(join(root, "multivector", "__init__.py"), "");
	writeFileSync(
		join(root, "multivector", "__main__.py"),
		`import json,sys,time\nfrom pathlib import Path\nfor line in sys.stdin:\n r=json.loads(line)\n with Path('requests.jsonl').open('a') as f: f.write(json.dumps(r)+'\\n')\n if r.get('query')=='slow': time.sleep(.5)\n if r['op']=='search' and r['query']=='fail':\n  out={'error':{'type':'RuntimeError','message':'missing index /real/corpus/index.npz'}}\n elif r['op'] in ['search','search_progressive']:\n  out={'result':{'results':[{'id':'p1','source':'/paper.pdf','content':'','score':.7,'metadata':{'pageStart':2,'pageEnd':2,'mirrorKind':'image'}}]}}\n else: out={'result':{'items':2,'request':r.get('request')}}\n print(json.dumps({'id':r['id'],**out}),flush=True)\n`,
	);
});

afterEach(async () => {
	await method?.close();
	method = undefined;
	rmSync(root, { recursive: true, force: true });
});

function create(extra = {}): MultiVectorMethod {
	method = new MultiVectorMethod({ python: "python3", workspace: root, config: "config.json", ...extra });
	return method;
}

describe("opt-in multi-vector method", () => {
	it("finds the bundled Python module from installed root and nested CLI distributions", () => {
		const bundled = join(root, "package", "scripts", "multivector", "multivector");
		mkdirSync(bundled, { recursive: true });
		writeFileSync(join(bundled, "__main__.py"), "");
		for (const entry of ["dist/index.js", "dist/cli/index.js", "src/retrieval/multivector.ts"]) {
			expect(findPackagedMultiVectorWorkspace(pathToFileURL(join(root, "package", entry)).href)).toBe(
				join(root, "package", "scripts", "multivector"),
			);
		}
		expect(findPackagedMultiVectorWorkspace(pathToFileURL(join(root, "absent", "index.js")).href)).toBeUndefined();
	});

	it("normalizes disabled settings without starting a backend and resolves configured workspace paths", () => {
		expect(normalizeMultiVectorOptions(undefined)).toBe(false);
		expect(normalizeMultiVectorOptions(false)).toBe(false);
		expect(normalizeMultiVectorOptions({ enabled: false })).toBe(false);
		expect(
			normalizeMultiVectorOptions({ python: "python3", workspace: "backend", config: "index.json" }, root),
		).toMatchObject({
			workspace: join(root, "backend"),
			config: join(root, "backend", "index.json"),
			attachImages: false,
		});
	});

	it("rejects malformed opt-in and image settings", () => {
		for (const raw of [
			true,
			{},
			{ python: "python3", workspace: root, config: "x", attachImages: "yes" },
			{ python: "python3", workspace: root, config: "x", timeoutMs: 0 },
			{ python: "python3", workspace: root, config: "x", timeoutMs: 2147483648 },
		]) {
			expect(() => normalizeMultiVectorOptions(raw)).toThrow();
		}
	});

	it("returns original pages and queries only, without indexing during retrieval", async () => {
		const backend = create();
		const result = await backend.retrieve("q", { topK: 2, scope: "/docs" });
		expect(result[0]).toMatchObject({
			source: "/paper.pdf",
			content: "",
			metadata: { pageStart: 2, pageEnd: 2, method: "multivector", mirrorKind: "image" },
		});
		const requests = readFileSync(join(root, "requests.jsonl"), "utf8")
			.trim()
			.split("\n")
			.map((line) => JSON.parse(line));
		expect(requests).toMatchObject([{ op: "search", query: "q", top_k: 2, scope: "/docs" }]);
	});

	it("forwards an explicit index subset and bounded query session without refreshing", async () => {
		const backend = create();
		await backend.retrieve("q", { indexNames: ["visual32", "text"], querySessionId: "query-1" });
		const request = JSON.parse(readFileSync(join(root, "requests.jsonl"), "utf8"));
		expect(request).toMatchObject({ op: "search", index_names: ["visual32", "text"], query_session: "query-1" });
	});

	it("uses progressive search only when configured and no explicit subset overrides it", async () => {
		const backend = create({ progressive: true });
		await backend.retrieve("q", { querySessionId: "progress-1" });
		await backend.retrieve("q", { indexNames: ["visual64"] });
		const requests = readFileSync(join(root, "requests.jsonl"), "utf8")
			.trim()
			.split("\n")
			.map((line) => JSON.parse(line));
		expect(requests).toMatchObject([
			{ op: "search_progressive", query_session: "progress-1" },
			{ op: "search", index_names: ["visual64"] },
		]);
	});

	it("rejects invalid subsets and query sessions before starting the worker", async () => {
		const backend = create();
		for (const indexNames of [
			[],
			[""],
			["text", "text"],
			["x".repeat(257)],
			Array.from({ length: 65 }, (_, i) => `i${i}`),
		])
			await expect(backend.retrieve("q", { indexNames })).rejects.toThrow();
		for (const querySessionId of ["", " ", "x".repeat(129)])
			await expect(backend.retrieve("q", { querySessionId })).rejects.toThrow();
	});

	it("normalizes batch refresh names and rejects conflicting or malformed opt-ins", () => {
		expect(
			normalizeMultiVectorOptions({
				python: "python3",
				workspace: root,
				config: "x",
				refreshIndexes: ["text", "visual32"],
				progressive: true,
			}),
		).toMatchObject({ refreshIndexes: ["text", "visual32"], progressive: true });
		for (const extra of [
			{ refreshIndex: "text", refreshIndexes: ["visual32"] },
			{ refreshIndexes: [] },
			{ refreshIndexes: ["text", "text"] },
			{ progressive: "yes" },
		])
			expect(() =>
				normalizeMultiVectorOptions({ python: "python3", workspace: root, config: "x", ...extra }),
			).toThrow();
	});

	it("sends one explicit batch refresh while retaining legacy single-index requests", async () => {
		const backend = create({ refreshIndexes: ["text", "visual32", "visual64", "visual128"] });
		const result = await backend.refresh(["/docs"], true);
		expect(result).toMatchObject({
			request: { names: ["text", "visual32", "visual64", "visual128"], paths: ["/docs"], force: true },
		});
	});

	it("refreshes only an explicitly named native backend index", async () => {
		const backend = create({ refreshIndex: "local-pages" });
		const result = await backend.refresh(["/docs"], true);
		expect(result).toMatchObject({ items: 2, request: { name: "local-pages", paths: ["/docs"], force: true } });
	});

	it("requires explicit refresh opt-in and preserves underlying backend errors", async () => {
		const backend = create();
		await expect(backend.refresh(["/docs"], false)).rejects.toThrow();
		await expect(backend.retrieve("fail", {})).rejects.toThrow("/real/corpus/index.npz");
	});
	it("aborts an owned request and starts a fresh worker for the next query", async () => {
		const backend = create();
		const controller = new AbortController();
		const pending = backend.retrieve("slow", { signal: controller.signal });
		const assertion = expect(pending).rejects.toThrow("cancel this query");
		setTimeout(() => controller.abort(new Error("cancel this query")), 40);
		await assertion;
		await expect(backend.retrieve("q")).resolves.toHaveLength(1);
	});

	it("reports the timeout and leaves later requests able to start another worker", async () => {
		const backend = create({ timeoutMs: 250 });
		await expect(backend.retrieve("slow")).rejects.toThrow("timed out after 250ms");
		await expect(backend.retrieve("q")).resolves.toHaveLength(1);
	});

	it("lets a completed CLI process exit while its local worker is idle", async () => {
		const moduleURL = pathToFileURL(join(process.cwd(), "src/retrieval/multivector.ts")).href;
		const script = `import {MultiVectorMethod} from ${JSON.stringify(moduleURL)};const method=new MultiVectorMethod(${JSON.stringify({ python: "python3", workspace: root, config: "config.json" })});await method.retrieve("q");`;
		const code = await new Promise<number | null>((resolve, reject) => {
			const child = spawn(process.execPath, ["--input-type=module", "-e", script], {
				stdio: "pipe",
				timeout: 3000,
			});
			let stderr = "";
			child.stderr.on("data", (data) => {
				stderr += data;
			});
			child.once("error", reject);
			child.once("close", (exitCode, signal) =>
				signal === null ? resolve(exitCode) : reject(new Error(`${signal}: ${stderr}`)),
			);
		});
		expect(code).toBe(0);
	});
	it("reaps every SIGTERM-resistant worker after timeout and abort, including after a retry", async () => {
		if (process.platform === "win32") return;
		const script = `import json,sys,time,signal,os
from pathlib import Path
signal.signal(signal.SIGTERM,signal.SIG_IGN)
with Path('pids.jsonl').open('a') as f: f.write(json.dumps(os.getpid())+'\\n')
for line in sys.stdin:
 r=json.loads(line)
 if r.get('query')=='resist':
  Path('ready').touch()
  time.sleep(30)
 print(json.dumps({'id':r['id'],'result':{'results':[]}}),flush=True)
`;
		writeFileSync(join(root, "multivector", "__main__.py"), script);
		const backend = create({ timeoutMs: 250 });
		await expect(backend.retrieve("resist")).rejects.toThrow("timed out");
		const controller = new AbortController();
		const pending = backend.retrieve("resist", { signal: controller.signal });
		const assertion = expect(pending).rejects.toThrow("cancel resistant worker");
		await new Promise((resolve) => setTimeout(resolve, 100));
		controller.abort(new Error("cancel resistant worker"));
		await assertion;
		await expect(backend.retrieve("q")).resolves.toEqual([]);
		await backend.close();
		const pids = readFileSync(join(root, "pids.jsonl"), "utf8").trim().split("\n").map(Number);
		expect(pids).toHaveLength(3);
		for (const pid of pids) expect(() => process.kill(pid, 0)).toThrow();
	}, 10000);
});
