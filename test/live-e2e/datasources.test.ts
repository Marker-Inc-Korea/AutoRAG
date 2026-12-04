import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
	buildDatasourceMatrix,
	parseDatasourceSelection,
	runDatasourceMatrix,
	sanitizeDiagnostic,
	validateNativeIdentity,
} from "../../scripts/live-e2e/datasources.mjs";

const roots: string[] = [];
const fixtureRoot = (): string => {
	const root = mkdtempSync(join(tmpdir(), "autorag-live-datasource-test-"));
	roots.push(root);
	mkdirSync(join(root, "corpus"));
	writeFileSync(join(root, "corpus", "sample.txt"), "native fixture");
	return root;
};

afterEach(() => {
	for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true });
});

describe("live-e2e datasource matrix", () => {
	it("registers an existing lazykatok manual-QA harness", () => {
		const lazykatok = buildDatasourceMatrix().find((lane) => lane.name === "lazykatok");
		expect(lazykatok?.command).toBeDefined();
		expect(existsSync(lazykatok?.command ?? "")).toBe(true);
	});

	it("registers a self-contained macOS imessage lane with canonical /imessage/<instance>/chunks/<chunk> identity", async () => {
		const imessage = buildDatasourceMatrix().find((lane) => lane.name === "imessage");
		expect(imessage).toMatchObject({ kind: "native", binary: "bun" });
		expect(existsSync(imessage?.command ?? "")).toBe(true);
		expect(validateNativeIdentity("/imessage/default/chunks/imsg-1", "imessage")).toBe(true);
		expect(validateNativeIdentity("/imessage/default/imsg-1", "imessage")).toBe(false);

		const pass = await runDatasourceMatrix({
			root: fixtureRoot(),
			selection: ["imessage"],
			which: () => true,
			configured: () => true,
			run: async () => ({
				ok: true,
				stdout: "IMESSAGE_LIVE_QA_PASS source=/imessage/default/chunks/imsg-1",
				stderr: "",
				code: 0,
			}),
		});
		expect(pass.lanes[0]).toMatchObject({ name: "imessage", status: "PASS" });
	});

	it("registers a self-contained obsidian lane that runs on MinSync alone and no longer registers qmd", () => {
		const lanes = buildDatasourceMatrix();
		expect(lanes.find((lane) => lane.name === "obsidian")).toMatchObject({ kind: "native", binary: "minsync" });
		expect(existsSync(lanes.find((lane) => lane.name === "obsidian")?.command ?? "")).toBe(true);
		expect(lanes.some((lane) => lane.name === "qmd")).toBe(false);
	});

	it("passes the obsidian lane on a note identity without any pre-existing native store", async () => {
		const result = await runDatasourceMatrix({
			root: fixtureRoot(),
			selection: ["obsidian"],
			which: (binary: string) => binary === "minsync",
			run: async () => ({ ok: true, stdout: "PASS  x — /obsidian/vault/Projects/Budget.md", stderr: "", code: 0 }),
		});
		expect(result.lanes[0]).toMatchObject({ name: "obsidian", status: "PASS" });
	});

	it("fails the obsidian lane when the harness reports no note identity", async () => {
		const result = await runDatasourceMatrix({
			root: fixtureRoot(),
			selection: ["obsidian"],
			which: () => true,
			run: async () => ({ ok: true, stdout: "PASS  x — /obsidian/vault/chunks/abc", stderr: "", code: 0 }),
		});
		expect(result.lanes[0]).toMatchObject({ name: "obsidian", status: "FAIL" });
	});

	it("skips the obsidian lane, never passes it, when minsync is not installed", async () => {
		const result = await runDatasourceMatrix({ root: fixtureRoot(), selection: ["obsidian"], which: () => false });
		expect(result.lanes[0]).toMatchObject({ name: "obsidian", status: "SKIP", reason: "minsync-not-installed" });
	});

	it("rejects a successful native command without a lane-native identity", async () => {
		const result = await runDatasourceMatrix({
			root: fixtureRoot(),
			selection: ["lazykatok"],
			which: () => true,
			configured: () => true,
			run: async () => ({ ok: true, stdout: "should not be reached", stderr: "", code: 0 }),
		});
		expect(result.lanes[0]).toMatchObject({ name: "lazykatok", status: "FAIL" });
		expect(result.lanes[0]?.reason).toContain("native identity");
	});

	it("accepts a canonical /kakao/<instance>/chunks/<chunk> identity from the live harness", async () => {
		const result = await runDatasourceMatrix({
			root: fixtureRoot(),
			selection: ["lazykatok"],
			which: () => true,
			configured: () => true,
			run: async () => ({
				ok: true,
				stdout: "LAZYKATOK_LIVE_QA_PASS source=/kakao/default/chunks/chunk-001",
				stderr: "",
				code: 0,
			}),
		});
		expect(result.lanes[0]).toMatchObject({ name: "lazykatok", status: "PASS" });
		expect(result.lanes[0]?.evidence?.nativeIdentity).toBe(true);
	});

	it("passes the selected root as the native harness working directory", async () => {
		const root = fixtureRoot();
		let observedCwd = "";
		await runDatasourceMatrix({
			root,
			selection: ["lazykatok"],
			which: () => true,
			configured: () => true,
			run: async (_command, _args, cwd) => {
				observedCwd = cwd;
				return { ok: false, stdout: "", stderr: "fixture failed", code: 1 };
			},
		});
		expect(observedCwd).toBe(root);
	});

	it("skips unavailable optional lanes without converting them to pass or throwing", async () => {
		const result = await runDatasourceMatrix({
			root: "/tmp/live-e2e-root",
			selection: ["missing-native"],
			which: () => false,
		});
		expect(result.lanes).toEqual([expect.objectContaining({ name: "missing-native", status: "SKIP" })]);
		expect(result.lanes[0]?.status).not.toBe("PASS");
	});

	it("reports an available native lane failure as FAIL", async () => {
		const result = await runDatasourceMatrix({
			root: "/tmp/live-e2e-root",
			selection: ["lazykatok"],
			which: () => true,
			configured: () => true,
			run: async () => ({ ok: false, stderr: "fixture failed", stdout: "", code: 1 }),
		});
		expect(result.lanes[0]).toMatchObject({ name: "lazykatok", status: "FAIL" });
	});

	it("accepts canonical lazykatok slash identities and rejects retired scheme plus fake filesystem paths", () => {
		expect(validateNativeIdentity("/kakao/default/chunks/chunk-001", "lazykatok")).toBe(true);
		expect(validateNativeIdentity("kakao:chat/sender/chunk", "lazykatok")).toBe(false);
		expect(validateNativeIdentity("/autorag/fake/chunks/1", "lazykatok")).toBe(false);
		expect(validateNativeIdentity("/kakao/default/chunk-001", "lazykatok")).toBe(false);
	});

	it("registers an opt-in cloud-mount lane whose harness exists", () => {
		const lane = buildDatasourceMatrix().find((candidate) => candidate.name === "cloud-mount");
		expect(lane).toMatchObject({ kind: "native" });
		expect(existsSync(lane?.command ?? "")).toBe(true);
	});

	it("skips the cloud-mount lane unless its platform opt-in is set", async () => {
		const previousDirs = process.env.AUTORAG_E2E_CLOUD_DIRS;
		const previousSynthetic = process.env.AUTORAG_E2E_CLOUD_SYNTHETIC;
		delete process.env.AUTORAG_E2E_CLOUD_DIRS;
		delete process.env.AUTORAG_E2E_CLOUD_SYNTHETIC;
		try {
			const result = await runDatasourceMatrix({
				root: fixtureRoot(),
				selection: ["cloud-mount"],
				which: () => true,
			});
			expect(result.lanes[0]).toMatchObject({
				name: "cloud-mount",
				status: "SKIP",
				reason: "cloud-mount-native-store-not-configured",
			});
		} finally {
			if (previousDirs !== undefined) process.env.AUTORAG_E2E_CLOUD_DIRS = previousDirs;
			if (previousSynthetic !== undefined) process.env.AUTORAG_E2E_CLOUD_SYNTHETIC = previousSynthetic;
		}
	});

	it("passes the cloud-mount lane on an absolute source under its fixture folder, storing it sanitized", async () => {
		const source = "/Users/demo/Library/CloudStorage/GoogleDrive-demo/My Drive/autorag-e2e-ab12cd34/notes-a.txt";
		const result = await runDatasourceMatrix({
			root: fixtureRoot(),
			selection: ["cloud-mount"],
			which: () => true,
			configured: () => true,
			run: async () => ({ ok: true, stdout: `CLOUD_MOUNT_LIVE_QA source=${source}\n`, stderr: "", code: 0 }),
		});
		expect(result.lanes[0]).toMatchObject({ name: "cloud-mount", status: "PASS" });
		// The OS-absolute identity is verified against the raw output but redacted from stored evidence.
		expect(result.lanes[0]?.evidence?.output).not.toContain("/Users/demo");
	});
	it("redacts secrets and separates the core summary from datasource lanes", async () => {
		const diagnostic = sanitizeDiagnostic(
			`failed ${["tok", "en"].join("")}=${["super", "secret"].join("-")} ${["pass", "word"].join("")}=${["hunter", "2"].join("")} at ${["/", "Users", "me", "private"].join("/")}`,
		);
		expect(diagnostic).not.toContain("super-secret");
		expect(diagnostic).not.toContain("hunter2");
		const matrix = await runDatasourceMatrix({ root: fixtureRoot(), selection: ["local"], which: () => true });
		expect(matrix.summary).toMatchObject({ pass: 1, skip: 0, fail: 0 });
		expect(parseDatasourceSelection("local,configured")).toContain("local");
		expect(buildDatasourceMatrix().some((lane) => lane.name === "local")).toBe(true);
	});

	it("defaults to every lane (local + all native datasources) without E2E_DATASOURCES", () => {
		const previous = process.env.E2E_DATASOURCES;
		delete process.env.E2E_DATASOURCES;
		try {
			expect(parseDatasourceSelection()).toEqual(["local", "configured"]);
		} finally {
			if (previous !== undefined) process.env.E2E_DATASOURCES = previous;
		}
	});
});
