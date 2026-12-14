import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import * as XLSX from "xlsx";
import { AutoRAGAgent } from "../../../src/agent/agent.ts";
import { deriveResultsFromAnswer } from "../../../src/agent/answer-citations.ts";
import { CitationNumbers } from "../../../src/agent/citation-numbers.ts";
import { EvidenceLedger } from "../../../src/agent/evidence-ledger.ts";
import { recordStructuredResultsSession } from "../../../src/agent/search-documents.ts";
import { runConnect } from "../../../src/cli/commands/connect.ts";
import { runEvidence } from "../../../src/cli/commands/evidence.ts";
import { runRefresh } from "../../../src/cli/commands/refresh.ts";
import { buildAgentOptions, resolveConfig } from "../../../src/cli/config.ts";
import { parseArgs } from "../../../src/cli/index.ts";
import { buildDatasourceSkills } from "../../../src/datasource/skills/factory.ts";
import { DRIVE_SCOPE, driveAccessToken, saveDriveLogin } from "../../../src/datasource/skills/google-drive/auth.ts";
import { DriveClient } from "../../../src/datasource/skills/google-drive/client.ts";
import { createDriveEvidenceChecker } from "../../../src/datasource/skills/google-drive/evidence.ts";
import { GoogleDriveSkill } from "../../../src/datasource/skills/google-drive/skill.ts";
import { RetrievalMemory } from "../../../src/memory/memory.ts";
import { buildAuthUrl } from "../../../src/messaging/gmail/oauth.ts";
import * as keychain from "../../../src/messaging/gmail/secret-store.ts";
import { memorySecretStore } from "../../../src/messaging/gmail/tokens.ts";
import { createDocxFixture, createPptxFixture } from "../../fixtures/document-formats.ts";
import { createMinimalPdfBuffer } from "../../fixtures/minimal-pdf.ts";

const folder = "Folder_12";
const docMime = "application/vnd.google-apps.document";
const folderMime = "application/vnd.google-apps.folder";
function doc(id: string, name: string, version = "1") {
	return {
		id,
		name,
		version,
		mimeType: docMime,
		parents: [folder],
		trashed: false,
		modifiedTime: "2026-12-10T01:02:03.000Z",
	};
}
function fixture(workspaceRoot: string) {
	const state = {
		files: [doc("docA", "Refund policy"), doc("docB", "Warranty")],
		markdown: new Map([
			["docA", "Refunds within seven days."],
			["docB", "Coverage lasts one year."],
		]),
		exportFailure: "",
		exportStatus: 429,
		editedDuringExport: "",
		incomplete: false,
		denied: false,
	};
	const calls: URL[] = [];
	const request: typeof fetch = async (input, init) => {
		const url = new URL(String(input));
		calls.push(url);
		expect(url.origin).toBe("https://www.googleapis.com");
		expect(new Headers(init?.headers).get("Authorization")).toBe("Bearer test-access");
		const [id, operation] = url.pathname.slice("/drive/v3/files".length + 1).split("/");
		if (state.denied) return new Response(null, { status: 403 });
		if (id === folder || id === "root") return Response.json({ id: folder, mimeType: folderMime, trashed: false });
		if (!id) {
			expect(url.searchParams.get("q")).toBe(`'${folder}' in parents and trashed = false`);
			return Response.json(
				url.searchParams.has("pageToken")
					? { files: state.files.slice(1), incompleteSearch: state.incomplete }
					: { files: state.files.slice(0, 1), nextPageToken: "next", incompleteSearch: false },
			);
		}
		if (operation === "export") {
			expect(url.searchParams.get("mimeType")).toBe("text/markdown");
			if (state.exportFailure === id) return new Response(null, { status: state.exportStatus });
			if (id === state.editedDuringExport) {
				const file = state.files.find((file) => file.id === id)!;
				file.version = String(Number(file.version) + 1);
			}
			return new Response(state.markdown.get(id));
		}
		const file = state.files.find((file) => file.id === id);
		return file ? Response.json(file) : new Response(null, { status: 404 });
	};
	const client = new DriveClient(folder, async () => "test-access", request);
	const skill = () => new GoogleDriveSkill({ folderId: folder, client, workspaceRoot });
	return {
		request,
		state,
		client,
		skill,
		calls,
		exports: () =>
			calls.filter((call) => call.pathname.endsWith("/export")).map((call) => call.pathname.split("/").at(-2)),
	};
}

let root: string;
beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-drive-"));
});
afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

describe("Google Drive", () => {
	it("loads the folder through the trusted factory and parses desktop login flags", () => {
		const { skills } = buildDatasourceSkills(
			{ team: { type: "google-drive", connector: { folderId: folder } } },
			root,
		);
		expect(skills[0]?.describe()).toMatchObject({ name: "team", type: "google-drive", instanceId: folder });
		expect(parseArgs(["connect", "google-drive", "--folder", folder, "--client-json", "client.json"])).toMatchObject({
			positionals: ["connect", "google-drive"],
			flags: { folder, "client-json": "client.json" },
		});
	});

	it("lists all pages, reuses indexed revisions across restarts, and removes departed documents", async () => {
		const f = fixture(root);
		const skill = f.skill();
		expect(await skill.index()).toMatchObject({ ok: true, chunkCount: 2 });
		expect(f.exports()).toEqual(["docA", "docB"]);
		f.calls.length = 0;
		const next = f.skill();
		expect(await next.index()).toMatchObject({ ok: true, chunkCount: 2 });
		expect(f.exports()).toEqual([]);
		const hits = await next.retrievalMethods()[0]!.retrieve("refunds", { scope: `/google-drive/${folder}`, topK: 1 });
		expect(hits[0]?.source).toBe(`/google-drive/${folder}/google-docs/docA/versions/1/chunks/docA`);
		expect(await next.retrievalMethods()[0]!.retrieve("refunds", { scope: "/google-drive/other" })).toEqual([]);
		const ledger = new EvidenceLedger();
		const [id] = ledger.registerResults("search", "refunds", hits);
		expect(ledger.lookup(id!, { allowLocalFiles: false })[0]).toMatchObject({
			source: hits[0]!.source,
			content: hits[0]!.content,
		});
		expect((await next.grep("seven"))[0]?.source).toBe(hits[0]?.source);
		f.state.files = [doc("docA", "Refund policy", "2"), doc("docC", "Replacement")];
		f.state.markdown.set("docA", "Refunds within fourteen days.");
		expect(await next.index()).toMatchObject({ ok: true, chunkCount: 2 });
		expect(f.exports()).toEqual(["docA", "docC"]);
		expect(await next.grep("seven|Coverage")).toEqual([]);
		const latest = (await next.retrievalMethods()[0]!.retrieve("fourteen", {}))[0];
		expect(latest?.source).toContain("/versions/2/");
		expect(latest?.id).not.toBe(hits[0]?.id);
	});

	it("keeps the last complete index on failed exports and incomplete listings", async () => {
		const f = fixture(root);
		const skill = f.skill();
		await skill.index();
		f.state.files = [doc("docA", "Refund policy", "2"), doc("docC", "Replacement")];
		f.state.markdown.set("docA", "fourteen days");
		f.state.exportFailure = "docC";
		expect(await skill.index()).toMatchObject({ ok: false, code: "datasource-rate-limited" });
		expect(await f.skill().grep("seven")).toHaveLength(1);
		f.state.incomplete = true;
		expect(await skill.index()).toMatchObject({ ok: false, code: "datasource-index-failed" });
		expect(await f.skill().grep("Coverage")).toHaveLength(1);
		f.state.incomplete = false;
		f.state.exportFailure = "";
		expect(await skill.index()).toMatchObject({ ok: true });
		expect(await skill.grep("fourteen")).toHaveLength(1);
		f.state.denied = true;
		expect(await skill.index()).toMatchObject({
			ok: true,
			chunkCount: 0,
			diagnostics: expect.arrayContaining([expect.objectContaining({ severity: "warning" })]),
		});
		expect(await f.skill().grep("fourteen")).toEqual([]);
	});

	it.each(["edited", "forbidden"] as const)("updates the rest of the folder when one export is %s", async (fault) => {
		const f = fixture(root);
		const skill = f.skill();
		await skill.index();
		f.state.files = [doc("docA", "Policy", "2"), doc("docB", "Warranty", "2")];
		f.state.markdown.set("docB", "New coverage for parts");
		if (fault === "edited") f.state.editedDuringExport = "docA";
		else {
			f.state.exportFailure = "docA";
			f.state.exportStatus = 403;
		}
		const partial = await skill.index();
		expect(partial).toMatchObject({ ok: true, diagnostics: [{ severity: "warning" }] });
		expect(await skill.grep("New coverage")).toHaveLength(1);
		const cached = await f.skill().grep("seven days");
		if (fault === "edited") expect(cached[0]?.source).toContain("/versions/1/");
		else expect(cached).toEqual([]);
		f.state.editedDuringExport = "";
		f.state.exportFailure = "";
		f.state.markdown.set("docA", "Refunds within fourteen days.");
		expect(await skill.index()).toMatchObject({ ok: true, chunkCount: 2 });
		expect(await skill.grep("fourteen days")).toHaveLength(1);
		expect(await skill.grep("seven days")).toEqual([]);
	});

	it("compares a split chunk across a version change with Markdown blank lines", async () => {
		const f = fixture(root);
		const original = `first paragraph\n\n\nsecond paragraph\n\n${"x".repeat(2100)}`;
		f.state.markdown.set("docA", original);
		const skill = f.skill();
		await skill.index();
		const hit = (await skill.retrievalMethods()[0]!.retrieve("first paragraph", { topK: 1 }))[0]!;
		f.state.files[0] = doc("docA", "Renamed", "2");
		const verify = createDriveEvidenceChecker([skill.describe()], () => f.client);
		expect((await verify(hit.source, hit.content))?.status).toBe("quote-present");
		expect((await verify(hit.source, "a removed paragraph"))?.status).toBe("quote-changed");
	});

	it("checks only cited versions, shares requests, and distinguishes edits elsewhere", async () => {
		const f = fixture(root);
		const source = `/google-drive/${folder}/google-docs/docA/versions/1/chunks/docA`;
		const check = () => createDriveEvidenceChecker([f.skill().describe()], () => f.client);
		const old = check();
		expect((await old(source, "seven days"))?.status).toBe("current");
		await old(source, "another excerpt");
		expect(f.calls).toHaveLength(1);
		f.state.files = [doc("docA", "Refund policy", "2")];
		f.state.markdown.set("docA", "Refunds within fourteen days.");
		const updated = check();
		expect(await updated(source, "seven days")).toMatchObject({
			status: "quote-changed",
			citedVersion: "1",
			currentVersion: "2",
		});
		expect((await updated(source, "Refunds within"))?.status).toBe("quote-present");
		expect(f.exports()).toEqual(["docA"]);
		f.state.files[0]!.parents = ["other"];
		expect((await check()(source, "old"))?.status).toBe("unavailable");
		expect(f.exports()).toHaveLength(1);
		expect(await check()("/local/notes.md")).toBeUndefined();
	});

	it.each([folder, undefined])(
		"connects via desktop JSON (%s), refreshes, selects a document, and checks a saved citation",
		async (requestedFolder) => {
			const f = fixture(root);
			const clientJson = join(root, "client.json");
			const configPath = join(root, "config.json");
			const memoryPath = join(root, "memory.json");
			writeFileSync(
				clientJson,
				JSON.stringify({ installed: { client_id: "test-client", client_secret: "test-client-secret" } }),
			);
			writeFileSync(
				configPath,
				JSON.stringify({
					workspacePath: root,
					searchPaths: [],
					memoryPath,
					lightfind: false,
					minSync: { autoInstall: false },
				}),
			);
			const store = memorySecretStore();
			const secretSpy = vi.spyOn(keychain, "osSecretStore").mockReturnValue(store);
			const callbackFetch = globalThis.fetch;
			const requests = vi.spyOn(globalThis, "fetch").mockImplementation(async (url, init) => {
				if (String(url) === "https://oauth2.googleapis.com/token")
					return Response.json({
						access_token: "test-access",
						refresh_token: "test-refresh",
						expires_in: 3600,
						scope: DRIVE_SCOPE,
					});
				return f.request(url, init);
			});
			const stdout: string[] = [];
			const stderr: string[] = [];
			const flags = { config: configPath };
			const ctx = {
				positionals: ["google-drive"],
				flags,
				json: true,
				debug: false,
				cwd: root,
				stdout: (line: string) => {
					stdout.push(line);
				},
				stderr: (line: string) => {
					stderr.push(line);
				},
			};
			try {
				let callback: Promise<Response> | undefined;
				const login = await runConnect({
					...ctx,
					flags: {
						...flags,
						...(requestedFolder ? { folder: requestedFolder } : {}),
						"client-json": clientJson,
						"no-browser": true,
					},
					stderr: (line) => {
						const address = line.split("\n").at(-1);
						if (!address?.startsWith("https://accounts.google.com/")) {
							stderr.push(line);
							return;
						}
						const auth = new URL(address);
						expect(auth.searchParams.get("scope")).toBe(DRIVE_SCOPE);
						const target = new URL(auth.searchParams.get("redirect_uri")!);
						target.searchParams.set("state", auth.searchParams.get("state")!);
						target.searchParams.set("code", "local-test-code");
						callback = callbackFetch(target);
					},
				});
				expect(login, stderr.join("\n")).toBe(0);
				expect(f.calls.some((url) => url.pathname.endsWith(`/${requestedFolder ?? "root"}`))).toBe(true);
				expect((await callback)?.status).toBe(200);
				const saved = JSON.parse(readFileSync(configPath, "utf8"));
				expect(saved.datasources).toEqual({ "google-drive": { enabled: true, connector: { folderId: folder } } });
				expect(JSON.stringify(saved)).not.toContain("test-refresh");
				expect(await runRefresh({ ...ctx, positionals: [], flags: { ...flags, method: "datasources" } })).toBe(0);
				expect(JSON.parse(stdout.at(-1)!).datasources[0]).toMatchObject({ ok: true });
				expect(f.exports()).toEqual(["docA", "docB"]);
				const agent = new AutoRAGAgent(buildAgentOptions(resolveConfig({ flags, cwd: root })));
				const broad = await agent.searchSingleDatasourceDocuments("google-drive", "refund", {
					filters: { view: ["catalog"] },
					topK: 2,
				});
				expect(broad.results).toHaveLength(2);
				const catalogRow = JSON.parse(broad.results[0]!.content);
				expect(catalogRow).toMatchObject({ id: "docA", title: "Refund policy", mimeType: docMime });
				const focused = await agent.searchSingleDatasourceDocuments("google-drive", "seven", {
					scope: catalogRow.scope,
					topK: 1,
				});
				expect(focused.results[0]?.metadata.driveFileId).toBe("docA");
				expect(
					(await agent.searchAllDocuments("refunds")).results.some(
						(row) => row.source === focused.results[0]!.source,
					),
				).toBe(true);
				const ledger = new EvidenceLedger();
				const [id] = ledger.registerResults("search", "refunds", focused.results);
				const { details } = deriveResultsFromAnswer(`Seven days [${id}]`, ledger, {
					allowLocalFiles: false,
					numbers: new CitationNumbers(),
				});
				recordStructuredResultsSession(
					"drive-session",
					"refunds",
					details,
					new RetrievalMemory({ storagePath: memoryPath }),
				);
				f.state.files[0] = doc("docA", "Refund policy", "2");
				f.state.markdown.set("docA", "Refunds within fourteen days.");
				expect(await runEvidence({ ...ctx, positionals: ["drive-session"] })).toBe(0);
				const chunk = JSON.parse(stdout.at(-1)!).results[0].chunks[0];
				expect(chunk.drive).toMatchObject({ status: "quote-changed", citedVersion: "1", currentVersion: "2" });
				expect(chunk.content).toContain("seven days");
				expect(chunk.drive.currentExcerpt).toContain("fourteen days");
			} finally {
				requests.mockRestore();
				secretSpy.mockRestore();
			}
		},
	);

	it("retries one unauthorized request and caches a refreshed desktop credential", async () => {
		const store = memorySecretStore();
		const client = { clientId: "client-id", clientSecret: "client-secret" };
		const auth = new URL(
			buildAuthUrl({
				client,
				scopes: [DRIVE_SCOPE],
				redirectUri: "http://127.0.0.1/callback",
				state: "test",
				challenge: "test",
			}),
		);
		expect(auth.searchParams.get("scope")).toBe(DRIVE_SCOPE);
		await saveDriveLogin(
			folder,
			client,
			{ refreshToken: "refresh", accessToken: "expired", expiresAt: 0, scopes: [DRIVE_SCOPE] },
			store,
		);
		const exchange = vi.fn<typeof fetch>(async (_url, init) => {
			expect(new URLSearchParams(String(init?.body)).get("refresh_token")).toBe("refresh");
			return Response.json({ access_token: "new-token", expires_in: 3600 });
		});
		const token = driveAccessToken(folder, store, exchange);
		await Promise.all([token(), token()]);
		expect(exchange).toHaveBeenCalledTimes(1);
		const request = vi
			.fn<typeof fetch>()
			.mockResolvedValueOnce(new Response(null, { status: 401 }))
			.mockResolvedValueOnce(Response.json(doc("docA", "Policy")));
		expect((await new DriveClient(folder, token, request).metadata("docA")).version).toBe("1");
		expect(exchange).toHaveBeenCalledTimes(2);
		expect(request).toHaveBeenCalledTimes(2);
	});
});

it("crawls nested shared-drive folders, parses Workspace and uploaded Office/PDF files and rechecks moved sources", async () => {
	const sheetMime = "application/vnd.google-apps.spreadsheet";
	const slideMime = "application/vnd.google-apps.presentation";
	const xlsx = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";
	const pptx = "application/vnd.openxmlformats-officedocument.presentationml.presentation";
	const docx = "application/vnd.openxmlformats-officedocument.wordprocessingml.document";
	const parent = (id: string, parentId: string, mimeType: string) => ({
		...doc(id, id),
		parents: [parentId],
		mimeType,
	});
	const entries = [
		parent("Nested", folder, folderMime),
		parent("More", "Nested", folderMime),
		parent("Budget", "Nested", sheetMime),
		parent("Deck", "More", slideMime),
		parent("Contract", "More", docx),
		parent("Report", "Nested", "application/pdf"),
		parent("UploadedBudget", "More", xlsx),
		parent("UploadedDeck", "Nested", pptx),
		parent("Movie", "More", "video/mp4"),
	];
	const book = (marker: string) => {
		const wb = XLSX.utils.book_new();
		XLSX.utils.book_append_sheet(wb, XLSX.utils.aoa_to_sheet([["first tab"]]), "Summary");
		XLSX.utils.book_append_sheet(wb, XLSX.utils.aoa_to_sheet([[marker]]), "Detail");
		return XLSX.write(wb, { type: "buffer", bookType: "xlsx" }) as Buffer;
	};
	const bytes = new Map<string, Buffer>([
		["Budget", book("SecondTabMarker")],
		["Deck", await createPptxFixture("NativeSlideMarker")],
		["Contract", await createDocxFixture("UploadedWordMarker")],
		["Report", createMinimalPdfBuffer("UploadedPDFMarker")],
		["UploadedBudget", book("UploadedSheetMarker")],
		["UploadedDeck", await createPptxFixture("UploadedSlideMarker")],
	]);
	const transfers: string[] = [];
	let denied = "";
	const request: typeof fetch = async (input) => {
		const url = new URL(String(input));
		const [id, action] = url.pathname.slice("/drive/v3/files".length + 1).split("/");
		if (id === folder) return Response.json({ id: folder, mimeType: folderMime, trashed: false, driveId: "Shared" });
		if (!id) {
			expect(url.searchParams.get("driveId")).toBe("Shared");
			expect(url.searchParams.get("corpora")).toBe("drive");
			expect(url.searchParams.get("includeItemsFromAllDrives")).toBe("true");
			const q = url.searchParams.get("q")!;
			const parentId = q.match(/^'([\w-]+)' in parents/)![1]!;
			if (parentId === denied) return new Response(null, { status: 403 });
			return Response.json({ files: entries.filter((row) => row.parents.includes(parentId)) });
		}
		if (action === "export" || url.searchParams.get("alt") === "media") {
			transfers.push(id);
			if (id === "Deck" || id === "Budget") {
				expect(action).toBe("export");
				expect(url.searchParams.get("mimeType")).toBe(id === "Deck" ? pptx : xlsx);
			} else {
				expect(url.searchParams.get("alt")).toBe("media");
				expect(url.searchParams.get("supportsAllDrives")).toBe("true");
			}
			return new Response(new Uint8Array(bytes.get(id)!));
		}
		const entry = entries.find((row) => row.id === id);
		return entry ? Response.json(entry) : new Response(null, { status: 404 });
	};
	const client = new DriveClient(folder, async () => "test", request);
	const skill = new GoogleDriveSkill({ folderId: folder, client, workspaceRoot: root });
	const idx = await skill.index();
	expect(idx, JSON.stringify(idx)).toMatchObject({ ok: true, chunkCount: 7 });
	expect(transfers.sort()).toEqual([...bytes.keys()].sort());
	for (const marker of [
		"SecondTabMarker",
		"NativeSlideMarker",
		"UploadedWordMarker",
		"UploadedPDFMarker",
		"UploadedSheetMarker",
		"UploadedSlideMarker",
		"Movie",
	])
		expect(await skill.grep(marker)).toHaveLength(1);
	const catalog = await skill.retrievalMethods()[0]!.retrieve("Budget", { filters: { view: ["catalog"] }, topK: 10 });
	expect(catalog.find((row) => row.metadata.driveFileId === "Movie")?.metadata.driveContent).toBe("name");
	expect(catalog.find((row) => row.metadata.driveFileId === "Budget")?.metadata.driveContent).toBe("body");
	expect(catalog.map((row) => JSON.parse(row.content))).toEqual(
		expect.arrayContaining([
			expect.objectContaining({ id: "Budget", mimeType: sheetMime }),
			expect.objectContaining({ id: "Report", mimeType: "application/pdf" }),
			expect.objectContaining({ id: "Movie", mimeType: "video/mp4" }),
		]),
	);
	transfers.length = 0;
	await skill.index();
	expect(transfers).toEqual([]);
	const source = (await skill.grep("SecondTabMarker"))[0]!.source;
	const check = () => createDriveEvidenceChecker([skill.describe()], () => client);
	expect((await check()(source, "SecondTabMarker"))?.status).toBe("current");
	entries.find((row) => row.id === "Budget")!.version = "2";
	bytes.set("Budget", book("UpdatedTabMarker"));
	expect(await check()(source, "SecondTabMarker")).toMatchObject({
		status: "quote-changed",
		currentExcerpt: expect.stringContaining("UpdatedTabMarker"),
	});
	const moved = entries.find((row) => row.id === "Nested")!;
	moved.parents = ["Elsewhere"];
	expect((await check()(source, "SecondTabMarker"))?.status).toBe("unavailable");
	await skill.index();
	expect(await skill.grep("SecondTabMarker")).toEqual([]);
	moved.parents = [folder];
	await skill.index();
	denied = "More";
	expect(await skill.index()).toMatchObject({ ok: true, diagnostics: [{ severity: "warning" }] });
	expect(await skill.grep("UploadedWordMarker")).toEqual([]);
	expect(await skill.grep("UpdatedTabMarker")).toHaveLength(1);
	denied = "";
	entries.find((row) => row.id === "Contract")!.version = "2";
	bytes.set("Contract", Buffer.from("broken Office file"));
	const invalid = await skill.index();
	expect(invalid).toMatchObject({ ok: true, diagnostics: [{ severity: "warning" }] });
	expect(await skill.grep("UploadedWordMarker")).toEqual([]);
	const byName = await skill.retrievalMethods()[0]!.retrieve("Contract", { filters: { view: ["catalog"] }, topK: 1 });
	expect(byName[0]?.metadata).toMatchObject({ driveFileId: "Contract", driveContent: "name" });
});
