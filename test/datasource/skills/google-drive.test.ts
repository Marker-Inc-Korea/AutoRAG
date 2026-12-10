import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { EvidenceLedger } from "../../../src/agent/evidence-ledger.ts";
import { parseArgs } from "../../../src/cli/index.ts";
import { buildDatasourceSkills } from "../../../src/datasource/skills/factory.ts";
import { DRIVE_SCOPE, driveAccessToken, saveDriveLogin } from "../../../src/datasource/skills/google-drive/auth.ts";
import { DriveClient } from "../../../src/datasource/skills/google-drive/client.ts";
import { GoogleDriveSkill } from "../../../src/datasource/skills/google-drive/skill.ts";
import { buildAuthUrl } from "../../../src/messaging/gmail/oauth.ts";
import { memorySecretStore } from "../../../src/messaging/gmail/tokens.ts";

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
