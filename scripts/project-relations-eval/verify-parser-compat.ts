import assert from "node:assert/strict";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import type { ProjectRetrieval } from "../../src/project-relations/ports.ts";
import { createRelationsRepository } from "../../src/project-relations/repository.ts";
import type { Project, Resource, ResourceObservation, SourceKind } from "../../src/project-relations/types.ts";
import { createContentVersion, createContextVersion, createExcerptId } from "../../src/project-relations/versions.ts";

import { inspectMixedChat } from "./search-evaluation.ts";

const aPath = process.argv[2];
assert.ok(aPath, "Pass A's checkout or source projection as the only argument");
const load = (path: string) => import(pathToFileURL(resolve(aPath, "src/project-relations/retrieval", path)).href);
const fixtureRoot = fileURLToPath(new URL("../../test/project-relations/compatibility/", import.meta.url));
const { renderEmlView } = (await load("eml-view.ts")) as {
	renderEmlView(bytes: Uint8Array): Promise<{ lines: string[]; headerCount: number }>;
};
const { renderKakaoView, parseKakaoExport, segmentKakaoMessages } = await load("kakao-view.ts");
const { createProjectRetrieval } = (await load("index.ts")) as {
	createProjectRetrieval(deps: unknown): ProjectRetrieval & {
		observeResources(input: {
			workspacePath: string;
			resources: readonly Resource[];
		}): Promise<readonly ResourceObservation[]>;
	};
};

test("A renders linked threading headers, the RFC 2231 name and the nested body", async () => {
	const first = await readFile(join(fixtureRoot, "thread-root.eml"));
	const second = await readFile(join(fixtureRoot, "thread-reply.eml"));
	for (const bytes of [first, second]) {
		assert.ok(bytes.includes("\r\n"));
		assert.equal(bytes.toString("utf8").replaceAll("\r\n", "").includes("\n"), false);
	}
	const original = await renderEmlView(first);
	const reply = await renderEmlView(second);
	const linkedId = original.lines.find((line) => line.startsWith("Message-ID: "))?.slice("Message-ID: ".length);
	assert.equal(linkedId, "<observatory-start@example.test>");
	assert.ok(reply.lines.includes(`In-Reply-To: ${linkedId}`));
	assert.ok(reply.lines.includes(`References: ${linkedId}`));
	assert.ok(reply.lines.includes("Attachment: 이름 보고서.txt"));
	assert.equal(reply.lines[reply.headerCount + 1], "The nested plain-text reply approves the mirror calibration.");
});

test("A parses the mobile export with multiline message locations", async () => {
	const lines = renderKakaoView(await readFile(join(fixtureRoot, "kakao-mobile.txt")));
	const parsed = parseKakaoExport(lines);
	assert.equal(parsed.format, "mobile");
	assert.deepEqual(
		parsed.messages.map((message: { startLine: number; endLine: number }) => [message.startLine, message.endLine]),
		[
			[2, 3],
			[4, 4],
		],
	);
	assert.deepEqual(parsed.messages[0].body, ["관측소 보정은 승인되었습니다.", "후속 점검은 다음 주입니다."]);
});

test("A uses B's lexical registration, stable UUIDs, snapshot anchors and source observations", async () => {
	const workspacePath = await mkdtemp(join(tmpdir(), "relations-compat-"));
	try {
		const repository = createRelationsRepository({ workspacePath });
		const locator = join(fixtureRoot, "thread-root.eml");
		const raw = await readFile(locator);
		let fault: "EACCES" | "ENOENT" | undefined;
		const retrieval = createProjectRetrieval({
			parsers: {},
			engine: { retrieve: async () => assert.fail("A queryless show should not retrieve") },
			reader: {
				read: async () => {
					if (fault !== undefined) throw Object.assign(new Error("synthetic source error"), { code: fault });
					return raw;
				},
			},
		});
		const input = { workspacePath, anchors: [{ sourceKind: "eml" as SourceKind, locator }] };
		const first = await retrieval.prepareAnchors(input, repository);
		const second = await retrieval.prepareAnchors(input, repository);
		assert.equal(first.anchors[0]?.resourceId, second.anchors[0]?.resourceId);
		assert.equal(first.anchors[0]?.contentVersion, createContentVersion(raw));
		assert.equal(first.anchors[0]?.viewId, "eml:v1");
		assert.ok(first.excerpts.some((excerpt) => ["path:v1", "source-metadata:v1"].includes(excerpt.location.viewId)));
		await assert.rejects(
			repository.registerResource({ locator, sourceKind: "document", contentVersion: createContentVersion(raw) }),
		);
		const draft = { label: "Synthetic observatory", profile: {}, anchors: first.anchors };
		const project: Project = {
			...draft,
			contextVersion: createContextVersion(draft),
			projectId: "observatory",
			createdAt: new Date(0).toISOString(),
			updatedAt: new Date(0).toISOString(),
		};
		await repository.saveProject(project);
		const snapshot = await repository.readProjectSnapshot(project.projectId);
		assert.equal(snapshot.resources[0]?.locator, locator);
		const verified: Array<boolean | undefined> = [];
		const binding = {
			...repository,
			resolveProjectScope: async (input: Parameters<typeof repository.resolveProjectScope>[0]) => {
				verified.push(input.contextVerified);
				return repository.resolveProjectScope(input);
			},
		};
		const observe = () => retrieval.observeResources({ workspacePath, resources: snapshot.resources });
		const present = (await observe())[0];
		assert.equal(present?.status, "present");
		assert.ok(present.viewIds.includes("eml:v1"));
		assert.ok(present.viewIds.includes("source-metadata:v1"));
		const current = await retrieval.searchProject({ workspacePath, projectId: project.projectId }, binding);
		assert.ok(!current.diagnostics.some((item) => item.code === "resource_unreadable"));
		fault = "EACCES";
		assert.equal((await observe())[0]?.status, "unreadable");
		const unreadable = await retrieval.searchProject({ workspacePath, projectId: project.projectId }, binding);
		assert.ok(unreadable.diagnostics.some((item) => item.code === "resource_unreadable"));
		fault = "ENOENT";
		assert.equal((await observe())[0]?.status, "missing");
		const missing = await retrieval.searchProject({ workspacePath, projectId: project.projectId }, binding);
		assert.ok(missing.diagnostics.some((item) => item.code === "resource_missing"));
		assert.deepEqual(verified, [true, false, false]);
	} finally {
		await rm(workspacePath, { recursive: true, force: true });
	}
});

test("A preserves the message lines of a frozen mixed PC export", async (context) => {
	const fixture = new URL("./fixtures/development/same_name-1/project-room.txt", import.meta.url);
	const chat = parseKakaoExport(renderKakaoView(await readFile(fixture)));
	const segments = segmentKakaoMessages(chat.messages);
	assert.equal(chat.format, "pc");
	assert.deepEqual(
		chat.messages.map((message: { startLine: number; endLine: number }) => [message.startLine, message.endLine]),
		[
			[5, 5],
			[6, 6],
			[7, 7],
		],
	);
	context.diagnostic(`Observed segmentation ranges: ${JSON.stringify(segments)}`);
});

test("the mixed-chat assessor accepts an actual A response and exposes forbidden returned lines", async (context) => {
	const workspacePath = await mkdtemp(join(tmpdir(), "relations-mixed-"));
	try {
		const repository = createRelationsRepository({ workspacePath });
		const locator = fileURLToPath(new URL("./fixtures/development/same_name-1/project-room.txt", import.meta.url));
		const bytes = await readFile(locator);
		const lines: string[] = renderKakaoView(bytes);
		const resource = await repository.registerResource({
			locator,
			sourceKind: "kakao_txt",
			contentVersion: createContentVersion(bytes),
		});
		const selection = { viewId: "kakao:v1", startLine: 5, endLine: 5 };
		const projection = {
			label: "Synthetic mixed chat",
			profile: {},
			anchors: [
				{ resourceId: resource.resourceId, contentVersion: resource.contentVersion, viewId: "kakao:v1", selection },
			],
		};
		const timestamp = new Date(0).toISOString();
		const project = {
			...projection,
			projectId: "mixed",
			contextVersion: createContextVersion(projection),
			createdAt: timestamp,
			updatedAt: timestamp,
		};
		await repository.saveProject(project);
		const excerpt = {
			resourceId: resource.resourceId,
			contentVersion: resource.contentVersion,
			location: selection,
			text: lines[4],
		};
		await repository.saveAutoDecisions({
			projectId: project.projectId,
			contextVersion: project.contextVersion,
			decisions: [
				{
					projectId: project.projectId,
					resourceId: resource.resourceId,
					contentVersion: resource.contentVersion,
					contextVersion: project.contextVersion,
					judgedAt: timestamp,
					model: { provider: "fixture", modelId: "fixture" },
					relation: "member",
					validationStatus: "valid",
					modelConfidence: 1,
					evidence: [
						{
							resourceId: resource.resourceId,
							contentVersion: resource.contentVersion,
							location: selection,
							excerptId: createExcerptId(excerpt),
							quote: excerpt.text,
							status: "valid",
						},
					],
				},
			],
		});
		const retrieval = createProjectRetrieval({
			parsers: {},
			mirrorIndex: () => ({ entries: { "/synthetic/project-room.txt": { sourcePath: locator } } }),
			engine: {
				retrieve: async () => ({
					results: [
						{
							id: "wrong-project-chunk",
							source: locator,
							content: lines[6],
							score: 1,
							metadata: { virtualPath: "/synthetic/project-room.txt" },
						},
					],
					diagnostics: [],
					unsearched: [],
				}),
			},
		});
		const response = await retrieval.searchProject(
			{ workspacePath, projectId: project.projectId, query: "Synthetic search" },
			repository,
		);
		const observed = inspectMixedChat(
			{
				fixtureId: resource.resourceId,
				viewId: "kakao:v1",
				lines,
				allowed: [{ startLine: 5, endLine: 6 }],
				prohibited: [{ startLine: 7, endLine: 7 }],
			},
			{
				scopeComplete: response.data.scopeComplete,
				items: response.data.items.map((item) => ({ ...item, fixtureId: item.resource.resourceId })),
			},
		);
		assert.ok(observed !== undefined);
		if (
			response.data.items.some((item) =>
				item.excerpts.some(
					(excerpt) =>
						excerpt.location.viewId === "kakao:v1" &&
						excerpt.location.startLine <= 7 &&
						excerpt.location.endLine >= 7,
				),
			)
		) {
			assert.equal(observed.status, "failed");
			assert.ok(observed.prohibited.length > 0);
		}
		context.diagnostic(
			"A response with fixture retrieval hit at line 7: " +
				JSON.stringify({
					status: observed.status,
					scopeApplied: observed.scopeApplied,
					scopeComplete: observed.scopeComplete,
					prohibited: observed.prohibited.map((item) => item.location),
				}),
		);
	} finally {
		await rm(workspacePath, { recursive: true, force: true });
	}
});
