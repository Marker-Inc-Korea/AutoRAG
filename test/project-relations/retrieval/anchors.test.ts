import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { createDefaultParserRegistry } from "../../../src/parser/defaults.ts";
import { createProjectRetrieval, EML_VIEW_ID } from "../../../src/project-relations/retrieval/index.ts";
import { createContentVersion } from "../../../src/project-relations/versions.ts";
import { FakeEngine, FakeRepository, KAKAO_PC, makeWorkspace, writeFixture } from "./fixtures.ts";

const parsers = createDefaultParserRegistry();

describe("prepareAnchors", () => {
	it("registers the lexical workspace path and the raw-byte content version", async () => {
		const workspace = makeWorkspace();
		writeFixture(workspace, "room.txt", KAKAO_PC);
		const repository = new FakeRepository();
		const prepared = await createProjectRetrieval({ engine: new FakeEngine([]), parsers }).prepareAnchors(
			{ workspacePath: workspace, anchors: [{ sourceKind: "kakao_txt", locator: "./room.txt" }] },
			repository,
		);
		const locator = join(workspace, "room.txt");
		expect(repository.registered).toEqual([
			{ sourceKind: "kakao_txt", locator, contentVersion: createContentVersion(readFileSync(locator)) },
		]);
		expect(prepared.anchors[0]!.contentVersion).toMatch(/^[0-9a-f]{64}$/);
	});

	it("rejects a selection made against a different readable view", async () => {
		const workspace = makeWorkspace();
		writeFixture(workspace, "room.txt", KAKAO_PC);
		await expect(
			createProjectRetrieval({ engine: new FakeEngine([]), parsers }).prepareAnchors(
				{
					workspacePath: workspace,
					anchors: [
						{
							sourceKind: "kakao_txt",
							locator: "room.txt",
							selection: { viewId: EML_VIEW_ID, startLine: 1, endLine: 2 },
						},
					],
				},
				new FakeRepository(),
			),
		).rejects.toThrow("kakao:v1");
	});

	it("propagates a missing anchor file with its path", async () => {
		const workspace = makeWorkspace();
		await expect(
			createProjectRetrieval({ engine: new FakeEngine([]), parsers }).prepareAnchors(
				{ workspacePath: workspace, anchors: [{ sourceKind: "document", locator: "nope.md" }] },
				new FakeRepository(),
			),
		).rejects.toThrow(join(workspace, "nope.md"));
	});
});
