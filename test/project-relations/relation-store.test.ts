import { execFile } from "node:child_process";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { promisify } from "node:util";
import { describe, expect, it, vi } from "vitest";
import { acquireFileLock } from "../../src/filesystem/file-lock.ts";
import { renameWithRetry } from "../../src/mirror/atomic-write.ts";
import { createContextVersion } from "../../src/project-relations/versions.ts";
import { seedProject, useWorkspace } from "./repository-fixtures.ts";

vi.mock("../../src/mirror/atomic-write.ts", async (load) => {
	const original = await load<typeof import("../../src/mirror/atomic-write.ts")>();
	return { ...original, renameWithRetry: vi.fn(original.renameWithRetry) };
});

const run = promisify(execFile);
const child = (source: string, ...args: string[]) =>
	run(process.execPath, ["--disable-warning=ExperimentalWarning", "--input-type=module", "--eval", source, ...args], {
		timeout: 20_000,
	});

const openWorkspace = [
	'import { createRelationsRepository } from "./src/project-relations/repository.ts";',
	'import { createContentVersion } from "./src/project-relations/versions.ts";',
	"const repository = createRelationsRepository({workspacePath: process.argv[1]});",
].join("\n");

describe("project relation state", () => {
	const workspace = useWorkspace();

	it("returns empty state only before a state file is created", async () => {
		const { statePath, repository } = workspace();
		expect(await repository.listProjects()).toEqual([]);
		expect(existsSync(statePath)).toBe(false);
		mkdirSync(statePath, { recursive: true });
		await expect(repository.listProjects()).rejects.toThrow(statePath);
	});

	it("reports malformed JSON, unsupported schema, bad fields, and broken references without resetting the state", async () => {
		const { statePath, workspacePath, repository } = workspace();
		const { save } = await seedProject(workspacePath);
		await save();
		const pristine = JSON.parse(readFileSync(statePath, "utf8"));
		const cases = [
			'{"projects":',
			JSON.stringify({ ...pristine, schemaVersion: 99 }),
			JSON.stringify({ ...pristine, revision: "0" }),
			JSON.stringify({ ...pristine, resources: [...pristine.resources, pristine.resources[0]] }),
			JSON.stringify({ ...pristine, resources: pristine.resources.slice(1) }),
			JSON.stringify({ ...pristine, autoDecisions: [...pristine.autoDecisions, pristine.autoDecisions[0]] }),
			JSON.stringify({ ...pristine, overrides: [{ projectId: "absent", resourceId: "absent", state: "include" }] }),
		];
		for (const raw of cases) {
			writeFileSync(statePath, raw);
			await expect(repository.listProjects()).rejects.toThrow(statePath);
			await expect(save()).rejects.toThrow(statePath);
			expect(readFileSync(statePath, "utf8")).toBe(raw);
			expect(readdirSync(dirname(statePath))).toEqual(["state.json"]);
		}
	});

	it("reports and preserves an anchorless project already present in corrupt state", async () => {
		const { statePath, workspacePath, repository } = workspace();
		const { project, register, save } = await seedProject(workspacePath);
		await save();
		const anchorless = { ...project, anchors: [] };
		const state = JSON.parse(readFileSync(statePath, "utf8"));
		const corrupt = JSON.stringify({
			...state,
			projects: [{ ...anchorless, contextVersion: createContextVersion(anchorless) }],
		});
		writeFileSync(statePath, corrupt);
		const error = {
			message: expect.stringContaining(statePath),
			cause: {
				issues: [expect.objectContaining({ code: "too_small", minimum: 1, path: ["projects", 0, "anchors"] })],
			},
		};

		await expect(repository.readProjectSnapshot(project.projectId)).rejects.toMatchObject(error);
		await expect(register("blocked.txt")).rejects.toMatchObject(error);
		expect(readFileSync(statePath, "utf8")).toBe(corrupt);
		expect(readdirSync(dirname(statePath))).toEqual(["state.json"]);
	});
	it("keeps the previous bytes and removes its temporary file after replacement fails", async () => {
		const { statePath, workspacePath } = workspace();
		const { register, repository } = await seedProject(workspacePath);
		const before = readFileSync(statePath);
		const failure = Object.assign(new Error("Simulated replacement failure"), { code: "EPERM" });
		vi.mocked(renameWithRetry).mockImplementationOnce((from, to) => {
			expect(to).toBe(statePath);
			expect(dirname(from)).toBe(dirname(to));
			expect(existsSync(from)).toBe(true);
			expect(existsSync(`${statePath}.lock`)).toBe(true);
			throw failure;
		});
		await expect(register("blocked.txt")).rejects.toMatchObject({ cause: failure });
		expect(readdirSync(dirname(statePath))).toEqual(["state.json"]);
		expect(readFileSync(statePath)).toEqual(before);
		expect(await repository.listProjects()).toHaveLength(1);
	});

	it("reports a held lock and allows updating after its owner releases it", async () => {
		const { statePath, workspacePath } = workspace();
		const { register } = await seedProject(workspacePath);
		const lock = acquireFileLock(`${statePath}.lock`, {
			timeoutMs: 500,
			staleMs: 30_000,
			timeoutError: () => new Error("Expected uncontended lock"),
		});
		const before = readFileSync(statePath);
		try {
			await expect(register("blocked.txt")).rejects.toThrow(`${statePath}.lock`);
			expect(readFileSync(statePath)).toEqual(before);
			lock.assertOwned();
		} finally {
			lock.release();
		}
		expect(await register("blocked.txt")).toHaveProperty("resourceId");
		expect(readdirSync(dirname(statePath))).toEqual(["state.json"]);
	});

	it("persists independent child writes and reopen reads across real process exits", async () => {
		const { statePath, workspacePath } = workspace();
		const { project, anchor, member, save } = await seedProject(workspacePath);
		await save();
		const writer = `${openWorkspace}\n${[
			'import { join } from "node:path";',
			"const [workspacePath, projectId, memberId, lane] = process.argv.slice(1);",
			'if (lane === "0") await repository.setOverride({projectId, resourceId: memberId, state: "exclude"});',
			"for (let index = 0; index < 12; index++) {",
			'  const locator = join(workspacePath, ["worker", lane, index].join("-") + ".txt");',
			'  const resource = await repository.registerResource({locator, sourceKind: "document", contentVersion: createContentVersion(Buffer.from(locator))});',
			'  await repository.setOverride({projectId, resourceId: resource.resourceId, state: "include"});',
			"}",
		].join("\n")}`;
		const args = [workspacePath, project.projectId, member.resourceId];
		await Promise.all(["0", "1", "2", "3"].map((lane) => child(writer, ...args, lane)));
		const reader = `${openWorkspace}\nconsole.log(JSON.stringify(await repository.readProjectSnapshot(process.argv[2])));`;
		const { stdout } = await child(reader, ...args);
		const snapshot = JSON.parse(stdout);
		expect(snapshot.project).toEqual(project);
		expect(snapshot.resources).toContainEqual(anchor);
		expect(snapshot.autoDecisions).toHaveLength(5);
		expect(snapshot.overrides).toHaveLength(49);
		expect(snapshot.overrides).toContainEqual(
			expect.objectContaining({ resourceId: member.resourceId, state: "exclude" }),
		);
		expect(snapshot.overrides.filter((entry: { state: string }) => entry.state === "include")).toHaveLength(48);
		expect(JSON.parse(readFileSync(statePath, "utf8")).revision).toBe(106);
		expect(readdirSync(dirname(statePath))).toEqual(["state.json"]);
	});
});
