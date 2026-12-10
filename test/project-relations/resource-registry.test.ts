import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { createRelationsRepository } from "../../src/project-relations/repository.ts";
import { useWorkspace, version } from "./repository-fixtures.ts";

describe("project resource registry", () => {
	const workspace = useWorkspace();

	it("keeps identity by exact locator and isolates workspaces", async () => {
		const { workspacePath, repository } = workspace();
		const input = {
			sourceKind: "document",
			locator: join(workspacePath, "Café.txt"),
			contentVersion: version("same"),
		} as const;
		const original = await repository.registerResource(input);
		expect(original.resourceId).toMatch(/^[a-f0-9-]{36}$/u);
		expect(await repository.registerResource(input)).toEqual(original);
		const changed = { ...input, contentVersion: version("changed") };
		expect(await repository.registerResource(changed)).toEqual({ ...original, ...changed });
		for (const name of ["Copy.txt", "café.txt", "Cafe\u0301.txt"]) {
			const different = await repository.registerResource({ ...input, locator: join(workspacePath, name) });
			expect(different.resourceId).not.toBe(original.resourceId);
			expect(different.contentVersion).toBe(original.contentVersion);
		}
		const isolated = createRelationsRepository({ workspacePath: join(workspacePath, "isolated") });
		expect((await isolated.registerResource(input)).resourceId).not.toBe(original.resourceId);
	});

	it("validates hashes and rejects conflicting source kinds", async () => {
		const { workspacePath, repository } = workspace();
		const input = {
			sourceKind: "document",
			locator: join(workspacePath, "notes.txt"),
			contentVersion: version("fixture"),
		} as const;
		await repository.registerResource(input);
		await expect(repository.registerResource({ ...input, sourceKind: "eml" })).rejects.toThrow();
		for (const contentVersion of ["short", input.contentVersion.toUpperCase(), `${input.contentVersion}\n`]) {
			await expect(repository.registerResource({ ...input, contentVersion })).rejects.toThrow();
		}
		expect(await repository.registerResource(input)).toMatchObject(input);
	});

	it("preserves native absolute Windows locators and checks the lexical contract", async () => {
		const { repository } = workspace();
		const input = { sourceKind: "document", contentVersion: version("fixture") } as const;
		for (const locator of ["c:\\QA\\Café.txt", "C:\\QA\\Café.txt", "\\\\host\\share\\Case.txt"]) {
			expect(await repository.registerResource({ ...input, locator })).toMatchObject({ locator });
		}
		for (const locator of [
			"C:notes.txt",
			"\\QA\\notes.txt",
			"C:/QA/notes.txt",
			"C:\\QA\\..\\notes.txt",
			"doc:abc",
			"local/notes.txt",
			"file:///tmp/note",
			"abc\0def",
		]) {
			await expect(repository.registerResource({ ...input, locator })).rejects.toThrow();
		}
	});
});
