import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { extractArchive, tarCommand } from "../../src/process/archive.ts";
import { writeNodeExecutable } from "../helpers/node-executable.ts";

let root: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-archive-"));
});

afterEach(() => {
	vi.unstubAllEnvs();
	rmSync(root, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

describe("tarCommand", () => {
	it("names the tar Windows ships, so a GNU tar on PATH cannot read C: as a remote host", () => {
		expect(tarCommand({ SystemRoot: "D:\\Windows" }, "win32")).toBe("D:\\Windows\\System32\\tar.exe");
		expect(tarCommand({ SYSTEMROOT: "D:\\Windows" }, "win32")).toBe("D:\\Windows\\System32\\tar.exe");
		expect(tarCommand({}, "win32")).toBe("C:\\Windows\\System32\\tar.exe");
	});

	it("resolves tar from PATH elsewhere", () => {
		expect(tarCommand({}, "linux")).toBe("tar");
		expect(tarCommand({}, "darwin")).toBe("tar");
	});
});

describe("extractArchive", () => {
	function archiveWithNote(): string {
		mkdirSync(join(root, "in"));
		writeFileSync(join(root, "in", "note.txt"), "hello");
		const archive = join(root, "note.tar.gz");
		expect(spawnSync(tarCommand(), ["-czf", archive, "-C", join(root, "in"), "note.txt"]).status).toBe(0);
		return archive;
	}

	it("unpacks into the directory", async () => {
		const archive = archiveWithNote();
		mkdirSync(join(root, "out"));
		await extractArchive(archive, join(root, "out"));
		expect(readFileSync(join(root, "out", "note.txt"), "utf8")).toBe("hello");
	});

	it.runIf(process.platform === "win32")("ignores a foreign tar that comes first on PATH", async () => {
		const archive = archiveWithNote();
		mkdirSync(join(root, "out"));
		mkdirSync(join(root, "bin"));
		writeNodeExecutable(
			join(root, "bin"),
			"tar",
			'console.error("Cannot connect to C: resolve failed"); process.exit(2);',
		);
		vi.stubEnv("PATH", [join(root, "bin"), process.env.PATH].join(delimiter));
		await extractArchive(archive, join(root, "out"));
		expect(readFileSync(join(root, "out", "note.txt"), "utf8")).toBe("hello");
	});

	it("reports why an archive could not be unpacked", async () => {
		const archive = join(root, "broken.tar.gz");
		writeFileSync(archive, "not an archive");
		await expect(extractArchive(archive, root)).rejects.toThrow(/\S/u);
	});
});
