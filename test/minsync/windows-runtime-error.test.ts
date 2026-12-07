import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { resolveMinSyncBinary } from "../../src/minsync/binary.ts";
import { MinSyncQueryError } from "../../src/minsync/client.ts";
import {
	isWindowsDllNotFoundError,
	isWindowsDllNotFoundExitCode,
	MinSyncRequiredError,
	minSyncInstallFailedError,
	minSyncWindowsRuntimeMissingError,
	WINDOWS_STATUS_DLL_NOT_FOUND_SIGNED,
	WINDOWS_STATUS_DLL_NOT_FOUND_UNSIGNED,
	WINDOWS_VCREDIST_URL,
	WINDOWS_VCREDIST_WINGET_COMMAND,
} from "../../src/minsync/errors.ts";
import { MinSyncStageError } from "../../src/minsync/stage.ts";

describe("Windows 0xC0000135 (STATUS_DLL_NOT_FOUND) detection", () => {
	it("recognizes unsigned and signed 32-bit 0xC0000135 exit codes only on win32", () => {
		expect(WINDOWS_STATUS_DLL_NOT_FOUND_UNSIGNED).toBe(3221225781);
		expect(WINDOWS_STATUS_DLL_NOT_FOUND_SIGNED).toBe(-1073741515);

		expect(isWindowsDllNotFoundExitCode(3221225781, "win32")).toBe(true);
		expect(isWindowsDllNotFoundExitCode(-1073741515, "win32")).toBe(true);
		expect(isWindowsDllNotFoundExitCode(0, "win32")).toBe(false);
		expect(isWindowsDllNotFoundExitCode(1, "win32")).toBe(false);
		expect(isWindowsDllNotFoundExitCode(null, "win32")).toBe(false);
		expect(isWindowsDllNotFoundExitCode(undefined, "win32")).toBe(false);

		expect(isWindowsDllNotFoundExitCode(3221225781, "darwin")).toBe(false);
		expect(isWindowsDllNotFoundExitCode(-1073741515, "linux")).toBe(false);
	});

	it("detects STATUS_DLL_NOT_FOUND from structured exitCode or error message on win32", () => {
		const stageUnsigned = new MinSyncStageError(
			"eof",
			"MinSync stage ended (exit code 3221225781) before answering `capabilities`.",
			{ op: "capabilities", exitCode: 3221225781 },
		);
		const stageSigned = new MinSyncStageError("eof", "MinSync stage exited unexpectedly", {
			op: "capabilities",
			exitCode: -1073741515,
		});

		expect(stageUnsigned.exitCode).toBe(3221225781);
		expect(isWindowsDllNotFoundError(stageUnsigned, "win32")).toBe(true);
		expect(isWindowsDllNotFoundError(stageSigned, "win32")).toBe(true);
		expect(
			isWindowsDllNotFoundError(
				new Error("MinSync stage ended (exit code 3221225781) before answering `capabilities`."),
				"win32",
			),
		).toBe(true);
		expect(isWindowsDllNotFoundError(new Error("process exited with 0xc0000135"), "win32")).toBe(true);
		expect(isWindowsDllNotFoundError(new Error("STATUS_DLL_NOT_FOUND"), "win32")).toBe(true);
		expect(isWindowsDllNotFoundError(new Error("network timeout"), "win32")).toBe(false);
		expect(isWindowsDllNotFoundError(stageUnsigned, "darwin")).toBe(false);
		expect(isWindowsDllNotFoundError(stageUnsigned, "linux")).toBe(false);
	});

	it("formats an actionable VC++ Redistributable error without suggesting cargo install minsync", () => {
		const stageErr = new MinSyncStageError(
			"eof",
			"MinSync stage ended (exit code 3221225781) before answering `capabilities`.",
			{ op: "capabilities", exitCode: 3221225781 },
		);
		const err = minSyncInstallFailedError(stageErr, "win32");

		expect(err).toBeInstanceOf(MinSyncRequiredError);
		expect(err.message).toContain("0xC0000135");
		expect(err.message).toContain("STATUS_DLL_NOT_FOUND");
		expect(err.message).toContain("Microsoft Visual C++ Redistributable");
		expect(err.message).toContain(WINDOWS_VCREDIST_URL);
		expect(err.message).toContain(WINDOWS_VCREDIST_WINGET_COMMAND);
		expect(err.message).not.toContain("cargo install minsync");
	});

	it("does not double-wrap when the stage error already carries the Windows runtime diagnosis", () => {
		const alreadyFormatted = minSyncWindowsRuntimeMissingError(
			"MinSync stage ended (exit code 3221225781) before answering `capabilities`.",
		).message;
		const stageErr = new MinSyncStageError("eof", alreadyFormatted, { op: "capabilities", exitCode: 3221225781 });
		const err = minSyncInstallFailedError(stageErr, "win32");

		expect(err.message).toBe(alreadyFormatted);
		expect(err.message.match(/0xC0000135/g)).toHaveLength(1);
	});

	it("preserves the existing cargo install guidance for ordinary install failures", () => {
		const err = minSyncInstallFailedError(new Error("release feed exploded"), "win32");

		expect(err).toBeInstanceOf(MinSyncRequiredError);
		expect(err.message).toContain("installing the `minsync` binary failed: release feed exploded");
		expect(err.message).toContain("cargo install minsync");
	});

	it("surfaces VC++ Redistributable guidance on MinSyncQueryError when exit code is 0xC0000135 on win32", () => {
		const err = new MinSyncQueryError(3221225781, "", "win32");
		expect(err.message).toContain("Microsoft Visual C++ Redistributable");
		expect(err.message).toContain(WINDOWS_VCREDIST_URL);
		expect(err.message).toContain(WINDOWS_VCREDIST_WINGET_COMMAND);
	});

	it("surfaces VC++ Redistributable guidance when resolveMinSyncBinary fails with 0xC0000135 on win32", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-win-vcredist-"));
		const savedPath = process.env.PATH;
		process.env.PATH = "/nonexistent";
		try {
			await expect(
				resolveMinSyncBinary({
					root,
					autoInstall: true,
					installer: {
						platform: "win32",
						cargoInstaller: async () => undefined,
						releaseProvider: async () => {
							throw new MinSyncStageError(
								"eof",
								"MinSync stage ended (exit code 3221225781) before answering `capabilities`.",
								{ op: "capabilities", exitCode: 3221225781 },
							);
						},
					},
				}),
			).rejects.toThrow(minSyncWindowsRuntimeMissingError().message.slice(0, 40));
		} finally {
			process.env.PATH = savedPath;
			rmSync(root, { recursive: true, force: true });
		}
	});
});
