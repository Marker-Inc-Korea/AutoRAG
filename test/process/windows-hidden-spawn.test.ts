import { EventEmitter } from "node:events";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

interface SpawnRecord {
	readonly command: string;
	readonly args: readonly string[];
	readonly options: { readonly windowsHide?: boolean } | undefined;
}

const spawned = vi.hoisted((): SpawnRecord[] => []);

vi.mock("node:child_process", async (importOriginal) => {
	const actual = await importOriginal<typeof import("node:child_process")>();
	return {
		...actual,
		spawn: (command: string, args: readonly string[], options?: { readonly windowsHide?: boolean }) => {
			spawned.push({ command, args, options });
			const child = Object.assign(new EventEmitter(), {
				stdout: Object.assign(new EventEmitter(), { setEncoding() {} }),
				stderr: Object.assign(new EventEmitter(), { setEncoding() {} }),
				stdin: Object.assign(new EventEmitter(), { end() {} }),
				kill() {
					return true;
				},
			});
			queueMicrotask(() => child.emit("close", 0));
			return child;
		},
	};
});

import { createDaemonLogWriter } from "../../src/cli/commands/automate.ts";
import { runCommand } from "../../src/messaging/run-command.ts";

let tempDir: string;

beforeEach(() => {
	spawned.length = 0;
	tempDir = mkdtempSync(join(tmpdir(), "autorag-win-hidden-"));
});

afterEach(() => {
	rmSync(tempDir, { recursive: true, force: true });
});

describe("Windows hidden console spawns and daemon log writer", () => {
	it("passes windowsHide: true when messaging runCommand invokes powershell.exe", async () => {
		const res = await runCommand("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command", "1"], {
			input: "abc",
		});
		expect(res.ok).toBe(true);
		expect(spawned).toHaveLength(1);
		expect(spawned[0]?.command).toBe("powershell.exe");
		expect(spawned[0]?.options?.windowsHide).toBe(true);
	});

	it("writes timestamped daemon lines to AUTORAG_DAEMON_LOG and rotates oversized logs", () => {
		const logPath = join(tempDir, "automations", "daemon.log");
		const writer = createDaemonLogWriter(logPath, 64);
		writer("AutoRAG automation daemon started.");
		writer("[automate] rule-1: exit 0 (12ms, events=1)");
		expect(existsSync(logPath)).toBe(true);
		const firstContent = readFileSync(logPath, "utf8");
		expect(firstContent).toContain("AutoRAG automation daemon started.");
		expect(firstContent).toContain("[automate] rule-1: exit 0 (12ms, events=1)");

		writer("a".repeat(80));
		expect(existsSync(`${logPath}.1`)).toBe(true);
	});
});
