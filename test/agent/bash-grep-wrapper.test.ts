import { spawn } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
	BASH_GREP_TIMEOUT_ENV,
	BASH_GREP_TIMEOUT_EXIT_CODE,
	type BashGrepWrapper,
	createBashGrepWrapper,
	DEFAULT_BASH_GREP_TIMEOUT_SEC,
} from "../../src/agent/bash-grep-wrapper.ts";

let root: string;
let wrappers: BashGrepWrapper[];

beforeEach(() => {
	root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-bash-grep-test-")));
	wrappers = [];
});

afterEach(() => {
	for (const w of wrappers) w.dispose();
	rmSync(root, { recursive: true, force: true });
});

function runShell(
	command: string,
	env: NodeJS.ProcessEnv,
	cwd = root,
): Promise<{ exitCode: number | null; stdout: string; stderr: string; elapsedMs: number }> {
	return new Promise((resolvePromise, rejectPromise) => {
		const startedAt = Date.now();
		const child = spawn("/bin/sh", ["-c", command], {
			cwd,
			env,
			stdio: ["ignore", "pipe", "pipe"],
		});
		let stdout = "";
		let stderr = "";
		child.stdout.on("data", (chunk) => {
			stdout += chunk.toString("utf8");
		});
		child.stderr.on("data", (chunk) => {
			stderr += chunk.toString("utf8");
		});
		child.once("error", rejectPromise);
		child.once("close", (code) => {
			resolvePromise({
				exitCode: code,
				stdout,
				stderr,
				elapsedMs: Date.now() - startedAt,
			});
		});
	});
}

describe.skipIf(process.platform === "win32")("createBashGrepWrapper", () => {
	it("exposes a 5-second default timeout and exit code 124", () => {
		expect(DEFAULT_BASH_GREP_TIMEOUT_SEC).toBe(5);
		expect(BASH_GREP_TIMEOUT_EXIT_CODE).toBe(124);
	});

	it("skips binary files automatically on recursive grep while matching text files", async () => {
		const corpus = join(root, "corpus");
		mkdirSync(corpus, { recursive: true });
		writeFileSync(join(corpus, "note.txt"), "needle-token-123\n");
		writeFileSync(
			join(corpus, "video.mp4"),
			Buffer.concat([Buffer.from([0x00, 0x01, 0x02]), Buffer.from("needle-token-123")]),
		);

		const wrapper = createBashGrepWrapper();
		wrappers.push(wrapper);
		expect(wrapper.binDir).toBeDefined();

		const res = await runShell(`grep -r "needle-token-123" "${corpus}"`, wrapper.prependToPath(process.env));
		expect(res.exitCode).toBe(0);
		expect(res.stdout).toContain("note.txt");
		expect(res.stdout).not.toContain("video.mp4");
	});

	it("respects explicit -a binary flag on recursive grep", async () => {
		const corpus = join(root, "corpus-bin");
		mkdirSync(corpus, { recursive: true });
		writeFileSync(
			join(corpus, "blob.bin"),
			Buffer.concat([Buffer.from([0x00, 0x01]), Buffer.from("needle-bin-456\n")]),
		);

		const wrapper = createBashGrepWrapper();
		wrappers.push(wrapper);

		const res = await runShell(`grep -ra "needle-bin-456" "${corpus}"`, wrapper.prependToPath(process.env));
		expect(res.exitCode).toBe(0);
		expect(res.stdout).toContain("blob.bin");
	});

	it("does not misclassify -er (pattern 'r') as recursive grep", async () => {
		const wrapper = createBashGrepWrapper();
		wrappers.push(wrapper);

		const res = await runShell(`printf "alpha\\nbravo\\n" | grep -er`, wrapper.prependToPath(process.env));
		expect(res.exitCode).toBe(0);
		expect(res.stdout.trim()).toBe("bravo");
	});

	it("cuts off slow recursive grep after timeout with exit 124 and an LLM nudge", async () => {
		const fakeGrep = join(root, "fake-slow-grep.sh");
		writeFileSync(fakeGrep, "#!/bin/sh\necho 'partial-match.txt:1:hello'\nexec sleep 30\n");
		chmodSync(fakeGrep, 0o755);

		const wrapper = createBashGrepWrapper({ realGrepPath: fakeGrep, timeoutSec: 1 });
		wrappers.push(wrapper);

		const res = await runShell(`grep -r "hello" "${root}"`, wrapper.prependToPath(process.env));
		expect(res.exitCode).toBe(BASH_GREP_TIMEOUT_EXIT_CODE);
		expect(res.elapsedMs).toBeLessThan(4000);
		expect(res.stdout).toContain("partial-match.txt:1:hello");
		expect(res.stderr).toContain("[autorag] grep timed out after 1s");
	});

	it("cuts off slow non-recursive grep with explicit file operand", async () => {
		const fakeGrep = join(root, "fake-slow-file-grep.sh");
		writeFileSync(fakeGrep, "#!/bin/sh\nexec sleep 30\n");
		chmodSync(fakeGrep, 0o755);
		const bigFile = join(root, "big.json");
		writeFileSync(bigFile, "{}");

		const wrapper = createBashGrepWrapper({ realGrepPath: fakeGrep, timeoutSec: 1 });
		wrappers.push(wrapper);

		const res = await runShell(`grep "pattern" "${bigFile}"`, wrapper.prependToPath(process.env));
		expect(res.exitCode).toBe(BASH_GREP_TIMEOUT_EXIT_CODE);
		expect(res.elapsedMs).toBeLessThan(4000);
		expect(res.stderr).toContain("[autorag] grep timed out after 1s");
	});

	it("does not time out stdin pipe filtering (no file operand, non-recursive)", async () => {
		const wrapper = createBashGrepWrapper({ timeoutSec: 1 });
		wrappers.push(wrapper);

		const res = await runShell(
			`(sleep 1.4; echo "late-pipe-match") | grep "late-pipe-match"`,
			wrapper.prependToPath(process.env),
		);
		expect(res.exitCode).toBe(0);
		expect(res.stdout.trim()).toBe("late-pipe-match");
		expect(res.stderr).not.toContain("[autorag] grep timed out");
	});

	it("allows overriding timeout via AUTORAG_BASH_GREP_TIMEOUT_SEC env var", async () => {
		const fakeGrep = join(root, "fake-env-grep.sh");
		writeFileSync(fakeGrep, "#!/bin/sh\nexec sleep 30\n");
		chmodSync(fakeGrep, 0o755);

		const wrapper = createBashGrepWrapper({ realGrepPath: fakeGrep });
		wrappers.push(wrapper);

		const env = { ...wrapper.prependToPath(process.env), [BASH_GREP_TIMEOUT_ENV]: "1" };
		const res = await runShell(`grep -r "x" "${root}"`, env);
		expect(res.exitCode).toBe(BASH_GREP_TIMEOUT_EXIT_CODE);
		expect(res.stderr).toContain("[autorag] grep timed out after 1s");
	});

	it("preserves normal exit code 1 (no matches) without printing a timeout nudge", async () => {
		const file = join(root, "empty.txt");
		writeFileSync(file, "nothing here\n");

		const wrapper = createBashGrepWrapper({ timeoutSec: 2 });
		wrappers.push(wrapper);

		const res = await runShell(`grep -r "nonexistent-xyz" "${root}"`, wrapper.prependToPath(process.env));
		expect(res.exitCode).toBe(1);
		expect(res.stderr).toBe("");
		expect(res.elapsedMs).toBeLessThan(1500);
	});

	it("cleans up its temporary bin directory on dispose and is idempotent", () => {
		const wrapper = createBashGrepWrapper();
		wrappers.push(wrapper);
		const dir = wrapper.binDir;
		expect(dir).toBeDefined();
		expect(existsSync(dir!)).toBe(true);
		wrapper.dispose();
		expect(existsSync(dir!)).toBe(false);
		wrapper.dispose();
	});
});
