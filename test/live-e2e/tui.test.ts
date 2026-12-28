import { execFileSync, spawnSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import {
	chmodSync,
	existsSync,
	mkdirSync,
	mkdtempSync,
	readFileSync,
	realpathSync,
	rmSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { basename, delimiter, join, resolve } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

const CLI = resolve(import.meta.dirname, "../../dist/cli/index.js");
const MODEL_ID = process.env.AUTORAG_TUI_LIVE_MODEL ?? "qwen/qwen3.7-flash";
const LIVE = process.env.AUTORAG_TUI_LIVE === "1" && Boolean(process.env.OPENROUTER_API_KEY) && existsSync(CLI);
const QUESTION = "한빛소프트 용역계약의 계약 금액은? 근거를 [eN]으로 표시해줘";

let root: string;
let docs: string;
let openedLog: string;
let socket: string;

const quote = (value: string): string => `'${value.replaceAll("'", "'\\''")}'`;
const tmux = (...args: string[]): string => execFileSync("tmux", ["-L", socket, ...args], { encoding: "utf8" });
const screen = (): string => tmux("capture-pane", "-p", "-t", "tui", "-S", "-500");

async function screenUntil(ready: (text: string) => boolean, timeoutMs: number): Promise<string> {
	const deadline = Date.now() + timeoutMs;
	let text = screen();
	while (!ready(text)) {
		if (Date.now() > deadline) throw new Error(`the terminal never reached the expected state:\n${text}`);
		await sleep(150);
		text = screen();
	}
	return text;
}

function environment(): Record<string, string> {
	const path = (process.env.PATH ?? "")
		.split(delimiter)
		.filter((entry) => !basename(entry).startsWith("autorag-fake-minsync-path-"));
	return {
		PATH: [join(root, "stubs"), ...path].join(delimiter),
		AUTORAG_HOME: join(root, "home"),
		AUTORAG_CONFIG: join(root, "home", "config.json"),
		PI_CODING_AGENT_DIR: join(root, "agent"),
	};
}

function openTui(...flags: string[]): void {
	const assignments = Object.entries(environment()).map(([name, value]) => `${name}=${quote(value)}`);
	const launcher = join(root, "launch.sh");
	const command = ["env", ...assignments, quote(process.execPath), quote(CLI), "tui", ...flags].join(" ");
	writeFileSync(launcher, `${command} 2>/dev/null\nexec cat\n`);
	writeFileSync(join(root, "tmux.conf"), "set -g extended-keys on\nset -g extended-keys-format csi-u\n");
	tmux(
		"-f",
		join(root, "tmux.conf"),
		"new-session",
		"-d",
		"-s",
		"tui",
		"-x",
		"100",
		"-y",
		"40",
		"-c",
		docs,
		"/bin/sh",
		launcher,
	);
}

const promptReady = (text: string): boolean => /╰─+╯\s*\n mode auto · read-only/u.test(text);

describe.skipIf(!LIVE)("terminal UI, real CLI and model", () => {
	beforeEach(() => {
		root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-tui-live-")));
		docs = join(root, "docs");
		openedLog = join(root, "opened.log");
		socket = `autorag-live-${randomUUID().slice(0, 8)}`;
		for (const name of ["docs", "home", "agent", "stubs"]) mkdirSync(join(root, name));
		for (const name of ["open", "xdg-open", "dazzi"]) {
			writeFileSync(join(root, "stubs", name), `#!/bin/sh\necho "$*" >> ${quote(openedLog)}\n`);
			chmodSync(join(root, "stubs", name), 0o755);
		}
		writeFileSync(
			join(docs, "용역계약_한빛.md"),
			"# 용역 계약서\n\n계약 상대방: 한빛소프트\n계약 금액: 32,000,000원\n",
		);
		writeFileSync(join(docs, "lease.md"), "# Office lease\n\nMonthly rent is 4,800,000 KRW.\n");
		writeFileSync(
			join(root, "home", "config.json"),
			JSON.stringify({
				searchPaths: [docs],
				workspacePath: docs,
				memoryPath: join(root, "home", "memory.json"),
				minSync: { enabled: true, autoInstall: true },
				lightfind: { enabled: false },
				webSearch: { enabled: false },
				model: { provider: "openrouter", id: MODEL_ID },
				jev: { backend: "openrouter" },
			}),
		);
	});

	afterEach(() => {
		spawnSync("tmux", ["-L", socket, "kill-server"]);
		rmSync(root, { recursive: true, force: true });
	});

	it("answers with a numbered source that opens, and resumes the chat it left", async () => {
		const refreshed = spawnSync(process.execPath, [CLI, "refresh", "--method", "parsed,minsync", "--json"], {
			cwd: docs,
			env: { ...process.env, ...environment() },
			encoding: "utf8",
		});
		expect(refreshed.status, refreshed.stderr + refreshed.stdout).toBe(0);
		expect(JSON.parse(refreshed.stdout).minsync?.ok, refreshed.stdout).toBe(true);

		openTui();
		await screenUntil(promptReady, 30_000);
		tmux("send-keys", "-t", "tui", "-l", QUESTION);
		tmux("send-keys", "-t", "tui", "Enter");
		const answered = await screenUntil((text) => /^ {3}\[1\] \S/mu.test(text), 90_000);
		expect(answered).toContain("32,000,000");
		expect(answered).toMatch(/^ {3}\[1\] 용역계약_한빛\.md/mu);
		expect(answered).toMatch(/\n\s*\n ❯ 한빛소프트/u);
		expect(answered).toContain("╚═╝  ╚═╝ ╚═════╝");
		expect(answered.split("한빛소프트 용역계약의 계약 금액은?").length - 1).toBe(1);
		expect(answered).not.toMatch(/Initial retrieval evidence|^ ?Query: |\[e\d+\]\(/mu);

		await screenUntil(promptReady, 30_000);
		tmux("send-keys", "-t", "tui", "-l", "/sources 1");
		tmux("send-keys", "-t", "tui", "Enter");
		await screenUntil(() => existsSync(openedLog), 10_000);
		expect(readFileSync(openedLog, "utf8").normalize("NFC")).toContain(join(docs, "용역계약_한빛.md"));

		tmux("send-keys", "-t", "tui", "-l", "/exit");
		tmux("send-keys", "-t", "tui", "Enter");
		const left = await screenUntil((text) => /autorag tui --resume \S+/u.test(text), 15_000);
		const id = /autorag tui --resume (\S+)/u.exec(left)?.[1] ?? "";
		tmux("kill-server");
		openTui("--resume", id);
		const resumed = await screenUntil((text) => /^ {3}\[1\] \S/mu.test(text) && promptReady(text), 30_000);
		expect(resumed).toContain("한빛소프트 용역계약의 계약 금액은?");
		expect(resumed).toMatch(/! shell\s*\n\s*\n ❯ 한빛소프트/u);
	}, 240_000);
});
