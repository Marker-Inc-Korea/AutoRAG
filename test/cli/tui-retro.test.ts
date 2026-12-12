import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { describe, expect, it } from "vitest";
import type { RetroDeps } from "../../src/cli/commands/retro.ts";
import type { CommandContext } from "../../src/cli/commands/types.ts";
import {
	createRetroCommand,
	parseRetroCommandArgs,
	RETRO_COMMAND_NAME,
	RETRO_MESSAGE_TYPE,
	RETRO_STATUS_KEY,
	RetroCommandError,
	splitCommandArgs,
} from "../../src/cli/tui-retro.ts";

const NOW = new Date(2026, 11, 10, 15, 30).getTime();

describe("splitCommandArgs", () => {
	it("splits on whitespace and keeps quoted groups together", () => {
		expect(splitCommandArgs(` week --query "러닝 운동" --query 'trip plan'  --evidence-only `)).toEqual([
			"week",
			"--query",
			"러닝 운동",
			"--query",
			"trip plan",
			"--evidence-only",
		]);
		expect(splitCommandArgs(`--scope ""`)).toEqual(["--scope", ""]);
	});

	it("rejects an unclosed quote", () => {
		expect(() => splitCommandArgs(`--query "open`)).toThrow(RetroCommandError);
	});
});

describe("parseRetroCommandArgs", () => {
	it("defaults to yesterday as a local date range", () => {
		expect(parseRetroCommandArgs("", NOW).flags).toEqual({ since: "2026-12-09", until: "2026-12-10" });
	});

	it("maps period words to a range", () => {
		expect(parseRetroCommandArgs("today", NOW).flags).toEqual({ since: "2026-12-10", until: "2026-12-11" });
		expect(parseRetroCommandArgs("Week --by week", NOW).flags).toEqual({ last: "week", by: "week" });
		expect(parseRetroCommandArgs("month", NOW).flags).toEqual({ last: "month" });
	});

	it("passes explicit retro flags through without adding a default range", () => {
		const parsed = parseRetroCommandArgs("--since 2026-11-01 --until 2026-12-01 --by week --query a --query b", NOW);
		expect(parsed.flags).toEqual({ since: "2026-11-01", until: "2026-12-01", by: "week", query: "b" });
		expect(parsed.repeatedFlags).toEqual({ query: ["a", "b"] });
	});

	it("rejects flags retro does not take, unknown words, and mixed range forms", () => {
		for (const args of [
			"--json",
			"--config other.json",
			"--bogus",
			"lastyear",
			"week month",
			"week --since 2026-01-01",
		]) {
			expect(() => parseRetroCommandArgs(args, NOW), args).toThrow(RetroCommandError);
		}
	});
});

interface Harness {
	readonly run: (args: string) => Promise<void>;
	readonly calls: { ctx: CommandContext; deps: RetroDeps }[];
	readonly messages: { customType: string; text: string; triggerTurn: boolean | undefined }[];
	readonly notes: { type: string | undefined }[];
	readonly statuses: (string | undefined)[];
}

function install(
	result: (ctx: CommandContext) => Promise<number>,
	model: ExtensionContext["model"] = undefined,
): Harness {
	let handler: ((args: string, ctx: ExtensionContext) => Promise<void>) | undefined;
	const calls: Harness["calls"] = [];
	const messages: Harness["messages"] = [];
	const notes: Harness["notes"] = [];
	const statuses: Harness["statuses"] = [];
	const pi = {
		registerCommand: (name: string, registration: { handler: typeof handler }) => {
			if (name === RETRO_COMMAND_NAME) handler = registration.handler;
		},
		sendMessage: (
			message: { customType: string; content: { text: string }[] },
			options?: { triggerTurn?: boolean },
		) => {
			messages.push({
				customType: message.customType,
				text: message.content.map((part) => part.text).join(""),
				triggerTurn: options?.triggerTurn,
			});
		},
	} as unknown as ExtensionAPI;
	const ctx = {
		model,
		modelRegistry: { getApiKeyAndHeaders: async () => ({ ok: true, apiKey: "k" }) },
		ui: {
			notify: (_message: string, type?: string) => notes.push({ type }),
			setStatus: (key: string, text: string | undefined) => {
				if (key === RETRO_STATUS_KEY) statuses.push(text);
			},
		},
	} as unknown as ExtensionContext;
	createRetroCommand({
		flags: { config: "/cfg/config.json", telegram: true, since: "ignored", json: true },
		cwd: "/work",
		now: () => NOW,
		run: async (command, deps) => {
			calls.push({ ctx: command, deps });
			return result(command);
		},
	})(pi);
	return {
		run: async (args) => {
			if (handler === undefined) throw new Error("retro command was not registered");
			await handler(args, ctx);
		},
		calls,
		messages,
		notes,
		statuses,
	};
}

describe("/retro command", () => {
	it("runs retro with the TUI's config flags and posts the report without starting a turn", async () => {
		const harness = install(async (ctx) => {
			ctx.stderr("retro: collecting 2026-12-09 (1/1)");
			ctx.stdout("# Retro");
			ctx.stdout("- item [e1]");
			return 0;
		});
		await harness.run("--evidence-only");
		expect(harness.calls).toHaveLength(1);
		const command = harness.calls[0]!.ctx;
		expect(command.flags).toEqual({
			config: "/cfg/config.json",
			telegram: true,
			since: "2026-12-09",
			until: "2026-12-10",
			"evidence-only": true,
		});
		expect(command.json).toBe(false);
		expect(command.cwd).toBe("/work");
		expect(harness.messages).toEqual([
			{ customType: RETRO_MESSAGE_TYPE, text: "# Retro\n- item [e1]", triggerTurn: false },
		]);
		expect(harness.notes).toEqual([]);
		expect(harness.statuses).toEqual(["retro: starting", "retro: collecting 2026-12-09 (1/1)", undefined]);
	});

	it("summarizes with the session model when one is selected", async () => {
		const withModel = install(async () => 0, { provider: "p", id: "m" } as ExtensionContext["model"]);
		await withModel.run("week");
		expect(withModel.calls[0]!.deps.createCompleter).toBeTypeOf("function");
		expect(await withModel.calls[0]!.deps.createCompleter!({} as never)).toBeTypeOf("function");

		const without = install(async () => 0);
		await without.run("week");
		expect(without.calls[0]!.deps.createCompleter).toBeUndefined();
	});

	it("reports a failing run as an error and posts nothing", async () => {
		const harness = install(async (ctx) => {
			ctx.stderr("Error: index missing");
			return 2;
		});
		await harness.run("");
		expect(harness.messages).toEqual([]);
		expect(harness.notes).toEqual([{ type: "error" }]);
		expect(harness.statuses.at(-1)).toBeUndefined();
	});

	it("warns on bad arguments without running retro", async () => {
		const harness = install(async () => 0);
		await harness.run("--json");
		expect(harness.calls).toEqual([]);
		expect(harness.notes).toEqual([{ type: "warning" }]);
	});

	it("refuses a second run while one is in progress", async () => {
		let release: () => void = () => undefined;
		const gate = new Promise<number>((resolve) => {
			release = () => resolve(0);
		});
		const harness = install(() => gate);
		const first = harness.run("");
		await harness.run("");
		expect(harness.calls).toHaveLength(1);
		expect(harness.notes).toEqual([{ type: "warning" }]);
		release();
		await first;
		await harness.run("");
		expect(harness.calls).toHaveLength(2);
	});
});
