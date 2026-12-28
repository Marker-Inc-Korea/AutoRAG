import { appendFileSync, mkdirSync, renameSync, rmSync, statSync } from "node:fs";
import { dirname, resolve } from "node:path";
import {
	AUTOMATION_EVENT_TYPES,
	type Automation,
	AutomationConfigError,
	type AutomationEvent,
	type AutomationEventType,
	loadAutomations,
	matchesAutomation,
} from "../../automation/config.ts";
import { AutomationDaemonAlreadyRunningError } from "../../automation/lock.ts";
import { renderError } from "../output.ts";
import type { CommandContext } from "./types.ts";

function parseEventSpec(spec: string, cwd: string): AutomationEvent {
	const colon = spec.indexOf(":");
	if (colon <= 0 || colon === spec.length - 1) {
		throw new AutomationConfigError(`--event must be <create|update|delete>:<path> (got "${spec}")`);
	}
	const type = spec.slice(0, colon);
	if (!(AUTOMATION_EVENT_TYPES as readonly string[]).includes(type)) {
		throw new AutomationConfigError(`--event type must be create|update|delete (got "${type}")`);
	}
	const rawPath = spec.slice(colon + 1);
	return { type: type as AutomationEventType, path: resolve(cwd, rawPath) };
}

function eventMatchesAnyRoot(automation: Automation, event: AutomationEvent): boolean {
	return automation.paths.some((root) => matchesAutomation(automation, root, event));
}

const DAEMON_LOG_MAX_BYTES = 5 * 1024 * 1024;

export function createDaemonLogWriter(
	logPath: string,
	maxBytes: number = DAEMON_LOG_MAX_BYTES,
): (line: string) => void {
	const trimmed = logPath.trim();
	if (trimmed.length === 0) return () => {};
	return (line: string) => {
		try {
			mkdirSync(dirname(trimmed), { recursive: true });
			try {
				const info = statSync(trimmed);
				if (info.isFile() && info.size >= maxBytes) {
					rmSync(`${trimmed}.1`, { force: true });
					renameSync(trimmed, `${trimmed}.1`);
				}
			} catch {}
			appendFileSync(trimmed, `${new Date().toISOString()} ${line}\n`, "utf8");
		} catch {}
	};
}

async function runAutomateDaemon(ctx: CommandContext): Promise<number> {
	const writeLog = createDaemonLogWriter(process.env.AUTORAG_DAEMON_LOG ?? "");
	const emitOut = (line: string): void => {
		writeLog(line);
		ctx.stdout(line);
	};
	const emitErr = (line: string): void => {
		writeLog(line);
		ctx.stderr(line);
	};
	try {
		const { startAutomationDaemon } = await import("../../automation/daemon.ts");
		const handle = await startAutomationDaemon({
			onRun: (automation, record) => {
				if (ctx.json) {
					emitOut(JSON.stringify({ event: "run", ...record }));
				} else {
					const status = record.timedOut
						? "timed out"
						: record.error
							? `error (${record.error})`
							: `exit ${record.exitCode}`;
					emitOut(`[automate] ${automation.id}: ${status} (${record.durationMs}ms, events=${record.eventCount})`);
				}
			},
			onError: (msg) => emitErr(`[automate] ${msg}`),
		});
		emitOut(
			ctx.json
				? JSON.stringify({ ok: true, mode: "daemon", message: "automation daemon started" })
				: "AutoRAG automation daemon started. Send SIGINT/SIGTERM to stop.",
		);
		await new Promise<void>((resolveStop) => {
			const keepAlive = setInterval(() => {}, 60_000);
			let stopping = false;
			const onSignal = (): void => {
				if (stopping) return;
				stopping = true;
				clearInterval(keepAlive);
				void handle.stop().finally(resolveStop);
			};
			process.once("SIGINT", onSignal);
			process.once("SIGTERM", onSignal);
		});
		return 0;
	} catch (error) {
		if (error instanceof AutomationDaemonAlreadyRunningError) {
			emitErr(error.message);
			return 0;
		}
		emitErr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		return 1;
	}
}

export async function runAutomate(ctx: CommandContext): Promise<number> {
	try {
		const sub = ctx.positionals[0];
		if (sub === "daemon") return runAutomateDaemon(ctx);
		if (sub === "install") {
			const { installAutomationService } = await import("../../automation/service.ts");
			const installed = await installAutomationService();
			ctx.stdout(
				ctx.json
					? JSON.stringify({ ok: true, action: "install", ...installed })
					: `Installed automation service ${installed.id} (${installed.definitionPath}); running=${installed.running}`,
			);
			return 0;
		}
		if (sub === "uninstall") {
			const { uninstallAutomationService } = await import("../../automation/service.ts");
			const desc = await uninstallAutomationService();
			ctx.stdout(
				ctx.json
					? JSON.stringify({ ok: true, action: "uninstall", ...desc })
					: `Uninstalled automation service ${desc.id}`,
			);
			return 0;
		}
		if (sub === "status") {
			const { getAutomationStatus } = await import("../../automation/service.ts");
			const report = getAutomationStatus();
			if (ctx.json) {
				ctx.stdout(JSON.stringify({ ok: report.configError === undefined, ...report }));
			} else {
				const svc = report.service;
				ctx.stdout(
					`service: ${svc.id} (installed=${svc.installed}, running=${svc.running}, platform=${svc.platform})`,
				);
				if (report.configError) ctx.stderr(`config error: ${report.configError}`);
				for (const item of report.automations) {
					const last = item.lastRun
						? `last=${item.lastRun.startedAt} exit=${item.lastRun.exitCode}`
						: "last=never";
					ctx.stdout(`  - ${item.id}: paths=${item.paths.length} events=${item.events.join(",")} (${last})`);
				}
			}
			return report.configError === undefined ? 0 : 1;
		}
		if (sub !== "run") {
			ctx.stderr(
				renderError(
					new Error(
						"Usage: autorag automate <daemon|install|uninstall|status|run> [id] [--event <create|update|delete>:<path>]",
					),
					{ json: ctx.json },
				),
			);
			return 2;
		}
		const id = ctx.positionals[1];
		if (!id) {
			ctx.stderr(
				renderError(new Error("Usage: autorag automate run <id> [--event <type>:<path>]"), { json: ctx.json }),
			);
			return 2;
		}

		const automations = loadAutomations();
		const automation = automations.find((item) => item.id === id);
		if (!automation) {
			ctx.stderr(renderError(new AutomationConfigError(`Unknown automation id: "${id}"`), { json: ctx.json }));
			return 2;
		}

		const specs = ctx.repeatedFlags?.event ?? (typeof ctx.flags.event === "string" ? [ctx.flags.event] : []);
		const supplied = specs.map((spec) => parseEventSpec(spec, ctx.cwd));
		const matched = supplied.filter((ev) => eventMatchesAnyRoot(automation, ev));
		if (supplied.length > 0 && matched.length === 0) {
			ctx.stderr(
				renderError(
					new AutomationConfigError(
						`None of the ${supplied.length} --event value(s) matched automation "${id}" (paths/events/include/exclude)`,
					),
					{ json: ctx.json },
				),
			);
			return 2;
		}

		const { runRule } = await import("../../automation/dispatch.ts");
		const record = await runRule(automation, matched);
		const ok = record.exitCode === 0 && !record.timedOut && record.error === undefined;
		if (ctx.json) {
			ctx.stdout(
				JSON.stringify({
					ok,
					...record,
					matchedEvents: matched.length,
					ignoredEvents: supplied.length - matched.length,
				}),
			);
		} else {
			const status = record.timedOut
				? "timed out"
				: record.error
					? `error (${record.error})`
					: `exit ${record.exitCode}`;
			ctx.stdout(`automate run ${id}: ${status} (${record.durationMs}ms, events=${matched.length})`);
			if (record.stdout.trim()) ctx.stdout(record.stdout.trimEnd());
			if (record.stderr.trim()) ctx.stderr(record.stderr.trimEnd());
		}
		return ok ? 0 : 1;
	} catch (error) {
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		return error instanceof AutomationConfigError ? 2 : 1;
	}
}
