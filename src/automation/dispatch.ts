import { cpus, totalmem } from "node:os";
import { type Automation, type AutomationEvent, filterSafeAutomationEvents } from "./config.ts";
import { type AutomationRunRecord, type RunAutomationOptions, runAutomation } from "./run.ts";
import type { RunAgentAutomationOptions } from "./run-agent.ts";

export const AGENT_RUN_CONCURRENCY = 1;

const GIB = 1024 ** 3;

export function resolveShellRunConcurrency(
	totalMemoryBytes: number = totalmem(),
	cpuCount: number = cpus().length,
): number {
	return totalMemoryBytes <= 8 * GIB || cpuCount <= 4 ? 2 : 4;
}

class ConcurrencyGate {
	private readonly limit: () => number;
	private active = 0;
	private readonly waiting: Array<() => void> = [];

	constructor(limit: () => number) {
		this.limit = limit;
	}

	async acquire(): Promise<() => void> {
		const cap = Math.max(1, this.limit());
		if (this.active >= cap) {
			await new Promise<void>((resolve) => this.waiting.push(resolve));
		} else {
			this.active += 1;
		}
		return () => {
			const next = this.waiting.shift();
			if (next === undefined) this.active -= 1;
			else next();
		};
	}
}

const agentGate = new ConcurrencyGate(() => AGENT_RUN_CONCURRENCY);
const shellGate = new ConcurrencyGate(() => resolveShellRunConcurrency());

export type RunRuleOptions = RunAutomationOptions & RunAgentAutomationOptions;

export async function runRule(
	automation: Automation,
	events: readonly AutomationEvent[],
	options: RunRuleOptions = {},
): Promise<AutomationRunRecord> {
	const safeEvents = filterSafeAutomationEvents(events, automation.paths);
	if (events.length > 0 && safeEvents.length === 0) {
		return {
			id: automation.id,
			startedAt: new Date().toISOString(),
			durationMs: 0,
			eventCount: 0,
			filesOverflow: false,
			exitCode: 0,
			signal: null,
			timedOut: false,
			stdout: "",
			stderr: "",
		};
	}
	if (automation.agent === undefined) {
		const release = await shellGate.acquire();
		try {
			return await runAutomation(automation, safeEvents, options);
		} finally {
			release();
		}
	}
	const release = await agentGate.acquire();
	try {
		const { runAgentAutomation } = await import("./run-agent.ts");
		return await runAgentAutomation(automation, safeEvents, options);
	} finally {
		release();
	}
}
