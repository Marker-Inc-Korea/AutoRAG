import { type Automation, type AutomationEvent, filterSafeAutomationEvents } from "./config.ts";
import { type AutomationRunRecord, type RunAutomationOptions, runAutomation } from "./run.ts";
import { type RunAgentAutomationOptions, runAgentAutomation } from "./run-agent.ts";

export const AGENT_RUN_CONCURRENCY = 1;

let activeAgentRuns = 0;
const waiting: Array<() => void> = [];

async function acquireAgentSlot(): Promise<() => void> {
	if (activeAgentRuns >= AGENT_RUN_CONCURRENCY) {
		await new Promise<void>((resolve) => waiting.push(resolve));
	} else {
		activeAgentRuns += 1;
	}
	return () => {
		const next = waiting.shift();
		if (next === undefined) activeAgentRuns -= 1;
		else next();
	};
}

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
	if (automation.agent === undefined) return runAutomation(automation, safeEvents, options);
	const release = await acquireAgentSlot();
	try {
		return await runAgentAutomation(automation, safeEvents, options);
	} finally {
		release();
	}
}
