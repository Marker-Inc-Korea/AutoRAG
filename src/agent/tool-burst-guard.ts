export interface ToolBurstGuardOptions {
	readonly maxCalls: number;
	readonly windowMs: number;
}

export const DEFAULT_TOOL_BURST_GUARD: ToolBurstGuardOptions = { maxCalls: 60, windowMs: 60_000 };

export class ToolBurstGuard {
	private readonly options: ToolBurstGuardOptions | undefined;
	private readonly calls = new Map<string, number[]>();

	constructor(options: ToolBurstGuardOptions | false = DEFAULT_TOOL_BURST_GUARD) {
		if (options !== false) {
			if (!Number.isInteger(options.maxCalls) || options.maxCalls <= 0) {
				throw new Error("toolCallBurstGuard.maxCalls must be a positive integer");
			}
			if (!Number.isFinite(options.windowMs) || options.windowMs <= 0) {
				throw new Error("toolCallBurstGuard.windowMs must be a positive finite number");
			}
		}
		this.options = options === false ? undefined : options;
	}

	record(tool: string, now: number = Date.now()): boolean {
		if (this.options === undefined) return false;
		const { maxCalls, windowMs } = this.options;
		const recent = (this.calls.get(tool) ?? []).filter((at) => now - at < windowMs);
		recent.push(now);
		this.calls.set(tool, recent);
		return recent.length >= maxCalls;
	}

	reset(): void {
		this.calls.clear();
	}
}
