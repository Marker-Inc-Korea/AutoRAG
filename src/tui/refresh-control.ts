import type { TerminalHost } from "./contract.ts";

export type RefreshOutcome =
	"started" | "queued" | "already-running" | "missing-folders" | "stopped" | "nothing-to-stop";

type RefreshHost = Pick<TerminalHost, "folders" | "refresh" | "searchRunning" | "whenIdle" | "readIndex">;

interface ActiveRefresh {
	readonly controller: AbortController;
	readonly settled: Promise<void>;
	waiting: boolean;
}

function untilAborted(signal: AbortSignal): Promise<void> {
	return new Promise((resolve) => {
		signal.addEventListener("abort", () => resolve(), { once: true });
	});
}

export class RefreshControl {
	private readonly host: RefreshHost;
	private readonly onSettled: (error?: unknown) => void;
	private active: ActiveRefresh | undefined;
	private disposed = false;

	constructor(host: RefreshHost, onSettled: (error?: unknown) => void) {
		this.host = host;
		this.onSettled = onSettled;
	}

	start(): RefreshOutcome {
		if (this.disposed) return "stopped";
		if (this.active !== undefined) return this.active.waiting ? "queued" : "already-running";
		const obstacle = this.obstacle();
		if (obstacle !== undefined) return obstacle;
		const waiting = this.host.searchRunning();
		const controller = new AbortController();
		let settle: () => void = () => undefined;
		const settled = new Promise<void>((resolve) => {
			settle = resolve;
		});
		const active: ActiveRefresh = { controller, settled, waiting };
		this.active = active;
		void this.run(active).then((error) => {
			this.active = undefined;
			settle();
			if (!this.disposed) this.onSettled(error);
		});
		return waiting ? "queued" : "started";
	}

	stop(): RefreshOutcome {
		if (this.active === undefined) return "nothing-to-stop";
		this.active.controller.abort();
		return "stopped";
	}

	async dispose(): Promise<void> {
		this.disposed = true;
		const active = this.active;
		active?.controller.abort();
		await active?.settled;
	}

	private obstacle(): "already-running" | "missing-folders" | undefined {
		if (this.host.folders().some((folder) => !folder.available)) return "missing-folders";
		const { progress, ownerAlive } = this.host.readIndex();
		return progress?.state === "running" && ownerAlive ? "already-running" : undefined;
	}

	private async run(active: ActiveRefresh): Promise<unknown> {
		const { signal } = active.controller;
		try {
			if (active.waiting) {
				await Promise.race([this.host.whenIdle(), untilAborted(signal)]);
				if (signal.aborted) return undefined;
				active.waiting = false;
				const obstacle = this.obstacle();
				if (obstacle !== undefined) throw new Error(`Refresh not started: ${obstacle}`);
			}
			await this.host.refresh({ signal });
			return undefined;
		} catch (error) {
			return signal.aborted ? undefined : error;
		}
	}
}
