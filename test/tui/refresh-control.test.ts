import { describe, expect, it, vi } from "vitest";
import type { AutoRAGRefreshOptions, AutoRAGRefreshResult } from "../../src/agent/agent.ts";
import type { FolderState, IndexReading } from "../../src/tui/contract.ts";
import { RefreshControl } from "../../src/tui/refresh-control.ts";

const idle: IndexReading = { progress: undefined, ownerAlive: false, indexBuilt: true, engineMissing: false };
const owned: IndexReading = {
	...idle,
	ownerAlive: true,
	progress: {
		version: 1,
		runId: "other",
		pid: 1,
		state: "running",
		phase: "parsed",
		startedAt: "2026-12-27T00:00:00.000Z",
		updatedAt: "2026-12-27T00:00:00.000Z",
	},
};

function deferred(): { readonly promise: Promise<void>; readonly resolve: () => void } {
	let resolve: () => void = () => undefined;
	const promise = new Promise<void>((done) => {
		resolve = done;
	});
	return { promise, resolve };
}

function setup() {
	const work = deferred();
	const search = deferred();
	const state = {
		folders: [{ path: "/docs", available: true }] as FolderState[],
		reading: idle,
		searching: false,
	};
	const refresh = vi.fn(async (options: AutoRAGRefreshOptions) => {
		await Promise.race([
			work.promise,
			new Promise((_resolve, reject) => {
				options.signal?.addEventListener("abort", () => reject(options.signal?.reason));
			}),
		]);
		return {} as AutoRAGRefreshResult;
	});
	const onSettled = vi.fn();
	const control = new RefreshControl(
		{
			folders: () => state.folders,
			readIndex: () => state.reading,
			searchRunning: () => state.searching,
			whenIdle: () => search.promise,
			refresh,
		},
		onSettled,
	);
	return { control, state, refresh, onSettled, work, search };
}

describe("RefreshControl", () => {
	it("starts once for two quick starts and can start again after settling", async () => {
		const { control, refresh, onSettled, work } = setup();
		expect(control.start()).toBe("started");
		expect(control.start()).toBe("already-running");
		expect(refresh).toHaveBeenCalledTimes(1);
		work.resolve();
		await vi.waitFor(() => expect(onSettled).toHaveBeenCalledTimes(1));
		expect(onSettled.mock.calls[0]?.[0]).toBeUndefined();
		expect(control.start()).toBe("started");
	});

	it("refuses while another live process indexes", () => {
		const { control, state, refresh } = setup();
		state.reading = owned;
		expect(control.start()).toBe("already-running");
		expect(refresh).not.toHaveBeenCalled();
		state.reading = { ...owned, ownerAlive: false };
		expect(control.start()).toBe("started");
	});

	it("refuses while a configured folder is missing", () => {
		const { control, state, refresh } = setup();
		state.folders = [...state.folders, { path: "/usb", available: false }];
		expect(control.start()).toBe("missing-folders");
		expect(refresh).not.toHaveBeenCalled();
	});

	it("waits for a running search", async () => {
		const { control, state, refresh, search } = setup();
		state.searching = true;
		expect(control.start()).toBe("queued");
		expect(control.start()).toBe("queued");
		expect(refresh).not.toHaveBeenCalled();
		state.searching = false;
		search.resolve();
		await vi.waitFor(() => expect(refresh).toHaveBeenCalledTimes(1));
		expect(control.start()).toBe("already-running");
	});

	it("checks the guards again after waiting", async () => {
		const { control, state, refresh, search, onSettled } = setup();
		state.searching = true;
		control.start();
		state.reading = owned;
		search.resolve();
		await vi.waitFor(() => expect(onSettled).toHaveBeenCalledTimes(1));
		expect(onSettled.mock.calls[0]?.[0]).toBeInstanceOf(Error);
		expect(refresh).not.toHaveBeenCalled();
	});

	it("stops a running and a queued refresh without reporting a failure", async () => {
		const running = setup();
		expect(running.control.stop()).toBe("nothing-to-stop");
		running.control.start();
		expect(running.control.stop()).toBe("stopped");
		await vi.waitFor(() => expect(running.onSettled).toHaveBeenCalledTimes(1));
		expect(running.onSettled.mock.calls[0]?.[0]).toBeUndefined();
		expect(running.control.stop()).toBe("nothing-to-stop");

		const queued = setup();
		queued.state.searching = true;
		queued.control.start();
		expect(queued.control.stop()).toBe("stopped");
		await vi.waitFor(() => expect(queued.onSettled).toHaveBeenCalledTimes(1));
		queued.search.resolve();
		await Promise.resolve();
		expect(queued.refresh).not.toHaveBeenCalled();
	});

	it("reports a real failure", async () => {
		const { control, refresh, onSettled } = setup();
		const failure = new Error("disk full");
		refresh.mockRejectedValueOnce(failure);
		control.start();
		await vi.waitFor(() => expect(onSettled).toHaveBeenCalledWith(failure));
	});

	it("aborts on dispose, waits for the refresh to end and refuses new work", async () => {
		const { control, refresh, onSettled } = setup();
		control.start();
		await control.dispose();
		expect(refresh.mock.calls[0]?.[0].signal?.aborted).toBe(true);
		expect(onSettled).not.toHaveBeenCalled();
		expect(control.start()).toBe("stopped");
		expect(refresh).toHaveBeenCalledTimes(1);
		await control.dispose();
	});
});
