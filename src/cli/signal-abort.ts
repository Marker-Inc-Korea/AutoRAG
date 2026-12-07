export const SIGNAL_EXIT_CODES = { SIGINT: 130, SIGTERM: 143 } as const;

export type StopSignal = keyof typeof SIGNAL_EXIT_CODES;

export interface SignalAbort {
	readonly signal: AbortSignal;
	readonly received: StopSignal | undefined;
	dispose(): void;
}

export function abortOnSignal(): SignalAbort {
	const controller = new AbortController();
	let received: StopSignal | undefined;
	const listeners = (Object.keys(SIGNAL_EXIT_CODES) as StopSignal[]).map((name) => {
		const listener = (): void => {
			received ??= name;
			controller.abort(new Error(`Interrupted by ${name}.`));
		};
		process.on(name, listener);
		return { name, listener };
	});
	return {
		signal: controller.signal,
		get received() {
			return received;
		},
		dispose() {
			for (const { name, listener } of listeners) process.off(name, listener);
		},
	};
}
