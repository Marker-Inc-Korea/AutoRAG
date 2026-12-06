export class SharedExclusiveQueue {
	private sharedSinceExclusive: Promise<unknown>[] = [];
	private lastExclusive: Promise<unknown> = Promise.resolve();

	shared<T>(task: () => Promise<T>): Promise<T> {
		const run = this.lastExclusive.then(task);
		const settled = run.then(
			() => undefined,
			() => undefined,
		);
		this.sharedSinceExclusive.push(settled);
		return run;
	}

	exclusive<T>(task: () => Promise<T>): Promise<T> {
		const earlier = Promise.all([this.lastExclusive, ...this.sharedSinceExclusive]);
		const run = earlier.then(task);
		const settled = run.then(
			() => undefined,
			() => undefined,
		);
		this.sharedSinceExclusive = [];
		this.lastExclusive = settled;
		return run;
	}
}
