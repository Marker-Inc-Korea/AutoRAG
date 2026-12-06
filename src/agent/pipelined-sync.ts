import type { ParsedMirrorBatch, ParsedMirrorBatchOutcome } from "../mirror/sync.ts";

export interface PipelinedSyncRun {
	readonly index: number;
	readonly virtualPaths: readonly string[];
}

export interface PipelinedSyncOptions {
	readonly sync: (run: PipelinedSyncRun) => Promise<ParsedMirrorBatchOutcome | undefined>;
}

export class PipelinedSync {
	readonly #sync: PipelinedSyncOptions["sync"];
	#covered: string[] = [];
	#dirty = false;
	#running: Promise<void> | undefined;
	#failure: { readonly error: unknown } | undefined;
	#stopped = false;
	#runs = 0;

	constructor(options: PipelinedSyncOptions) {
		this.#sync = options.sync;
	}

	async batch(
		batch: Pick<ParsedMirrorBatch, "virtualPaths" | "final">,
	): Promise<ParsedMirrorBatchOutcome | undefined> {
		this.#raise();
		this.#covered.push(...batch.virtualPaths);
		this.#dirty = true;
		if (!this.#stopped) this.#running ??= this.#loop();
		if (batch.final) await this.#running;
		this.#raise();
		return this.#stopped ? { stop: true } : undefined;
	}

	async settle(): Promise<void> {
		this.#stopped = true;
		await this.#running;
	}

	#raise(): void {
		if (this.#failure !== undefined) throw this.#failure.error;
	}

	async #loop(): Promise<void> {
		try {
			while (this.#dirty && !this.#stopped) {
				this.#dirty = false;
				const virtualPaths = this.#covered;
				this.#covered = [];
				this.#runs += 1;
				const outcome = await this.#sync({ index: this.#runs, virtualPaths });
				if (outcome?.stop === true) this.#stopped = true;
			}
		} catch (error) {
			this.#failure = { error };
		} finally {
			this.#running = undefined;
		}
	}
}
