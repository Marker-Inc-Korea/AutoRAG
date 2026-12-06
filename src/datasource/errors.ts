export interface DatasourceCliFailure {
	readonly reason: string;
	readonly stderr?: string;
	readonly stdout?: string;
	readonly code?: number | null;
}

export class DatasourceCliError extends Error {
	readonly datasourceId: string;
	readonly command: string;
	readonly reason: string;
	readonly stderr: string;
	readonly code: number | null;

	constructor(datasourceId: string, command: string, failure: DatasourceCliFailure) {
		const stderr = (failure.stderr ?? "").trim();
		const detail = stderr.length > 0 ? stderr : (failure.stdout ?? "").trim();
		const exit = failure.code === undefined || failure.code === null ? "no exit code" : `exit code ${failure.code}`;
		super(`${datasourceId} ${command} failed (${failure.reason}, ${exit})${detail.length > 0 ? `: ${detail}` : ""}`);
		this.name = "DatasourceCliError";
		this.datasourceId = datasourceId;
		this.command = command;
		this.reason = failure.reason;
		this.stderr = stderr;
		this.code = failure.code ?? null;
	}
}

export function datasourceCliError(
	datasourceId: string,
	command: string,
	failure: DatasourceCliFailure,
): DatasourceCliError {
	return new DatasourceCliError(datasourceId, command, failure);
}
