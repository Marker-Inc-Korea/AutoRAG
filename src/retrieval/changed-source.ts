import type { RetrievalChangedSource, RetrievalDiagnostic } from "./types.ts";

export function mergeChangedSources(
	into: Map<string, RetrievalChangedSource>,
	changed: readonly RetrievalChangedSource[],
): void {
	for (const entry of changed) into.set(`${entry.sourcePath}\0${entry.outcome}\0${entry.reason ?? ""}`, entry);
}

export function changedSourceDiagnostic(
	method: string,
	changed: readonly RetrievalChangedSource[],
): RetrievalDiagnostic {
	const count = (outcome: RetrievalChangedSource["outcome"]): number =>
		changed.filter((entry) => entry.outcome === outcome).length;
	const listed = changed
		.map((entry) => {
			const detail = [entry.outcome, entry.reason, entry.error].filter((part) => part !== undefined).join(": ");
			return `${entry.sourcePath} (${detail})`;
		})
		.join(", ");
	return {
		code: "retrieval-source-changed",
		severity: count("kept") > 0 ? "warning" : "info",
		message: `Retrieval method "${method}" returned hits whose source file changed since the last refresh. Source files by outcome: ${count("reread")} re-read from the current source, ${count("unchanged")} still present as indexed, ${count("removed")} with a passage dropped because it is gone, ${count("kept")} kept as indexed. Refresh the index to rank against the current content: ${listed}`,
		source: method,
		reason: listed,
	};
}
