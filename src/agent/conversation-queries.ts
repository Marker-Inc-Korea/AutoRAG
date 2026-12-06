import { Type } from "typebox";
import { Value } from "typebox/value";

export const CONVERSATION_QUERIES_ENTRY_TYPE = "autorag.queries";

const persistedQueriesSchema = Type.Object({ entries: Type.Array(Type.Unknown()) });

export function parseQueryEntries(data: unknown): string[] {
	if (!Value.Check(persistedQueriesSchema, data)) return [];
	return data.entries.filter((entry): entry is string => typeof entry === "string");
}

export class ConversationQueries {
	private queries: string[] = [];
	private unsaved: string[] = [];
	private sink: ((entries: string[]) => void) | undefined;

	add(query: string): void {
		this.queries.push(query);
		this.unsaved.push(query);
	}

	all(): readonly string[] {
		return this.queries;
	}

	setSink(sink: ((entries: string[]) => void) | undefined): void {
		this.sink = sink;
	}

	flush(): void {
		if (this.sink === undefined || this.unsaved.length === 0) return;
		const entries = this.unsaved;
		this.unsaved = [];
		this.sink(entries);
	}

	restore(queries: readonly string[]): void {
		this.queries = [...queries];
		this.unsaved = [];
	}

	reset(): void {
		this.restore([]);
	}
}
