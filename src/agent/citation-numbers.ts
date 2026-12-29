import { type Static, Type } from "typebox";
import { Value } from "typebox/value";

export const CITATION_NUMBERS_ENTRY_TYPE = "autorag.citation-numbers";

const citationNumberEntrySchema = Type.Object({
	source: Type.String(),
	number: Type.Integer({ minimum: 1 }),
});

export type CitationNumberEntry = Static<typeof citationNumberEntrySchema>;

const persistedCitationNumbersSchema = Type.Object({ entries: Type.Array(Type.Unknown()) });

export function parseCitationNumberEntries(data: unknown): CitationNumberEntry[] {
	if (!Value.Check(persistedCitationNumbersSchema, data)) return [];
	return data.entries.filter((entry): entry is CitationNumberEntry => Value.Check(citationNumberEntrySchema, entry));
}

export function highestCitationNumber(entries: readonly CitationNumberEntry[]): number {
	let highest = 0;
	for (const entry of entries) highest = Math.max(highest, entry.number);
	return highest;
}

export class CitationNumbers {
	private readonly bySource = new Map<string, number>();
	private unsaved: CitationNumberEntry[] = [];
	private sink: ((entries: CitationNumberEntry[]) => void) | undefined;
	private lastNumber = 0;

	numberFor(source: string): number {
		const key = source.normalize("NFC");
		const known = this.bySource.get(key);
		if (known !== undefined) return known;
		const number = ++this.lastNumber;
		this.bySource.set(key, number);
		this.unsaved.push({ source, number });
		return number;
	}

	peek(source: string): number | undefined {
		return this.bySource.get(source.normalize("NFC"));
	}

	get nextNumber(): number {
		return this.lastNumber + 1;
	}

	clear(): void {
		this.bySource.clear();
		this.unsaved = [];
	}

	reset(): void {
		this.clear();
		this.lastNumber = 0;
	}

	takeUnsaved(): CitationNumberEntry[] {
		const entries = this.unsaved;
		this.unsaved = [];
		return entries;
	}

	setSink(sink: ((entries: CitationNumberEntry[]) => void) | undefined): void {
		this.sink = sink;
	}

	flush(): void {
		if (this.sink === undefined || this.unsaved.length === 0) return;
		this.sink(this.takeUnsaved());
	}

	restore(entries: readonly CitationNumberEntry[], numberFloor = 0): void {
		this.clear();
		for (const entry of entries) this.bySource.set(entry.source.normalize("NFC"), entry.number);
		this.lastNumber = Math.max(this.lastNumber, numberFloor, highestCitationNumber(entries));
	}
}
