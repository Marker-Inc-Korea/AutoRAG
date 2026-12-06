import type { ExtensionAPI, ExtensionFactory, SessionEntry } from "@earendil-works/pi-coding-agent";
import {
	CITATION_NUMBERS_ENTRY_TYPE,
	type CitationNumberEntry,
	type CitationNumbers,
	highestCitationNumber,
	parseCitationNumberEntries,
} from "./citation-numbers.ts";
import {
	CONVERSATION_QUERIES_ENTRY_TYPE,
	type ConversationQueries,
	parseQueryEntries,
} from "./conversation-queries.ts";
import {
	EVIDENCE_ENTRY_TYPE,
	type EvidenceLedger,
	highestOrdinal,
	type LedgerEntry,
	parseLedgerEntries,
} from "./evidence-ledger.ts";

interface SessionEntries {
	getBranch(): SessionEntry[];
	getEntries(): SessionEntry[];
}

export function restoreConversationState(
	ledger: EvidenceLedger,
	numbers: CitationNumbers,
	queries: ConversationQueries,
	session: SessionEntries,
): void {
	const branchIds = new Set(session.getBranch().map((entry) => entry.id));
	const onBranch: LedgerEntry[] = [];
	const numbersOnBranch: CitationNumberEntry[] = [];
	const queriesOnBranch: string[] = [];
	let highest = 0;
	let highestNumber = 0;
	for (const entry of session.getEntries()) {
		if (entry.type !== "custom") continue;
		if (entry.customType === EVIDENCE_ENTRY_TYPE) {
			const saved = parseLedgerEntries(entry.data);
			highest = Math.max(highest, highestOrdinal(saved));
			if (branchIds.has(entry.id)) onBranch.push(...saved);
		} else if (entry.customType === CITATION_NUMBERS_ENTRY_TYPE) {
			const saved = parseCitationNumberEntries(entry.data);
			highestNumber = Math.max(highestNumber, highestCitationNumber(saved));
			if (branchIds.has(entry.id)) numbersOnBranch.push(...saved);
		} else if (entry.customType === CONVERSATION_QUERIES_ENTRY_TYPE && branchIds.has(entry.id)) {
			queriesOnBranch.push(...parseQueryEntries(entry.data));
		}
	}
	ledger.restore(onBranch, highest);
	numbers.restore(numbersOnBranch, highestNumber);
	queries.restore(queriesOnBranch);
}

export function createEvidencePersistence(
	ledger: EvidenceLedger,
	numbers: CitationNumbers,
	queries: ConversationQueries,
): ExtensionFactory {
	return (pi: ExtensionAPI) => {
		const save = (): void => {
			const entries = ledger.takeUnsaved();
			if (entries.length > 0) pi.appendEntry(EVIDENCE_ENTRY_TYPE, { entries });
		};
		numbers.setSink((entries) => pi.appendEntry(CITATION_NUMBERS_ENTRY_TYPE, { entries }));
		queries.setSink((entries) => pi.appendEntry(CONVERSATION_QUERIES_ENTRY_TYPE, { entries }));
		pi.on("tool_execution_end", save);
		pi.on("turn_end", save);
		pi.on("agent_end", save);
		pi.on("session_start", (_event, ctx) => restoreConversationState(ledger, numbers, queries, ctx.sessionManager));
		pi.on("session_tree", (_event, ctx) => restoreConversationState(ledger, numbers, queries, ctx.sessionManager));
	};
}
