import type { SourceVersion } from "../retrieval/source-provenance.ts";

export interface JudgedEvidenceRecord {
	readonly id: string;
	readonly sessionId: string;
	readonly conversationId: string;
	readonly question: string;
	readonly searchQuery: string;
	readonly method: string;
	readonly source: string;
	readonly stableEvidenceId: string;
	readonly resultNumber: number;
	readonly title: string;
	readonly excerpt: string;
	readonly probability: number;
	readonly createdAt: number;
	readonly sourceVersion?: SourceVersion;
}

export const EVIDENCE_SUPPORT_THRESHOLD = 0.7;
