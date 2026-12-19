import { resultTimeMs } from "../retrieval/time-window.ts";
import type {
	RetrievalDiagnostic,
	RetrievalOptions,
	RetrievalResult,
	RetrievalUnsearchedSurface,
	RetrievalWindowReport,
} from "../retrieval/types.ts";
import type { RetroPeriod } from "./periods.ts";

export const DEFAULT_RETRO_PROBES: readonly string[] = [
	"회의 미팅 스크럼 meeting standup",
	"고객 고객사 요청 client customer request",
	"작업 개발 구현 task implementation",
	"버그 오류 장애 bug error incident",
	"리뷰 피드백 review feedback",
	"배포 릴리스 deploy release",
	"문서 보고서 자료 document report",
	"결정 합의 decision agreed",
	"일정 마감 deadline schedule",
	"할 일 후속 조치 TODO follow-up",
];

export const DEFAULT_RETRO_LIFE_PROBES: readonly string[] = [
	"회의 미팅 meeting",
	"프로젝트 작업 project work",
	"여행 trip travel",
	"약속 일정 plan schedule",
	"공부 배운 것 study learned",
	"구매 주문 order purchase",
	"생일 축하 celebration",
	"문제 이슈 problem issue",
	"결정 decision",
	"사진 photo",
];

export const RETRO_TOPICS = ["work", "life"] as const;

export type RetroTopics = (typeof RETRO_TOPICS)[number];

export class RetroTopicsError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "RetroTopicsError";
	}
}

export function parseRetroTopics(value: string | boolean | undefined): RetroTopics {
	if (value === undefined) return "work";
	const topics = RETRO_TOPICS.find((candidate) => candidate === value);
	if (topics === undefined) {
		throw new RetroTopicsError(`Invalid --topics value: "${String(value)}". Use one of: ${RETRO_TOPICS.join(", ")}.`);
	}
	return topics;
}

export function defaultRetroProbes(topics: RetroTopics): readonly string[] {
	return topics === "life" ? DEFAULT_RETRO_LIFE_PROBES : DEFAULT_RETRO_PROBES;
}

export const DEFAULT_RETRO_PROBE_TOP_K = 20;

export const DEFAULT_RETRO_PERIOD_EVIDENCE_LIMIT = 30;

export const DEFAULT_RETRO_PROBE_CONCURRENCY = 4;

export type RetroRetriever = (
	query: string,
	options: RetrievalOptions,
) => Promise<{
	results: RetrievalResult[];
	diagnostics: RetrievalDiagnostic[];
	unsearched: RetrievalUnsearchedSurface[];
	window?: RetrievalWindowReport;
}>;

export interface RetroEvidence {
	readonly ref: string;
	readonly id: string;
	readonly source: string;
	readonly method: string;
	readonly timeMs: number;
	readonly score: number;
	readonly content: string;
	readonly title?: string;
	readonly fromDatasource: boolean;
}

export interface RetroPeriodEvidence {
	readonly period: RetroPeriod;
	readonly evidence: readonly RetroEvidence[];
	readonly untimed: number;
}

export interface RetroCollection {
	readonly periods: readonly RetroPeriodEvidence[];
	readonly diagnostics: readonly RetrievalDiagnostic[];
	readonly unsearched: readonly RetrievalUnsearchedSurface[];
}

export interface CollectRetroEvidenceInput {
	readonly retrieve: RetroRetriever;
	readonly periods: readonly RetroPeriod[];
	readonly probes?: readonly string[];
	readonly probeTopK?: number;
	readonly periodEvidenceLimit?: number;
	readonly probeConcurrency?: number;
	readonly scope?: string;
	readonly signal?: AbortSignal;
	readonly onPeriod?: (period: RetroPeriod, index: number) => void;
}

type Candidate = Omit<RetroEvidence, "ref">;

function methodOf(result: RetrievalResult): string {
	return typeof result.metadata.method === "string" ? result.metadata.method : "unknown";
}

function diagnosticKey(diagnostic: RetrievalDiagnostic): string {
	return `${diagnostic.code}\u0000${diagnostic.source ?? ""}\u0000${diagnostic.message}`;
}

function unsearchedKey(entry: RetrievalUnsearchedSurface): string {
	return `${entry.surface}\u0000${[...entry.methods].sort().join(",")}`;
}

async function mapWithConcurrency<T, R>(
	items: readonly T[],
	limit: number,
	task: (item: T) => Promise<R>,
): Promise<R[]> {
	const results = new Array<R>(items.length);
	let next = 0;
	const worker = async (): Promise<void> => {
		while (next < items.length) {
			const index = next++;
			results[index] = await task(items[index] as T);
		}
	};
	await Promise.all(Array.from({ length: Math.max(1, Math.min(limit, items.length)) }, worker));
	return results;
}

function evidenceKey(result: RetrievalResult): string {
	return `${result.source}\u0000${result.id}`;
}

export async function collectRetroEvidence(input: CollectRetroEvidenceInput): Promise<RetroCollection> {
	const probes = input.probes ?? DEFAULT_RETRO_PROBES;
	const probeTopK = input.probeTopK ?? DEFAULT_RETRO_PROBE_TOP_K;
	const limit = input.periodEvidenceLimit ?? DEFAULT_RETRO_PERIOD_EVIDENCE_LIMIT;
	const concurrency = input.probeConcurrency ?? DEFAULT_RETRO_PROBE_CONCURRENCY;
	const diagnostics = new Map<string, RetrievalDiagnostic>();
	const unsearched = new Map<string, RetrievalUnsearchedSurface>();
	const periods: RetroPeriodEvidence[] = [];
	let nextRef = 1;

	for (const [index, period] of input.periods.entries()) {
		input.onPeriod?.(period, index);
		const candidates = new Map<string, Candidate>();
		let untimed = 0;
		const responses = await mapWithConcurrency(probes, concurrency, (probe) => {
			input.signal?.throwIfAborted();
			return input.retrieve(probe, {
				topK: probeTopK,
				since: period.since,
				until: period.until,
				...(input.scope === undefined ? {} : { scope: input.scope }),
				...(input.signal === undefined ? {} : { signal: input.signal }),
			});
		});
		for (const response of responses) {
			for (const diagnostic of response.diagnostics) diagnostics.set(diagnosticKey(diagnostic), diagnostic);
			for (const entry of response.unsearched) {
				const key = unsearchedKey(entry);
				if (!unsearched.has(key)) unsearched.set(key, entry);
			}
			untimed = Math.max(untimed, response.window?.untimed ?? 0);
			for (const result of response.results) {
				const timeMs = resultTimeMs(result);
				if (timeMs === undefined || timeMs < period.since || timeMs >= period.until) continue;
				const key = evidenceKey(result);
				const existing = candidates.get(key);
				if (existing !== undefined && existing.score >= result.score) continue;
				const title = typeof result.metadata.title === "string" ? result.metadata.title.trim() : "";
				candidates.set(key, {
					id: result.id,
					source: result.source,
					method: methodOf(result),
					timeMs,
					score: result.score,
					content: result.content,
					...(title.length > 0 ? { title } : {}),
					fromDatasource: typeof result.metadata.datasourceId === "string",
				});
			}
		}
		const kept = [...candidates.values()]
			.sort((a, b) => b.score - a.score)
			.slice(0, limit)
			.sort((a, b) => a.timeMs - b.timeMs || a.source.localeCompare(b.source));
		const evidence = kept.map((candidate) => ({ ref: `e${nextRef++}`, ...candidate }));
		periods.push({ period, evidence, untimed });
	}

	return { periods, diagnostics: [...diagnostics.values()], unsearched: [...unsearched.values()] };
}
