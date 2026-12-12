import { describe, expect, it } from "vitest";
import type { RetrievalOptions, RetrievalResult } from "../../src/retrieval/types.ts";
import {
	buildRetroReport,
	collectRetroEvidence,
	detectRetroLanguage,
	displayWidth,
	isDailyReport,
	isSingleDay,
	lastCompletedRange,
	parseRetroGranularity,
	parseRetroLanguage,
	parseRetroSummary,
	RETRO_MAX_HIGHLIGHTS,
	RETRO_MAX_NEXT,
	RETRO_MAX_PERIODS,
	RETRO_MAX_STORY_SENTENCES,
	RetroLanguageError,
	RetroPeriodError,
	type RetroRetriever,
	rangeLabel,
	renderBarChart,
	retroFileName,
	retroRepoFile,
	shortDay,
	sourceBars,
	sourceInsight,
	sourceKind,
	splitRetroPeriods,
	summarizeRetroPeriod,
	timeBars,
	timeInsight,
	todayRange,
} from "../../src/retro/index.ts";

const local = (year: number, month: number, day: number, hour = 0) => new Date(year, month - 1, day, hour).getTime();

function result(id: string, timeMs: number | undefined, score: number, source = `/docs/${id}.md`): RetrievalResult {
	return {
		id,
		content: `content of ${id}`,
		source,
		score,
		metadata: { method: "minsync", ...(timeMs === undefined ? {} : { sourceMtimeMs: timeMs }) },
	};
}

function retrieverFrom(byQuery: Record<string, readonly RetrievalResult[]>): {
	retrieve: RetroRetriever;
	calls: { query: string; options: RetrievalOptions }[];
} {
	const calls: { query: string; options: RetrievalOptions }[] = [];
	const retrieve: RetroRetriever = async (query, options) => {
		calls.push({ query, options });
		const results = (byQuery[query] ?? []).filter((item) => {
			const time = item.metadata.sourceMtimeMs;
			return typeof time === "number" && time >= (options.since ?? 0) && time < (options.until ?? Infinity);
		});
		return { results, diagnostics: [], unsearched: [] };
	};
	return { retrieve, calls };
}

describe("parseRetroGranularity", () => {
	it("defaults to month and accepts week", () => {
		expect(parseRetroGranularity(undefined)).toBe("month");
		expect(parseRetroGranularity("week")).toBe("week");
	});

	it("rejects unknown values", () => {
		expect(() => parseRetroGranularity("year")).toThrow(RetroPeriodError);
		expect(parseRetroGranularity("day")).toBe("day");
		expect(() => parseRetroGranularity(true)).toThrow(RetroPeriodError);
	});
});

describe("splitRetroPeriods", () => {
	it("splits a year into twelve calendar months", () => {
		const periods = splitRetroPeriods(local(2026, 1, 1), local(2027, 1, 1), "month");
		expect(periods.map((period) => period.label)).toEqual([
			"2026-01",
			"2026-02",
			"2026-03",
			"2026-04",
			"2026-05",
			"2026-06",
			"2026-07",
			"2026-08",
			"2026-09",
			"2026-10",
			"2026-11",
			"2026-12",
		]);
		expect(periods[1]).toEqual({ label: "2026-02", since: local(2026, 2, 1), until: local(2026, 3, 1) });
	});

	it("clips unaligned edges to the requested range", () => {
		const periods = splitRetroPeriods(local(2026, 3, 15), local(2026, 5, 10), "month");
		expect(periods.map((period) => [period.since, period.until])).toEqual([
			[local(2026, 3, 15), local(2026, 4, 1)],
			[local(2026, 4, 1), local(2026, 5, 1)],
			[local(2026, 5, 1), local(2026, 5, 10)],
		]);
	});

	it("splits weeks on Mondays", () => {
		const periods = splitRetroPeriods(local(2026, 12, 2), local(2026, 12, 21), "week");
		expect(periods.map((period) => period.label)).toEqual(["2026-12-02", "2026-12-07", "2026-12-14"]);
		expect(
			periods.every((period) => new Date(period.since).getDay() === 1 || period.since === local(2026, 12, 2)),
		).toBe(true);
	});

	it("rejects an empty range and too many periods", () => {
		expect(() => splitRetroPeriods(local(2026, 1, 1), local(2026, 1, 1), "month")).toThrow(RetroPeriodError);
		expect(() => splitRetroPeriods(local(2000, 1, 1), local(2000 + RETRO_MAX_PERIODS, 1, 1), "month")).toThrow(
			RetroPeriodError,
		);
	});
});

describe("collectRetroEvidence", () => {
	const periods = splitRetroPeriods(local(2026, 1, 1), local(2026, 3, 1), "month");

	it("runs every probe once per period with that period's window", async () => {
		const { retrieve, calls } = retrieverFrom({});
		await collectRetroEvidence({ retrieve, periods, probes: ["a", "b"], probeTopK: 7, scope: "local" });
		expect(
			calls.map((call) => [
				call.query,
				call.options.since,
				call.options.until,
				call.options.topK,
				call.options.scope,
			]),
		).toEqual([
			["a", local(2026, 1, 1), local(2026, 2, 1), 7, "local"],
			["b", local(2026, 1, 1), local(2026, 2, 1), 7, "local"],
			["a", local(2026, 2, 1), local(2026, 3, 1), 7, "local"],
			["b", local(2026, 2, 1), local(2026, 3, 1), 7, "local"],
		]);
	});

	it("dedupes across probes, buckets by date, orders chronologically, and numbers refs globally", async () => {
		const { retrieve } = retrieverFrom({
			a: [result("late-jan", local(2026, 1, 20), 0.4), result("feb", local(2026, 2, 3), 0.9)],
			b: [result("early-jan", local(2026, 1, 5), 0.5), result("late-jan", local(2026, 1, 20), 0.8)],
		});
		const collection = await collectRetroEvidence({ retrieve, periods, probes: ["a", "b"] });
		const shape = collection.periods.map((entry) => entry.evidence.map((item) => [item.ref, item.id, item.score]));
		expect(shape).toEqual([
			[
				["e1", "early-jan", 0.5],
				["e2", "late-jan", 0.8],
			],
			[["e3", "feb", 0.9]],
		]);
	});

	it("keeps only the highest-scoring evidence per period up to the limit", async () => {
		const { retrieve } = retrieverFrom({
			a: [
				result("low", local(2026, 1, 2), 0.1),
				result("high", local(2026, 1, 9), 0.9),
				result("mid", local(2026, 1, 5), 0.5),
			],
		});
		const collection = await collectRetroEvidence({
			retrieve,
			periods: periods.slice(0, 1),
			probes: ["a"],
			periodEvidenceLimit: 2,
		});
		expect(collection.periods[0].evidence.map((item) => item.id)).toEqual(["mid", "high"]);
	});

	it("drops undated results and results outside the period", async () => {
		const retrieve: RetroRetriever = async () => ({
			results: [
				result("undated", undefined, 1),
				result("outside", local(2025, 6, 1), 1),
				result("inside", local(2026, 1, 3), 1),
			],
			diagnostics: [],
			unsearched: [],
			window: { examined: 3, matched: 1, untimed: 1, ceilingHit: false, fetchDepth: 20 },
		});
		const collection = await collectRetroEvidence({ retrieve, periods: periods.slice(0, 1), probes: ["a"] });
		expect(collection.periods[0].evidence.map((item) => item.id)).toEqual(["inside"]);
		expect(collection.periods[0].untimed).toBe(1);
	});

	it("runs a period's probes concurrently up to the limit and keeps results independent of completion order", async () => {
		let active = 0;
		let peak = 0;
		const retrieve: RetroRetriever = async (query) => {
			active++;
			peak = Math.max(peak, active);
			await new Promise((resolve) => setTimeout(resolve, query === "a" ? 20 : 1));
			active--;
			return {
				results: [result(query, local(2026, 1, query === "a" ? 2 : 3), 1)],
				diagnostics: [],
				unsearched: [],
			};
		};
		const collection = await collectRetroEvidence({
			retrieve,
			periods: periods.slice(0, 1),
			probes: ["a", "b", "c", "d", "e"],
			probeConcurrency: 3,
		});
		expect(peak).toBe(3);
		expect(collection.periods[0].evidence.map((item) => item.id)).toEqual(["a", "b", "c", "d", "e"]);
	});

	it("keeps one unsearched entry per surface and methods even when the reason text differs", async () => {
		let call = 0;
		const retrieve: RetroRetriever = async () => ({
			results: [],
			diagnostics: [],
			unsearched: [{ surface: "notion", methods: ["notion-fts"], reason: `${++call} of ${call} excluded` }],
		});
		const collection = await collectRetroEvidence({ retrieve, periods, probes: ["a", "b", "c"] });
		expect(collection.unsearched).toHaveLength(1);
		expect(collection.unsearched[0]?.surface).toBe("notion");
	});

	it("dedupes diagnostics and unsearched surfaces across calls", async () => {
		const retrieve: RetroRetriever = async () => ({
			results: [],
			diagnostics: [{ code: "retrieval-method-failed", severity: "warning", message: "boom", source: "kakao" }],
			unsearched: [{ surface: "kakao", methods: ["kakao-bm25"], reason: "exit 1: boom" }],
		});
		const collection = await collectRetroEvidence({ retrieve, periods, probes: ["a", "b"] });
		expect(collection.diagnostics.map((d) => d.code)).toEqual(["retrieval-method-failed"]);
		expect(collection.unsearched.map((entry) => entry.surface)).toEqual(["kakao"]);
	});
});

describe("parseRetroSummary", () => {
	const refs = new Set(["e1", "e2"]);

	it("keeps highlights with valid citations and drops unknown citations", () => {
		const parsed = parseRetroSummary(
			'```json\n{"highlights":[{"text":"A","evidence":["e1","e9"]},{"text":"B","evidence":["[e2]"]}]}\n```',
			refs,
		);
		expect(parsed.highlights).toEqual([
			{ text: "A", citations: ["e1"] },
			{ text: "B", citations: ["e2"] },
		]);
		expect(parsed.droppedCitations).toBe(1);
		expect(parsed.droppedHighlights).toBe(0);
	});

	it("accepts citations as numbers, upper case ids, and comma-joined strings", () => {
		const parsed = parseRetroSummary(
			'{"highlights":[{"text":"A","evidence":[1]},{"text":"B","evidence":"E2, e1"}]}',
			refs,
		);
		expect(parsed.highlights).toEqual([
			{ text: "A", citations: ["e1"] },
			{ text: "B", citations: ["e2", "e1"] },
		]);
	});

	it("drops highlights without any supported citation", () => {
		const parsed = parseRetroSummary('{"highlights":[{"text":"A","evidence":["e7"]},{"text":"B"}]}', refs);
		expect(parsed.highlights).toEqual([]);
		expect(parsed.droppedHighlights).toBe(2);
	});

	it("caps the number of highlights", () => {
		const many = Array.from({ length: RETRO_MAX_HIGHLIGHTS + 2 }, (_, i) => ({ text: `h${i}`, evidence: ["e1"] }));
		const parsed = parseRetroSummary(JSON.stringify({ highlights: many }), refs);
		expect(parsed.highlights).toHaveLength(RETRO_MAX_HIGHLIGHTS);
		expect(parsed.droppedHighlights).toBe(2);
	});

	it("parses headline, story, and learned with the same citation rules", () => {
		const story = Array.from({ length: RETRO_MAX_STORY_SENTENCES + 1 }, (_, i) => ({
			text: `s${i}`,
			evidence: ["e2"],
		}));
		const parsed = parseRetroSummary(
			JSON.stringify({
				headline: { text: "H", evidence: ["e1"] },
				story,
				highlights: [],
				learned: [{ text: "L", evidence: ["e2"] }, { text: "unsupported" }],
			}),
			refs,
		);
		expect(parsed.headline).toEqual({ text: "H", citations: ["e1"] });
		expect(parsed.story).toHaveLength(RETRO_MAX_STORY_SENTENCES);
		expect(parsed.learned).toEqual([{ text: "L", citations: ["e2"] }]);
		expect(parsed.droppedHighlights).toBe(2);
	});

	it("omits a headline without a supported citation", () => {
		expect(parseRetroSummary('{"headline":{"text":"H","evidence":["e9"]}}', refs).headline).toBeUndefined();
	});

	it("returns nothing for a reply that is not JSON", () => {
		expect(parseRetroSummary("no json here", refs).highlights).toEqual([]);
	});
});

describe("summarizeRetroPeriod", () => {
	it("skips the model when a period has no evidence", async () => {
		let called = false;
		const summary = await summarizeRetroPeriod(
			async () => {
				called = true;
				return "{}";
			},
			{ label: "2026-01", since: local(2026, 1, 1), until: local(2026, 2, 1) },
			[],
		);
		expect(called).toBe(false);
		expect(summary.highlights).toEqual([]);
	});
});

describe("buildRetroReport", () => {
	it("marks the report as summarized only when summaries are given and attaches them by period", async () => {
		const periods = splitRetroPeriods(local(2026, 1, 1), local(2026, 2, 1), "month");
		const { retrieve } = retrieverFrom({ a: [result("x", local(2026, 1, 4), 1)] });
		const collection = await collectRetroEvidence({ retrieve, periods, probes: ["a"] });
		const base = {
			since: local(2026, 1, 1),
			until: local(2026, 2, 1),
			granularity: "month" as const,
			language: "en" as const,
			probes: ["a"],
			collection,
		};

		const plain = buildRetroReport(base);
		expect(plain.summarized).toBe(false);
		expect(plain.periods[0].evidence.map((item) => [item.ref, item.date])).toEqual([["e1", "2026-01-04"]]);

		const summarized = buildRetroReport({
			...base,
			summaries: new Map([
				[
					"2026-01",
					{
						story: [],
						highlights: [{ text: "X", citations: ["e1"] }],
						learned: [],
						next: [],
						droppedCitations: 0,
						droppedHighlights: 0,
					},
				],
			]),
		});
		expect(summarized.summarized).toBe(true);
		expect(summarized.language).toBe("en");
		expect(summarized.periods[0].highlights).toEqual([
			{ text: "X", citations: ["e1"], timeMs: local(2026, 1, 4), date: "2026-01-04" },
		]);
	});

	it("orders timeline highlights by their earliest cited evidence and keeps undated ones last", async () => {
		const periods = splitRetroPeriods(local(2026, 1, 1), local(2026, 2, 1), "month");
		const { retrieve } = retrieverFrom({
			a: [result("late", local(2026, 1, 20), 2), result("early", local(2026, 1, 3), 1)],
		});
		const collection = await collectRetroEvidence({ retrieve, periods, probes: ["a"] });
		const lateRef = collection.periods[0].evidence.find((item) => item.id === "late")?.ref ?? "";
		const earlyRef = collection.periods[0].evidence.find((item) => item.id === "early")?.ref ?? "";
		const report = buildRetroReport({
			since: local(2026, 1, 1),
			until: local(2026, 2, 1),
			granularity: "month",
			language: "ko",
			probes: ["a"],
			collection,
			summaries: new Map([
				[
					"2026-01",
					{
						story: [],
						highlights: [
							{ text: "none", citations: [] },
							{ text: "late", citations: [lateRef] },
							{ text: "early", citations: [lateRef, earlyRef] },
						],
						learned: [],
						next: [],
						droppedCitations: 0,
						droppedHighlights: 0,
					},
				],
			]),
		});
		expect(report.periods[0].highlights.map((entry) => [entry.text, entry.date])).toEqual([
			["early", "2026-01-03"],
			["late", "2026-01-20"],
			["none", undefined],
		]);
	});

	it("counts evidence by source kind and by day for a week", async () => {
		const periods = splitRetroPeriods(local(2026, 11, 30), local(2026, 12, 7), "week");
		const { retrieve } = retrieverFrom({
			a: [
				result("k1", local(2026, 11, 30, 9), 3, "/kakao/main/chunks/1"),
				result("k2", local(2026, 12, 2, 9), 2, "/kakao/main/chunks/2"),
				result("f1", local(2026, 12, 2, 10), 1, "/docs/f1.md"),
			],
		});
		const withDatasource: RetroRetriever = async (query, options) => {
			const found = await retrieve(query, options);
			return {
				...found,
				results: found.results.map((item) =>
					item.source.startsWith("/kakao/")
						? { ...item, metadata: { ...item.metadata, datasourceId: "kakao" } }
						: item,
				),
			};
		};
		const collection = await collectRetroEvidence({ retrieve: withDatasource, periods, probes: ["a"] });
		const report = buildRetroReport({
			since: local(2026, 11, 30),
			until: local(2026, 12, 7),
			granularity: "week",
			language: "ko",
			probes: ["a"],
			collection,
		});
		expect(report.periods[0].evidence.map((item) => item.kind).sort()).toEqual(["files", "kakao", "kakao"]);
		expect(sourceBars(report.periods[0].evidence, "ko").map((bar) => bar.count)).toEqual([2, 1]);
		expect(timeBars(report).map((bar) => [bar.unit, bar.count])).toEqual([
			["day", 1],
			["day", 0],
			["day", 2],
			["day", 0],
			["day", 0],
			["day", 0],
			["day", 0],
		]);
		expect(sourceBars(report.periods[0].evidence, "ko").map((bar) => bar.kind)).toEqual(["kakao", "files"]);
	});

	it("buckets a month by weeks and multiple periods by period", async () => {
		const month = splitRetroPeriods(local(2026, 11, 1), local(2026, 12, 1), "month");
		const { retrieve } = retrieverFrom({ a: [result("x", local(2026, 11, 9), 1)] });
		const collection = await collectRetroEvidence({ retrieve, periods: month, probes: ["a"] });
		const report = buildRetroReport({
			since: local(2026, 11, 1),
			until: local(2026, 12, 1),
			granularity: "month",
			language: "en",
			probes: ["a"],
			collection,
		});
		expect(timeBars(report).map((bar) => [bar.unit, bar.days, bar.count])).toEqual([
			["week", 7, 0],
			["week", 7, 1],
			["week", 7, 0],
			["week", 7, 0],
			["week", 2, 0],
		]);

		const weeks = splitRetroPeriods(local(2026, 11, 2), local(2026, 11, 16), "week");
		const weekly = buildRetroReport({
			since: local(2026, 11, 2),
			until: local(2026, 11, 16),
			granularity: "week",
			language: "en",
			probes: ["a"],
			collection: await collectRetroEvidence({ retrieve, periods: weeks, probes: ["a"] }),
		});
		expect(timeBars(weekly).map((bar) => [bar.unit, bar.count])).toEqual([
			["period", 0],
			["period", 1],
		]);
	});
});

describe("retro insights", () => {
	it("gives no interpretation without data", () => {
		expect(sourceInsight([], "ko")).toBeUndefined();
		expect(timeInsight([], true, "ko")).toBeUndefined();
		expect(
			timeInsight(
				[
					{ label: "a", count: 0, unit: "week", startMs: 0, days: 7 },
					{ label: "b", count: 0, unit: "week", startMs: 1, days: 7 },
				],
				true,
				"ko",
			),
		).toBeUndefined();
	});

	it("marks empty buckets with the rest label instead of a count", () => {
		const [line] = renderBarChart([{ label: "x", count: 0 }], 8, "rest");
		expect(line?.trim().split(/\s+/u)).toEqual(["x", "·", "rest"]);
	});
});

describe("daily work log", () => {
	it("splits days and resolves today and yesterday", () => {
		expect(
			splitRetroPeriods(local(2026, 12, 7), local(2026, 12, 10), "day").map((p) => [p.label, p.since, p.until]),
		).toEqual([
			["2026-12-07", local(2026, 12, 7), local(2026, 12, 8)],
			["2026-12-08", local(2026, 12, 8), local(2026, 12, 9)],
			["2026-12-09", local(2026, 12, 9), local(2026, 12, 10)],
		]);
		expect(todayRange(local(2026, 12, 12, 18))).toEqual({ since: local(2026, 12, 12), until: local(2026, 12, 13) });
		expect(lastCompletedRange("day", local(2026, 12, 12, 9))).toEqual({
			since: local(2026, 12, 11),
			until: local(2026, 12, 12),
		});
		expect(isSingleDay(local(2026, 12, 12), local(2026, 12, 13))).toBe(true);
		expect(isSingleDay(local(2026, 12, 12), local(2026, 12, 14))).toBe(false);
		expect(isSingleDay(local(2026, 12, 12, 9), local(2026, 12, 13))).toBe(false);
	});

	it("parses up-next items with the same citation rules", () => {
		const many = Array.from({ length: RETRO_MAX_NEXT + 1 }, (_, i) => ({ text: `n${i}`, evidence: ["e1"] }));
		const parsed = parseRetroSummary(
			JSON.stringify({ next: [...many, { text: "bad", evidence: ["e9"] }] }),
			new Set(["e1"]),
		);
		expect(parsed.next).toHaveLength(RETRO_MAX_NEXT);
		expect(parsed.droppedHighlights).toBe(2);
	});

	it("buckets a single day by hour, names it a work log, and keeps up-next items", async () => {
		const day = splitRetroPeriods(local(2026, 12, 12), local(2026, 12, 13), "day");
		const { retrieve } = retrieverFrom({
			a: [
				result("m", local(2026, 12, 12, 9), 2),
				result("x", local(2026, 12, 12, 9), 3),
				result("y", local(2026, 12, 12, 11), 1),
				result("z", local(2026, 12, 12, 16), 1),
			],
		});
		const collection = await collectRetroEvidence({ retrieve, periods: day, probes: ["a"] });
		const ref = collection.periods[0].evidence[0]?.ref ?? "";
		const report = buildRetroReport({
			since: local(2026, 12, 12),
			until: local(2026, 12, 13),
			granularity: "day",
			language: "ko",
			probes: ["a"],
			collection,
			summaries: new Map([
				[
					"2026-12-12",
					{
						story: [],
						highlights: [],
						learned: [],
						next: [{ text: "follow up", citations: [ref] }],
						droppedCitations: 0,
						droppedHighlights: 0,
					},
				],
			]),
		});
		expect(isDailyReport(report)).toBe(true);
		expect(timeBars(report).map((bar) => [bar.unit, new Date(bar.startMs).getHours(), bar.count])).toEqual([
			["hour", 9, 3],
			["hour", 12, 0],
			["hour", 15, 1],
		]);
		expect(report.periods[0].next).toEqual([{ text: "follow up", citations: [ref] }]);
		expect(retroRepoFile(report, "업무일지").path).toBe("업무일지/2026-12-12_업무일지.md");
	});
});

describe("retro labels", () => {
	it("parses --lang values", () => {
		expect(parseRetroLanguage(undefined)).toBe("auto");
		expect(parseRetroLanguage("ko")).toBe("ko");
		expect(parseRetroLanguage("en")).toBe("en");
		expect(() => parseRetroLanguage("jp")).toThrow(RetroLanguageError);
	});

	it("detects Korean from the share of Hangul letters", () => {
		expect(detectRetroLanguage(["오늘 회의 notes"])).toBe("ko");
		expect(detectRetroLanguage(["meeting notes 회"])).toBe("en");
		expect(detectRetroLanguage([])).toBe("en");
	});

	it("labels days and ranges", () => {
		expect(shortDay(local(2026, 11, 30), "ko")).toBe("11/30 (월)");
		expect(shortDay(local(2026, 11, 30), "en")).toBe("Mon Nov 30");
		expect(rangeLabel(local(2026, 11, 1), local(2026, 12, 1), "ko")).toBe("2026년 11월");
		expect(rangeLabel(local(2026, 11, 30), local(2026, 12, 7), "ko")).toBe("2026년 11월 30일 ~ 12월 6일");
		expect(rangeLabel(local(2026, 12, 9), local(2026, 12, 10), "en")).toBe("Dec 9, 2026");
	});

	it("derives the source kind from datasource identities", () => {
		expect(sourceKind("/kakao/main/chunks/1", true)).toBe("kakao");
		expect(sourceKind("/Users/me/notes.md", false)).toBe("files");
	});

	it("draws bars scaled to the largest count with wide labels aligned", () => {
		const lines = renderBarChart(
			[
				{ label: "카톡", count: 4 },
				{ label: "files", count: 1 },
				{ label: "x", count: 0 },
			],
			8,
		);
		expect(lines.map((line) => line.split(/\s+/u).at(-1))).toEqual(["4", "1", "0"]);
		expect(lines[0]?.match(/█/gu)).toHaveLength(8);
		expect(lines[1]?.match(/█/gu)).toHaveLength(2);
		const barStarts = lines.map((line) => displayWidth(line.slice(0, line.search(/[█·]/u))));
		expect(new Set(barStarts).size).toBe(1);
	});
});

describe("lastCompletedRange", () => {
	it("returns the last completed Monday-start week", () => {
		expect(lastCompletedRange("week", local(2026, 12, 10, 15))).toEqual({
			since: local(2026, 11, 30),
			until: local(2026, 12, 7),
		});
		expect(lastCompletedRange("week", local(2026, 12, 7, 0))).toEqual({
			since: local(2026, 11, 30),
			until: local(2026, 12, 7),
		});
	});

	it("returns the last completed calendar month, crossing years", () => {
		expect(lastCompletedRange("month", local(2027, 1, 1, 9))).toEqual({
			since: local(2026, 12, 1),
			until: local(2027, 1, 1),
		});
	});
});

describe("retroFileName", () => {
	it("names the file by local since and until dates", () => {
		expect(retroFileName(local(2026, 11, 30), local(2026, 12, 7))).toBe("retro-2026-11-30_2026-12-07.md");
	});
});
