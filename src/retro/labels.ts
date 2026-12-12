import type { RetroGranularity } from "./periods.ts";

export type RetroLanguage = "ko" | "en";

export const RETRO_LANGUAGES: readonly RetroLanguage[] = ["ko", "en"];

export type RetroLanguageOption = RetroLanguage | "auto";

const DAY_MS = 86_400_000;
const HANGUL = /[가-힣]/gu;
const LETTER = /\p{L}/gu;
const KOREAN_SHARE = 0.3;

export class RetroLanguageError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "RetroLanguageError";
	}
}

export function parseRetroLanguage(value: string | boolean | undefined): RetroLanguageOption {
	if (value === undefined || value === "auto") return "auto";
	if (typeof value === "string" && (RETRO_LANGUAGES as readonly string[]).includes(value)) {
		return value as RetroLanguage;
	}
	throw new RetroLanguageError(
		`Invalid --lang value: "${String(value)}". Use one of: auto, ${RETRO_LANGUAGES.join(", ")}.`,
	);
}

export function detectRetroLanguage(texts: readonly string[]): RetroLanguage {
	let hangul = 0;
	let letters = 0;
	for (const text of texts) {
		hangul += text.match(HANGUL)?.length ?? 0;
		letters += text.match(LETTER)?.length ?? 0;
	}
	return letters > 0 && hangul / letters >= KOREAN_SHARE ? "ko" : "en";
}

export function resolveRetroLanguage(option: RetroLanguageOption, texts: readonly string[]): RetroLanguage {
	return option === "auto" ? detectRetroLanguage(texts) : option;
}

const KO_WEEKDAYS = ["일", "월", "화", "수", "목", "금", "토"];
const EN_WEEKDAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const EN_FULL_MONTHS = [
	"January",
	"February",
	"March",
	"April",
	"May",
	"June",
	"July",
	"August",
	"September",
	"October",
	"November",
	"December",
];
const EN_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

export function shortDay(timeMs: number, language: RetroLanguage): string {
	const date = new Date(timeMs);
	return language === "ko"
		? `${date.getMonth() + 1}/${date.getDate()} (${KO_WEEKDAYS[date.getDay()]})`
		: `${EN_WEEKDAYS[date.getDay()]} ${EN_MONTHS[date.getMonth()]} ${date.getDate()}`;
}

export function shortTime(timeMs: number): string {
	const date = new Date(timeMs);
	return `${String(date.getHours()).padStart(2, "0")}:${String(date.getMinutes()).padStart(2, "0")}`;
}

function longDay(timeMs: number, language: RetroLanguage, withYear: boolean): string {
	const date = new Date(timeMs);
	if (language === "ko") {
		return `${withYear ? `${date.getFullYear()}년 ` : ""}${date.getMonth() + 1}월 ${date.getDate()}일`;
	}
	return `${EN_MONTHS[date.getMonth()]} ${date.getDate()}${withYear ? `, ${date.getFullYear()}` : ""}`;
}

export function isWholeMonth(since: number, until: number): boolean {
	return isMonthStart(since) && nextMonthStart(since) === until;
}

function isMonthStart(timeMs: number): boolean {
	const date = new Date(timeMs);
	return date.getDate() === 1 && date.getHours() === 0 && date.getMinutes() === 0;
}

function monthName(timeMs: number, language: RetroLanguage): string {
	const date = new Date(timeMs);
	return language === "ko"
		? `${date.getFullYear()}년 ${date.getMonth() + 1}월`
		: `${EN_MONTHS[date.getMonth()]} ${date.getFullYear()}`;
}

function nextMonthStart(timeMs: number): number {
	const date = new Date(timeMs);
	return new Date(date.getFullYear(), date.getMonth() + 1, 1).getTime();
}

export function rangeLabel(since: number, until: number, language: RetroLanguage): string {
	const lastDay = until - DAY_MS;
	if (lastDay <= since) return longDay(since, language, true);
	if (isWholeMonth(since, until)) return monthName(since, language);
	const sameYear = new Date(since).getFullYear() === new Date(lastDay).getFullYear();
	const end = longDay(lastDay, language, !sameYear);
	return `${longDay(since, language, true)} ~ ${end}`;
}

export interface RetroStrings {
	readonly title: (range: string) => string;
	readonly postTitle: (range: string) => string;
	readonly tags: readonly string[];
	readonly headline: string;
	readonly story: string;
	readonly timeline: string;
	readonly learned: string;
	readonly next: string;
	readonly numbers: string;
	readonly monthNumbers: (month: number) => string;
	readonly whereTitle: string;
	readonly whenTitle: string;
	readonly rest: string;
	readonly sources: (count: number) => string;
	readonly coverage: string;
	readonly nothing: string;
	readonly unsupported: string;
	readonly undated: (count: number) => string;
	readonly dropped: (count: number) => string;
	readonly notSearched: string;
	readonly footer: (evidence: number, summarized: boolean) => string;
	readonly kinds: Readonly<Record<string, string>>;
	readonly files: string;
}

function headlineFor(granularity: RetroGranularity, periods: number, language: RetroLanguage): string {
	if (periods > 1) return language === "ko" ? "한 줄 요약" : "In one line";
	if (language === "ko") return granularity === "week" ? "이번 주 한 줄" : "이 기간 한 줄";
	return granularity === "week" ? "The week in one line" : "In one line";
}

function numbersFor(granularity: RetroGranularity, periods: number, language: RetroLanguage): string {
	if (language === "ko") return periods === 1 && granularity === "week" ? "숫자로 본 한 주" : "숫자로 본 기간";
	return periods === 1 && granularity === "week" ? "The week in numbers" : "In numbers";
}

export function retroStrings(
	language: RetroLanguage,
	granularity: RetroGranularity,
	periods: number,
	daily = false,
): RetroStrings {
	const base = baseStrings(language, granularity, periods);
	if (!daily) return base;
	if (language === "ko") {
		return {
			...base,
			title: (range) => `📝 ${range} 업무일지`,
			postTitle: (range) => `${range} 업무일지`,
			tags: ["업무일지"],
			headline: "오늘 한 줄",
			story: "오늘 한 일",
			timeline: "시간순으로",
			numbers: "숫자로 본 하루",
		};
	}
	return {
		...base,
		title: (range) => `📝 Work log · ${range}`,
		postTitle: (range) => `Work log · ${range}`,
		tags: ["work-log"],
		headline: "The day in one line",
		story: "What I did",
		timeline: "Through the day",
		numbers: "The day in numbers",
	};
}

function baseStrings(language: RetroLanguage, granularity: RetroGranularity, periods: number): RetroStrings {
	if (language === "ko") {
		return {
			title: (range) => `🗓️ ${range} 회고`,
			postTitle: (range) => `${range} 회고`,
			tags: ["회고"],
			headline: headlineFor(granularity, periods, language),
			story: "돌아보기",
			timeline: "날짜별로",
			learned: "배운 것",
			next: "이어서 할 일",
			numbers: numbersFor(granularity, periods, language),
			monthNumbers: (month) => `숫자로 본 ${month + 1}월`,
			whereTitle: "✍️ 기록이 머문 곳",
			whenTitle: "🔥 마음이 바빴던 때",
			rest: "쉼",
			sources: (count) => `출처 ${count}개`,
			coverage: "검색 범위 참고",
			nothing: "_이 기간에 날짜가 확인된 기록이 없어요._",
			unsupported: "_근거로 뒷받침되는 요약을 만들지 못해, 날짜가 확인된 기록을 그대로 보여드려요._",
			undated: (count) => `날짜를 알 수 없는 결과 ${count}개는 타임라인에 넣지 못해 제외했어요.`,
			dropped: (count) => `근거와 맞지 않거나 개수 제한을 넘은 요약 ${count}개는 뺐어요.`,
			notSearched: "검색하지 못함",
			footer: (evidence, summarized) =>
				`근거 ${evidence}개 · ${summarized ? "설정된 모델로 요약" : "모델 없이 근거만 정리"}`,
			kinds: {
				kakao: "카톡",
				notion: "노션",
				slack: "슬랙",
				telegram: "텔레그램",
				discord: "디스코드",
				whatsapp: "왓츠앱",
				mail: "메일",
				github: "GitHub",
				rss: "RSS",
				obsidian: "옵시디언",
				screenshots: "사진",
			},
			files: "파일",
		};
	}
	return {
		title: (range) => `🗓️ Retrospective · ${range}`,
		postTitle: (range) => `Retrospective · ${range}`,
		tags: ["retrospective"],
		headline: headlineFor(granularity, periods, language),
		story: "Looking back",
		timeline: "Day by day",
		learned: "What I learned",
		next: "Up next",
		numbers: numbersFor(granularity, periods, language),
		monthNumbers: (month) => `${EN_FULL_MONTHS[month]} in numbers`,
		whereTitle: "✍️ Where the notes landed",
		whenTitle: "🔥 When my mind was busy",
		rest: "rest",
		sources: (count) => `${count} source(s)`,
		coverage: "About coverage",
		nothing: "_Nothing dated was found in this period._",
		unsupported: "_No summary could be supported by the evidence, so the dated records are listed instead._",
		undated: (count) => `${count} undated result(s) were left out because they could not be placed on the timeline.`,
		dropped: (count) =>
			`${count} model highlight(s) were dropped because they cited no collected evidence or exceeded the limit.`,
		notSearched: "Not searched",
		footer: (evidence, summarized) =>
			`${evidence} evidence item(s) · ${summarized ? "summarized by the configured model" : "evidence only, no model"}`,
		kinds: { screenshots: "photos" },
		files: "files",
	};
}

export function sourceKind(source: string, fromDatasource: boolean): string {
	if (!fromDatasource) return "files";
	const first = source.split("/")[1] ?? "";
	return first.length > 0 ? first : "files";
}
