import { type RetroLanguage, shortDay } from "./labels.ts";

export interface RetroBar {
	readonly label: string;
	readonly count: number;
}

export interface RetroSourceBar extends RetroBar {
	readonly kind: string;
}

export type RetroTimeUnit = "hour" | "day" | "week" | "period";

export interface RetroTimeBar extends RetroBar {
	readonly unit: RetroTimeUnit;
	readonly startMs: number;
	readonly days: number;
}

export const RETRO_DOMINANT_SHARE = 0.6;

export const RETRO_RARE_NOTES_SHARE = 0.25;

export const RETRO_QUIET_SHARE_OF_PEAK = 0.15;

export const RETRO_INSIGHT_HOUR_BLOCK = 3;

const CHAT_KINDS = new Set(["kakao", "slack", "telegram", "discord", "whatsapp"]);
const NOTE_KINDS = new Set(["notion", "obsidian", "files"]);
const KO_DAY_COUNTS = ["", "하루", "이틀", "사흘", "나흘", "닷새", "엿새"];

function hasFinalConsonant(word: string): boolean {
	const last = word.at(-1)?.codePointAt(0) ?? 0;
	return last >= 0xac00 && last <= 0xd7a3 && (last - 0xac00) % 28 !== 0;
}

function withAnd(word: string): string {
	return `${word}${hasFinalConsonant(word) ? "과" : "와"}`;
}

export function sourceInsight(bars: readonly RetroSourceBar[], language: RetroLanguage): string | undefined {
	const total = bars.reduce((sum, bar) => sum + bar.count, 0);
	const [top, second] = bars;
	if (top === undefined || total === 0) return undefined;
	const ko = language === "ko";
	if (second === undefined) {
		return ko ? `이번 기록은 모두 ${top.label}에서 나왔다.` : `Everything came from ${top.label}.`;
	}
	if (top.count / total < RETRO_DOMINANT_SHARE) {
		return ko
			? `${withAnd(top.label)} ${second.label}에 고르게 나눠 남겼다.`
			: `Split fairly evenly between ${top.label} and ${second.label}.`;
	}
	if (CHAT_KINDS.has(top.kind)) {
		const notes = bars.filter((bar) => NOTE_KINDS.has(bar.kind)).reduce((sum, bar) => sum + bar.count, 0);
		const rare = notes / total <= RETRO_RARE_NOTES_SHARE;
		if (ko) return `떠오르는 생각은 대부분 ${top.label}에 바로 적었다.${rare ? " 정리된 기록은 아직 드물다." : ""}`;
		return `Most thoughts went straight into ${top.label}.${rare ? " Organized notes are still rare." : ""}`;
	}
	if (NOTE_KINDS.has(top.kind)) {
		return ko ? `대부분의 기록을 ${top.label}에 차분히 정리했다.` : `Most of it was written up in ${top.label}.`;
	}
	return ko ? `기록은 대부분 ${top.label}에 남았다.` : `Most of it landed in ${top.label}.`;
}

function quietIndexes(bars: readonly RetroTimeBar[], peak: number): number[] {
	const limit = Math.max(1, Math.floor(peak * RETRO_QUIET_SHARE_OF_PEAK));
	return bars.flatMap((bar, index) => (bar.count <= limit ? [index] : []));
}

function quietPhrase(bars: readonly RetroTimeBar[], quiet: readonly number[], language: RetroLanguage): string {
	const unit = bars[0]?.unit ?? "period";
	const middle = quiet.every((index) => index > 0 && index < bars.length - 1);
	const count = quiet.length;
	if (language === "ko") {
		const amount =
			unit === "hour"
				? `${count}시간`
				: unit === "week"
					? count === 1
						? "한 주"
						: `${count}주`
					: unit === "day"
						? (KO_DAY_COUNTS[count] ?? `${count}일`)
						: `${count}개 기간`;
		return `${middle ? "중간 " : ""}${amount}${hasFinalConsonant(amount) ? "은" : "는"} 조용했고`;
	}
	const noun = unit === "hour" ? "hour" : unit === "week" ? "week" : unit === "day" ? "day" : "period";
	const amount = `${count} ${noun}${count === 1 ? "" : "s"}`;
	return `${middle ? "The middle " : ""}${middle ? amount : amount.charAt(0).toUpperCase() + amount.slice(1)} ${count === 1 ? "was" : "were"} quiet`;
}

function peakPhrase(
	bars: readonly RetroTimeBar[],
	index: number,
	wholeMonth: boolean,
	language: RetroLanguage,
): string {
	const bar = bars[index];
	if (bar === undefined) return "";
	const ko = language === "ko";
	if (bar.unit === "hour") {
		const from = new Date(bar.startMs).getHours();
		const to = from + RETRO_INSIGHT_HOUR_BLOCK;
		return ko ? `${from}~${to}시 사이에` : `between ${from}:00 and ${to}:00`;
	}
	if (bar.unit === "day") return ko ? `${shortDay(bar.startMs, language)}에` : shortDay(bar.startMs, language);
	if (bar.unit === "period") return ko ? `${bar.label}에` : bar.label;
	const first = index === 0;
	const last = index === bars.length - 1;
	const partial = bar.days < 7;
	if (ko) {
		const where = first
			? wholeMonth
				? "월초"
				: "첫 주"
			: last
				? wholeMonth
					? "월말"
					: "마지막"
				: `${index + 1}주차`;
		if (partial) return `${where} ${KO_DAY_COUNTS[bar.days] ?? `${bar.days}일`} 동안`;
		return last && !wholeMonth ? "마지막 주에" : `${where}에`;
	}
	const scope = wholeMonth ? " of the month" : "";
	if (partial) return `the ${first ? "first" : "last"} ${bar.days} days${scope}`;
	if (first) return `the first week${scope}`;
	if (last) return `the last week${scope}`;
	return `week ${index + 1}`;
}

function hourInsight(bars: readonly RetroTimeBar[], peakIndex: number, language: RetroLanguage): string {
	const first = new Date(bars[0]?.startMs ?? 0).getHours();
	const last = new Date(bars.at(-1)?.startMs ?? 0).getHours() + RETRO_INSIGHT_HOUR_BLOCK;
	const where = peakPhrase(bars, peakIndex, false, language);
	return language === "ko"
		? `${first}시부터 ${last}시까지 기록이 이어졌고, ${where} 가장 많이 기록했다.`
		: `Records ran from ${first}:00 to ${last}:00, and the busiest stretch was ${where}.`;
}

export function timeInsight(
	bars: readonly RetroTimeBar[],
	wholeMonth: boolean,
	language: RetroLanguage,
): string | undefined {
	if (bars.length < 2) return undefined;
	const peak = Math.max(...bars.map((bar) => bar.count));
	if (peak === 0) return undefined;
	const peakIndex = bars.findIndex((bar) => bar.count === peak);
	if (bars[0]?.unit === "hour") return hourInsight(bars, peakIndex, language);
	const quiet = peak > 1 ? quietIndexes(bars, peak) : [];
	const where = peakPhrase(bars, peakIndex, wholeMonth, language);
	if (language === "ko") {
		const busiest = `${where} 가장 많이 기록했다.`;
		return quiet.length > 0 ? `${quietPhrase(bars, quiet, language)}, ${busiest}` : busiest;
	}
	if (quiet.length > 0) return `${quietPhrase(bars, quiet, language)}, and the busiest stretch was ${where}.`;
	return `The busiest stretch was ${where}.`;
}
