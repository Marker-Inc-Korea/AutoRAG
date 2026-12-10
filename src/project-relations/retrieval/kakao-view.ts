import { decodeText } from "../../parser/text.ts";
import type { Clue, Excerpt, RelationDiagnostic, Resource } from "../types.ts";
import { clue, type Extraction, KAKAO_VIEW_ID, makeExcerpt, patternClues, viewLines } from "./excerpts.ts";

export type KakaoExportFormat = "pc" | "mobile";

export interface KakaoMessage {
	readonly index: number;
	readonly sender: string;
	readonly sentAt: string;
	readonly startLine: number;
	readonly endLine: number;
	readonly lines: readonly string[];
	readonly body: readonly string[];
}

export interface KakaoSegment {
	readonly messageStart: number;
	readonly messageEnd: number;
	readonly startLine: number;
	readonly endLine: number;
}

export interface KakaoExport {
	readonly lines: readonly string[];
	readonly roomName?: { readonly value: string; readonly line: number };
	readonly format?: KakaoExportFormat;
	readonly messages: readonly KakaoMessage[];
}

const ROOM_HEADER = /^(.+?)\s*(?:님과)?\s*카카오톡 대화$/u;
const PC_DATE_SEPARATOR = /^-{3,}\s*(\d{4})년 (\d{1,2})월 (\d{1,2})일.*?-{3,}$/u;
const BARE_DATE_SEPARATOR = /^(\d{4})년 (\d{1,2})월 (\d{1,2})일 [월화수목금토일]요일$/u;
const PC_MESSAGE = /^\[(.+?)\] \[(오전|오후) (\d{1,2}):(\d{2})\] (.*)$/u;
const MOBILE_STAMP = /^(\d{4})(?:\.|년) ?(\d{1,2})(?:\.|월) ?(\d{1,2})(?:\.|일) ?(오전|오후) (\d{1,2}):(\d{2})(.*)$/u;
const MOBILE_SENDER = /^, (.+?) : (.*)$/u;

export function renderKakaoView(bytes: Uint8Array): string[] {
	return viewLines(decodeText(bytes));
}

export function parseKakaoExport(lines: readonly string[]): KakaoExport {
	const messages: KakaoMessage[] = [];
	let roomName: KakaoExport["roomName"];
	let format: KakaoExportFormat | undefined;
	let currentDate: string | undefined;
	let current: { sender: string; sentAt: string; startLine: number; endLine: number; first: string } | undefined;
	const flush = (): void => {
		if (current === undefined) return;
		const messageLines = lines.slice(current.startLine - 1, current.endLine);
		messages.push({
			index: messages.length + 1,
			sender: current.sender,
			sentAt: current.sentAt,
			startLine: current.startLine,
			endLine: current.endLine,
			lines: messageLines,
			body: [current.first, ...messageLines.slice(1)],
		});
		current = undefined;
	};
	lines.forEach((line, index) => {
		const lineNumber = index + 1;
		const header = index === 0 ? ROOM_HEADER.exec(line) : null;
		if (header !== null) {
			roomName = { value: header[1]!.trim(), line: lineNumber };
			return;
		}
		const separator = PC_DATE_SEPARATOR.exec(line) ?? BARE_DATE_SEPARATOR.exec(line);
		if (separator !== null) {
			flush();
			currentDate = isoDate(separator[1]!, separator[2]!, separator[3]!);
			return;
		}
		const pc = PC_MESSAGE.exec(line);
		if (pc !== null && currentDate !== undefined) {
			flush();
			format ??= "pc";
			const sentAt = `${currentDate}T${clock(pc[2]!, pc[3]!, pc[4]!)}`;
			current = { sender: pc[1]!, sentAt, startLine: lineNumber, endLine: lineNumber, first: pc[5]! };
			return;
		}
		const stamp = MOBILE_STAMP.exec(line);
		if (stamp !== null) {
			flush();
			const sender = MOBILE_SENDER.exec(stamp[7]!);
			if (sender === null) return;
			format ??= "mobile";
			const sentAt = `${isoDate(stamp[1]!, stamp[2]!, stamp[3]!)}T${clock(stamp[4]!, stamp[5]!, stamp[6]!)}`;
			current = { sender: sender[1]!, sentAt, startLine: lineNumber, endLine: lineNumber, first: sender[2]! };
			return;
		}
		if (current !== undefined && line.trim().length > 0) current.endLine = lineNumber;
	});
	flush();
	return {
		lines,
		...(roomName === undefined ? {} : { roomName }),
		...(format === undefined ? {} : { format }),
		messages,
	};
}

export function looksLikeKakaoExport(bytes: Uint8Array): boolean {
	const parsed = parseKakaoExport(renderKakaoView(bytes).slice(0, 80));
	return parsed.roomName !== undefined || parsed.messages.length >= 2;
}

export function segmentKakaoMessages(messages: readonly KakaoMessage[], gapMinutes = 120): KakaoSegment[] {
	const segments: KakaoSegment[] = [];
	let start = 0;
	for (let index = 1; index <= messages.length; index++) {
		const previous = messages[index - 1]!;
		const next = messages[index];
		const breaks =
			next === undefined ||
			next.sentAt.slice(0, 10) !== previous.sentAt.slice(0, 10) ||
			minutesBetween(previous.sentAt, next.sentAt) > gapMinutes;
		if (!breaks) continue;
		const first = messages[start]!;
		segments.push({
			messageStart: first.index,
			messageEnd: previous.index,
			startLine: first.startLine,
			endLine: previous.endLine,
		});
		start = index;
	}
	return segments;
}

export function extractKakao(resource: Resource, bytes: Uint8Array): Extraction {
	const parsed = parseKakaoExport(renderKakaoView(bytes));
	const excerpts: Excerpt[] = [];
	const clues: Clue[] = [];
	const diagnostics: RelationDiagnostic[] = [];
	if (parsed.messages.length === 0) {
		diagnostics.push({
			code: "kakao-format-unrecognized",
			severity: "warning",
			message: `no KakaoTalk PC or mobile export message lines found in ${resource.locator}`,
			resourceId: resource.resourceId,
		});
	}
	if (parsed.roomName !== undefined) {
		const line = parsed.roomName.line;
		const excerpt = makeExcerpt(
			resource,
			{ viewId: KAKAO_VIEW_ID, startLine: line, endLine: line },
			parsed.lines[line - 1]!,
		);
		excerpts.push(excerpt);
		clues.push(clue("room_name", parsed.roomName.value, excerpt, parsed.roomName.value, "content"));
	}
	const participants = new Set<string>();
	for (const message of parsed.messages) {
		const excerpt = makeExcerpt(
			resource,
			{ viewId: KAKAO_VIEW_ID, startLine: message.startLine, endLine: message.endLine },
			message.lines.join("\n"),
		);
		excerpts.push(excerpt);
		if (!participants.has(message.sender)) {
			participants.add(message.sender);
			clues.push(clue("participant", message.sender, excerpt, message.sender, "content"));
		}
		clues.push(...patternClues(excerpt, message.body));
	}
	return { excerpts, clues, diagnostics };
}

function isoDate(year: string, month: string, day: string): string {
	return `${year}-${month.padStart(2, "0")}-${day.padStart(2, "0")}`;
}

function clock(meridiem: string, hour: string, minute: string): string {
	const base = Number(hour) % 12;
	return `${String(meridiem === "오후" ? base + 12 : base).padStart(2, "0")}:${minute}`;
}

function minutesBetween(a: string, b: string): number {
	return (Date.parse(`${b}:00Z`) - Date.parse(`${a}:00Z`)) / 60000;
}
