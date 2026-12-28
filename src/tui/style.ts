import type { Theme } from "@earendil-works/pi-coding-agent";
import { stripTerminalSequences, truncateToWidth, visibleWidth, wrapTextWithAnsi } from "@earendil-works/pi-tui";

export const GLYPH = {
	prompt: "❯",
	call: "●",
	branch: "⎿",
	done: "✓",
	failed: "✗",
	ready: "●",
	busy: "◐",
	missing: "○",
	next: "↳",
	separator: "·",
	ellipsis: "…",
} as const;

export const SPINNER = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"] as const;

export const FRAME_MAX_WIDTH = 100;
export const FRAME_MIN_WIDTH = 24;

export type Paint = Pick<Theme, "fg" | "bg" | "bold">;

export function spinnerFrame(now: number): string {
	return SPINNER[Math.floor(now / 80) % SPINNER.length] ?? SPINNER[0];
}

const HIDDEN_CONTROLS =
	/[\u00ad\u061c\u180e\u200b\u200e\u200f\u202a-\u202e\u2060-\u206f\ufeff\ufff9-\ufffb]|(?<!\u{1f3f4}[\u{e0020}-\u{e007f}]*)[\u{e0000}-\u{e007f}]/gu;
const JOINING_SCRIPTS = ["Arab", "Syrc", "Mong", "Deva", "Beng", "Guru", "Gujr", "Orya", "Taml", "Telu", "Knda", "Mlym"]
	.concat(["Sinh", "Khmr", "Mymr", "Tibt"])
	.map((script) => `\\p{Script_Extensions=${script}}`)
	.join("");
const STRAY_JOINERS = new RegExp(
	`(?<![${JOINING_SCRIPTS}])(?:\\u200c|(?<![\\p{Extended_Pictographic}\\p{Emoji_Modifier}\\ufe0f])\\u200d|\\u200d(?!\\p{Extended_Pictographic}))`,
	"gu",
);

export function neutralise(text: string): string {
	return text.replace(HIDDEN_CONTROLS, "").replace(STRAY_JOINERS, "");
}

export function plainLines(text: string): string {
	return neutralise(stripTerminalSequences(text))
		.replaceAll("\t", "   ")
		.replace(/[^\P{Cc}\n]/gu, "")
		.replace(/\n+$/u, "");
}

export function oneLine(text: string): string {
	return neutralise(text)
		.replace(/[\p{Cc}\s]+/gu, " ")
		.trim();
}

export function isBlankRow(row: string): boolean {
	return stripTerminalSequences(row).trim() === "";
}

export function clip(text: string, width: number): string {
	return truncateToWidth(text, Math.max(0, width), GLYPH.ellipsis);
}

export function pad(text: string, width: number): string {
	const clipped = clip(text, width);
	return clipped + " ".repeat(Math.max(0, width - visibleWidth(clipped)));
}

export function spread(left: string, right: string, width: number): string {
	const gap = width - visibleWidth(left) - visibleWidth(right);
	return gap >= 2 ? left + " ".repeat(gap) + right : clip(left, width);
}

export function joinDot(parts: readonly string[], paint: Paint): string {
	return parts.filter((part) => part !== "").join(paint.fg("dim", ` ${GLYPH.separator} `));
}

export function wrap(text: string, width: number): string[] {
	return wrapTextWithAnsi(text, Math.max(1, width));
}

export interface FrameOptions {
	readonly title: string;
	readonly body: readonly string[];
	readonly width: number;
	readonly paint: Paint;
	readonly border?: "borderMuted" | "accent" | "warning";
	readonly hint?: string;
}

export function frame({ title, body, width, paint, border = "borderMuted", hint }: FrameOptions): string[] {
	const outer = Math.min(width, FRAME_MAX_WIDTH);
	if (outer < FRAME_MIN_WIDTH)
		return [title, ...body, ...(hint === undefined ? [] : [hint])].map((row) => clip(row, width));
	const line = (text: string): string => paint.fg(border, text);
	const inner = outer - 4;
	const label = clip(title, inner - 2);
	const top = line("╭─ ") + label + line(` ${"─".repeat(outer - 5 - visibleWidth(label))}╮`);
	const row = (text: string): string => `${line("│")} ${pad(text, inner)} ${line("│")}`;
	const footer = hint === undefined ? [] : [row(""), row(paint.fg("dim", hint))];
	return [top, ...body.map(row), ...footer, line(`╰${"─".repeat(outer - 2)}╯`)];
}

export function formatDuration(ms: number): string {
	const seconds = Math.max(0, Math.floor(ms / 1000));
	if (seconds < 60) return `${seconds}s`;
	return `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
}
