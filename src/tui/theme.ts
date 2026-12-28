import {
	type ResourceLoader,
	Theme,
	type ThemeAppearance,
	type ThemeBg,
	type ThemeColor,
} from "@earendil-works/pi-coding-agent";
import { mixColors, parseColor, type TerminalColorMode } from "@earendil-works/pi-tui";

type Shades = Readonly<Record<ThemeAppearance, string>>;
type LoadedThemes = ReturnType<ResourceLoader["getThemes"]>;

export type LogoInk = (text: string, row: number, rowCount: number) => string;

const shades = (dark: string, light: string): Shades => ({ dark, light });

const TEXT = shades("okhsl(90 4% 89%)", "okhsl(80 8% 25%)");
const MUTED = shades("okhsl(90 6% 67%)", "okhsl(80 8% 46%)");
const YELLOW = shades("#fed011", "#8a6500");
const ORANGE = shades("okhsl(48 92% 67%)", "okhsl(48 97% 45%)");
const RED = shades("okhsl(18 78% 67%)", "okhsl(18 91% 47%)");
const GREEN = shades("okhsl(159 59% 67%)", "okhsl(159 75% 44%)");
const BLUE = shades("okhsl(232 54% 67%)", "okhsl(231 68% 47%)");
const VIOLET = shades("okhsl(295 50% 67%)", "okhsl(295 60% 46%)");
const CYAN = shades("okhsl(202 58% 67%)", "okhsl(203 73% 46%)");
const SURFACE = shades("okhsl(88 40% 20%)", "okhsl(92 75% 94%)");

const FOREGROUNDS: Readonly<Record<ThemeColor, Shades>> = {
	accent: YELLOW,
	border: shades("okhsl(88 70% 60%)", "okhsl(84 90% 55%)"),
	borderAccent: YELLOW,
	borderMuted: shades("okhsl(88 8% 50%)", "okhsl(84 10% 66%)"),
	success: GREEN,
	error: RED,
	warning: ORANGE,
	muted: MUTED,
	dim: shades("okhsl(90 6% 56%)", "okhsl(80 7% 58%)"),
	text: TEXT,
	thinkingText: shades("okhsl(90 6% 65%)", "okhsl(80 8% 54%)"),
	scrollbarTrack: shades("okhsl(90 6% 33%)", "okhsl(84 6% 89%)"),
	scrollbarThumb: shades("okhsl(90 7% 65%)", "okhsl(84 8% 65%)"),
	searchMatchText: MUTED,
	userMessageText: TEXT,
	customMessageText: MUTED,
	customMessageLabel: YELLOW,
	toolTitle: TEXT,
	toolOutput: MUTED,
	mdHeading: YELLOW,
	mdLink: BLUE,
	mdLinkUrl: MUTED,
	mdCode: YELLOW,
	mdCodeBlock: GREEN,
	mdCodeBlockBorder: MUTED,
	mdQuote: MUTED,
	mdQuoteBorder: MUTED,
	mdHr: MUTED,
	mdListBullet: YELLOW,
	toolDiffAdded: GREEN,
	toolDiffRemoved: RED,
	toolDiffContext: MUTED,
	syntaxComment: MUTED,
	syntaxKeyword: BLUE,
	syntaxFunction: YELLOW,
	syntaxVariable: CYAN,
	syntaxString: ORANGE,
	syntaxNumber: GREEN,
	syntaxType: VIOLET,
	syntaxOperator: MUTED,
	syntaxPunctuation: MUTED,
	thinkingOff: shades("okhsl(88 8% 49%)", "okhsl(84 8% 78%)"),
	thinkingMinimal: shades("okhsl(88 25% 52%)", "okhsl(86 30% 76%)"),
	thinkingLow: shades("okhsl(88 50% 56%)", "okhsl(86 60% 72%)"),
	thinkingMedium: shades("okhsl(88 80% 64%)", "okhsl(84 85% 66%)"),
	thinkingHigh: shades("okhsl(72 90% 65%)", "okhsl(70 90% 66%)"),
	thinkingXhigh: shades("okhsl(48 92% 63%)", "okhsl(48 92% 67%)"),
	thinkingMax: shades("okhsl(20 99% 63%)", "okhsl(20 98% 66%)"),
	bashMode: shades("okhsl(159 64% 65%)", "okhsl(159 74% 52%)"),
};

const BACKGROUNDS: Readonly<Record<ThemeBg, Shades>> = {
	selectedBg: SURFACE,
	searchMatchBg: shades("okhsl(53 51% 24%)", "okhsl(56 40% 90%)"),
	userMessageBg: SURFACE,
	customMessageBg: SURFACE,
	toolPendingBg: shades("okhsl(90 6% 22%)", "okhsl(84 8% 92%)"),
	toolSuccessBg: shades("okhsl(158 46% 25%)", "okhsl(156 21% 91%)"),
	toolErrorBg: shades("okhsl(19 54% 25%)", "okhsl(24 23% 91%)"),
};

const LOGO: Readonly<Record<ThemeAppearance, readonly [string, string]>> = {
	dark: ["#fee522", "#fbb306"],
	light: ["#eab000", "#c98500"],
};

function pick<Token extends string>(
	table: Readonly<Record<Token, Shades>>,
	appearance: ThemeAppearance,
): Record<Token, string> {
	const entries = Object.entries<Shades>(table).map(([token, value]) => [token, value[appearance]]);
	return Object.fromEntries(entries) as Record<Token, string>;
}

export function terminalThemes(mode: TerminalColorMode): Theme[] {
	return (["dark", "light"] as const).map(
		(appearance) =>
			new Theme(pick(FOREGROUNDS, appearance), pick(BACKGROUNDS, appearance), mode, {
				name: appearance,
				appearance,
			}),
	);
}

export function withTerminalThemes({ themes, diagnostics }: LoadedThemes, mode: TerminalColorMode): LoadedThemes {
	const taken = new Set(themes.map(({ name }) => name));
	return { themes: [...themes, ...terminalThemes(mode).filter(({ name }) => !taken.has(name))], diagnostics };
}

export function logoInk(theme: Pick<Theme, "appearance" | "style">): LogoInk {
	const [top, bottom] = LOGO[theme.appearance].map(parseColor);
	return (text, row, rowCount) =>
		top === undefined || bottom === undefined
			? text
			: theme.style(text, { fg: mixColors(top, bottom, row / Math.max(1, rowCount - 1)) });
}
