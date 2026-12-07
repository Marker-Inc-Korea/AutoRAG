import type { ExtensionFactory, SettingsManager, Theme } from "@earendil-works/pi-coding-agent";
import { type Component, truncateToWidth, visibleWidth } from "@earendil-works/pi-tui";

const LOGOS: readonly (readonly string[])[] = [
	[
		" █████╗ ██╗   ██╗████████╗ ██████╗ ██████╗  █████╗  ██████╗ ",
		"██╔══██╗██║   ██║╚══██╔══╝██╔═══██╗██╔══██╗██╔══██╗██╔════╝ ",
		"███████║██║   ██║   ██║   ██║   ██║██████╔╝███████║██║  ███╗",
		"██╔══██║██║   ██║   ██║   ██║   ██║██╔══██╗██╔══██║██║   ██║",
		"██║  ██║╚██████╔╝   ██║   ╚██████╔╝██║  ██║██║  ██║╚██████╔╝",
		"╚═╝  ╚═╝ ╚═════╝    ╚═╝    ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝ ",
	],
	[
		"   ___       __       ___  ___  _____",
		"  / _ |__ __/ /____  / _ \\/ _ |/ ___/",
		" / __ / // / __/ _ \\/ , _/ __ / (_ / ",
		"/_/ |_\\_,_/\\__/\\___/_/|_/_/ |_\\___/  ",
	],
].map((rows) => rows.map((row) => row.trimEnd()));

const WORDMARK = "AutoRAG";

export const WELCOME_TIPS: readonly string[] = [
	"Ask in plain language; answers cite the files they came from.",
	"Press Enter during a search to steer it, Alt+Enter to queue a follow-up.",
	"Esc interrupts a running search.",
	"Ctrl+P or /mode switches route mode (auto, local, organize, extra).",
	"/embedding on starts the local embedding daemon (Ctrl+Shift+E toggles).",
	"/model switches the model, /login signs in to a provider.",
	"/new starts a fresh session, /resume returns to an earlier one.",
	"/hotkeys lists every keyboard shortcut.",
];

export interface WelcomeBannerOptions {
	readonly width: number;
	readonly version: string;
	readonly theme: Pick<Theme, "fg" | "bold">;
	readonly random?: () => number;
}

function center(styled: string, width: number): string {
	const fitted = truncateToWidth(styled, width);
	return " ".repeat(Math.max(0, Math.floor((width - visibleWidth(fitted)) / 2))) + fitted;
}

export function renderWelcomeBanner({ width, version, theme, random = Math.random }: WelcomeBannerOptions): string[] {
	const logo = LOGOS.find((rows) => Math.max(...rows.map((row) => row.length)) <= width);
	const lines: string[] = [""];
	if (logo === undefined) {
		lines.push(center(theme.bold(theme.fg("accent", WORDMARK)), width));
	} else {
		const left = " ".repeat(Math.floor((width - Math.max(...logo.map((row) => row.length))) / 2));
		for (const row of logo) lines.push(left + theme.fg("accent", row));
	}
	lines.push("", center(theme.fg("muted", `v${version} · personal librarian agent`), width), "");
	const tip = WELCOME_TIPS[Math.floor(random() * WELCOME_TIPS.length)] as string;
	lines.push(center(`${theme.fg("accent", "Tip")} ${theme.fg("dim", "·")} ${theme.fg("muted", tip)}`, width));
	lines.push("");
	return lines;
}

type WelcomeSettings = Pick<
	SettingsManager,
	"applyOverrides" | "getGlobalSettings" | "getProjectSettings" | "getQuietStartup"
>;

export interface WelcomeHeaderOptions {
	readonly version: string;
	readonly settings: WelcomeSettings;
	readonly random?: () => number;
}

function applyQuietDefault(settings: WelcomeSettings): void {
	if (settings.getProjectSettings().quietStartup !== undefined) return;
	if (settings.getGlobalSettings().quietStartup !== undefined) return;
	settings.applyOverrides({ quietStartup: "header" });
}

export function createWelcomeHeader(options: WelcomeHeaderOptions): ExtensionFactory {
	return (pi) => {
		pi.on("session_start", (_event, ctx) => {
			if (!ctx.hasUI) return;
			applyQuietDefault(options.settings);
			if (options.settings.getQuietStartup() === true) return;
			const offset = (options.random ?? Math.random)();
			ctx.ui.setHeader(
				(_tui, theme): Component => ({
					render: (width) => renderWelcomeBanner({ width, version: options.version, theme, random: () => offset }),
					invalidate: () => undefined,
				}),
			);
		});
	};
}
