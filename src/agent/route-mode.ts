import type { ExtensionAPI, ExtensionContext, ExtensionFactory } from "@earendil-works/pi-coding-agent";
import { matchesKey } from "@earendil-works/pi-tui";
import type { SelectDialog } from "../tui/contract.ts";
import type { QueryRoute } from "./query-routing.ts";

export type RouteMode = "auto" | QueryRoute;

export const ROUTE_MODES: readonly RouteMode[] = ["auto", "local", "organize", "extra", "config"];

export const BASE_ROUTE_MODES: readonly RouteMode[] = ["auto", "local", "organize", "extra"];

export const DEFAULT_ROUTE_MODE: RouteMode = "auto";

export const ROUTE_MODE_CYCLE_KEY = "ctrl+p";

export const ROUTE_MODE_STATUS_KEY = "autorag-route-mode";

const ROUTE_MODE_ALIASES: Readonly<Record<string, RouteMode>> = {
	auto: "auto",
	jev: "auto",
	local: "local",
	find: "local",
	search: "local",
	summarize: "local",
	explore: "local",
	organize: "organize",
	extra: "extra",
	direct: "extra",
	config: "config",
	automate: "config",
};

const MODE_SUMMARY: Readonly<Record<RouteMode, string>> = {
	auto: "Jev decides the route automatically (default)",
	local: "search & summarize local files and datasources (skip Jev routing)",
	organize: "organize, rename, move, or convert files directly (skip Jev routing)",
	extra: "direct answer or general tool task without retrieval (skip Jev routing)",
	config: "configure AutoRAG settings and automations (skip Jev routing)",
};

const MODE_LABEL: Readonly<Record<RouteMode, string>> = {
	auto: "mode: auto",
	local: "mode: local",
	organize: "mode: organize",
	extra: "mode: extra",
	config: "mode: config",
};

export function parseRouteMode(value: unknown): RouteMode | undefined {
	if (typeof value !== "string") return undefined;
	const normalized = value.trim().toLowerCase();
	if (normalized === "") return undefined;
	return ROUTE_MODE_ALIASES[normalized];
}

export function routeOverrideForMode(mode: RouteMode): QueryRoute | undefined {
	return mode === "auto" ? undefined : mode;
}

export function availableRouteModes(selfConfigEnabled = true): readonly RouteMode[] {
	return selfConfigEnabled ? ROUTE_MODES : BASE_ROUTE_MODES;
}

export function cycleRouteMode(mode: RouteMode, selfConfigEnabled = true): RouteMode {
	const modes = availableRouteModes(selfConfigEnabled);
	const index = modes.indexOf(mode);
	return modes[(index + 1) % modes.length] as RouteMode;
}

export function describeRouteMode(mode: RouteMode): string {
	return MODE_SUMMARY[mode];
}

export function routeModeStatusLabel(mode: RouteMode): string {
	return MODE_LABEL[mode];
}

type RouteModeListener = (mode: RouteMode) => void;

export class RouteModeController {
	private current: RouteMode;
	private readonly selfConfigEnabled: boolean;
	private readonly listeners = new Set<RouteModeListener>();

	constructor(mode: RouteMode = DEFAULT_ROUTE_MODE, options: { readonly selfConfigEnabled?: boolean } = {}) {
		this.selfConfigEnabled = options.selfConfigEnabled !== false;
		this.current = mode === "config" && !this.selfConfigEnabled ? DEFAULT_ROUTE_MODE : mode;
	}

	get mode(): RouteMode {
		return this.current;
	}

	get routeOverride(): QueryRoute | undefined {
		return routeOverrideForMode(this.current);
	}

	get availableModes(): readonly RouteMode[] {
		return availableRouteModes(this.selfConfigEnabled);
	}

	set(mode: RouteMode): void {
		const effective = mode === "config" && !this.selfConfigEnabled ? DEFAULT_ROUTE_MODE : mode;
		if (effective === this.current) return;
		this.current = effective;
		for (const listener of [...this.listeners]) listener(effective);
	}

	cycle(): RouteMode {
		this.set(cycleRouteMode(this.current, this.selfConfigEnabled));
		return this.current;
	}

	subscribe(listener: RouteModeListener): () => void {
		this.listeners.add(listener);
		return () => this.listeners.delete(listener);
	}
}

export interface RouteModeControlsOptions {
	readonly controller: RouteModeController;
	readonly keysActive?: () => boolean;
	readonly selectWith?: () => SelectDialog | undefined;
	readonly terminal?: boolean;
}

export function createRouteModeControls(options: RouteModeControlsOptions): ExtensionFactory {
	const { controller } = options;

	return (pi: ExtensionAPI) => {
		let boundUi: ExtensionContext["ui"] | undefined;
		let unsubscribeKeys: (() => void) | undefined;
		let unsubscribeMode: (() => void) | undefined;

		const showStatus = (ui: ExtensionContext["ui"], mode: RouteMode): void => {
			if (options.terminal === true) return;
			const text = routeModeStatusLabel(mode);
			const color = mode === "auto" ? "muted" : "accent";
			ui.setStatus(ROUTE_MODE_STATUS_KEY, ui.theme?.fg ? ui.theme.fg(color, text) : text);
		};

		const bindUi = (ui: ExtensionContext["ui"]): void => {
			showStatus(ui, controller.mode);
			if (boundUi === ui) return;
			unsubscribeKeys?.();
			unsubscribeMode?.();
			boundUi = ui;
			unsubscribeMode = controller.subscribe((mode) => showStatus(ui, mode));
			unsubscribeKeys = ui.onTerminalInput((data) => {
				if (!matchesKey(data, ROUTE_MODE_CYCLE_KEY)) return undefined;
				if (options.keysActive?.() === false) return undefined;
				const mode = controller.cycle();
				ui.notify(`Route mode: ${mode} — ${MODE_SUMMARY[mode]}`, "info");
				return { consume: true };
			});
		};

		pi.on("session_start", (_event, ctx) => {
			if (ctx.hasUI) bindUi(ctx.ui);
		});

		pi.on("session_shutdown", () => {
			unsubscribeKeys?.();
			unsubscribeMode?.();
			unsubscribeKeys = undefined;
			unsubscribeMode = undefined;
			boundUi = undefined;
		});

		const modes = controller.availableModes;

		pi.registerCommand("mode", {
			description: `Show or set route mode: ${modes.join(", ")} (Ctrl+P cycles; auto uses Jev routing)`,
			getArgumentCompletions: (prefix) => {
				const normalized = prefix.trim().toLowerCase();
				const items = modes
					.filter((mode) => mode.startsWith(normalized))
					.map((mode) => ({
						value: mode,
						label: mode,
						description: MODE_SUMMARY[mode],
					}));
				return items.length > 0 ? items : null;
			},
			handler: async (args, ctx) => {
				const wanted = args.trim();
				let mode = parseRouteMode(wanted);
				if (wanted !== "" && (mode === undefined || !modes.includes(mode))) {
					ctx.ui.notify(`Unknown route mode "${wanted}". Use one of: ${modes.join(", ")}.`, "warning");
					return;
				}
				if (mode === undefined) {
					const select =
						options.selectWith?.() ??
						((title: string, choices: readonly string[]) => ctx.ui.select(title, [...choices]));
					const choice = await select(
						`Route mode (now ${controller.mode})`,
						modes.map((candidate) => `${candidate} - ${MODE_SUMMARY[candidate]}`),
						{ leaveOnTyping: true },
					);
					mode = parseRouteMode(choice?.split(" ")[0]);
					if (mode === undefined) return;
				}
				controller.set(mode);
				ctx.ui.notify(`Route mode: ${mode} — ${MODE_SUMMARY[mode]}`, "info");
			},
		});
	};
}
