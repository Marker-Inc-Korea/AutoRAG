import { basename } from "node:path";
import type { ExtensionAPI, ExtensionContext, ExtensionFactory } from "@earendil-works/pi-coding-agent";
import { getCapabilities, type TUI } from "@earendil-works/pi-tui";
import { datasourceSearchToolName } from "../datasource/tool-naming.ts";
import { installActivity } from "./activity.ts";
import { registerCitations } from "./citations.ts";
import { registerCommands } from "./commands.ts";
import { wrapCompletion } from "./completion.ts";
import {
	INTERRUPTED_ENTRY,
	type IndexLine,
	type InterruptedData,
	SOURCES_ENTRY,
	type TerminalHost,
	type TerminalUi,
} from "./contract.ts";
import { createSelectDialog, requestWriteAccess } from "./dialog.ts";
import { createFooter, type FooterModel } from "./footer.ts";
import { describeIndex, watchIndex } from "./index-state.ts";
import { rowBelow } from "./layout.ts";
import { describeFailure, registerNotices } from "./notices.ts";
import { PromptEditor } from "./prompt-editor.ts";
import { RefreshControl, type RefreshOutcome } from "./refresh-control.ts";
import { datasourceTitle, describeSource, type SourceRef } from "./source-ref.ts";
import { hasSourceNews, registerSourcesBlock, SourcesStore } from "./sources-block.ts";
import { terminalTitle } from "./startup.ts";
import { oneLine } from "./style.ts";
import { logoInk } from "./theme.ts";
import { registerToolRows } from "./tool-rows.ts";
import { originalUserText, registerUserText } from "./user-text.ts";
import { createWelcome, type WelcomeModel } from "./welcome.ts";

const PLACEHOLDER = "Ask about your documents";
const HEALTH_POLL_MS = 15_000;

type IndexWatch = ReturnType<typeof watchIndex>;

interface Screen {
	readonly pi: ExtensionAPI;
	readonly ctx: ExtensionContext;
	readonly index: IndexWatch;
	tui?: TUI;
	editor?: PromptEditor;
	embeddingsDown: boolean;
	conversation: boolean;
	readonly release: () => void;
}

export function exampleLocale(env: NodeJS.ProcessEnv = process.env): "ko" | "en" {
	const chosen = [env.LC_ALL, env.LC_MESSAGES, env.LANG].find((value) => value !== undefined && value !== "");
	const locale =
		chosen === undefined || /^(?:C|POSIX)\b/u.test(chosen) ? Intl.DateTimeFormat().resolvedOptions().locale : chosen;
	return /^ko\b|^ko_/iu.test(locale) ? "ko" : "en";
}

function connectedModel({ model, modelRegistry }: ExtensionContext): ExtensionContext["model"] {
	return model !== undefined && modelRegistry.hasConfiguredAuth(model) ? model : undefined;
}

function hasConversation(ctx: ExtensionContext): boolean {
	return ctx.sessionManager.getBranch().some((entry) => entry.type === "message");
}

export function createTerminalUi(host: TerminalHost): TerminalUi {
	const store = new SourcesStore();
	const history: string[] = [];
	const locale = exampleLocale();
	let screen: Screen | undefined;
	let wasRunning = false;

	const redraw = (): void => screen?.tui?.requestRender();
	const refOf = (source: string): SourceRef => describeSource(source, host.datasources(), host.folders(), host.cwd);
	const sourceTitle = (source: string): string => {
		const tool = datasourceSearchToolName(source);
		const entry = /^\/[^/]+$/u.test(source)
			? host.datasources().find(({ datasourceId }) => datasourceSearchToolName(datasourceId) === tool)
			: undefined;
		return entry === undefined ? refOf(source).title : datasourceTitle(entry);
	};
	const indexLine = (): IndexLine => describeIndex(screen?.index.current() ?? { kind: "never" }, Date.now());

	const refresh = new RefreshControl(host, (error) => {
		if (screen === undefined) return;
		screen.index.refresh();
		const { ui } = screen.ctx;
		if (error !== undefined) {
			const { title, reason } = describeFailure(error, undefined);
			ui.notify([title, reason].filter((line) => line !== undefined).join(" "), "error");
			return;
		}
		const { glyph, text, action } = indexLine();
		ui.notify(["Index", glyph, text, ...(action === undefined ? [] : ["·", action])].join(" "), "info");
	});

	const refreshText = (outcome: RefreshOutcome): string => {
		switch (outcome) {
			case "started":
				return "Updating the index. Run /refresh stop to stop it.";
			case "queued":
				return "The index will be updated after this search.";
			case "already-running":
				return "The index is already being updated.";
			case "missing-folders": {
				const missing = host.folders().filter((folder) => !folder.available);
				const names = missing.map((folder) => oneLine(basename(folder.path))).join(", ");
				return `Not updated, because these folders are missing: ${names}. Reconnect them or change the config, then start AutoRAG again.`;
			}
			case "stopped":
				return "Stopping the index update.";
			case "nothing-to-stop":
				return "No index update is running from this window.";
		}
	};

	const footerModel = (ctx: ExtensionContext, foreignStatuses: number): FooterModel => {
		const model = connectedModel(ctx);
		const percent = model === undefined ? undefined : (ctx.getContextUsage()?.percent ?? undefined);
		return {
			mode: host.routeModes.mode,
			permission: host.permissions.mode,
			index: indexLine(),
			embeddingsDown: screen?.embeddingsDown ?? false,
			...(model === undefined ? {} : { model: model.id }),
			...(percent === undefined ? {} : { contextPercent: percent }),
			foreignStatuses,
		};
	};

	const welcomeModel = (ctx: ExtensionContext): WelcomeModel => {
		const model = connectedModel(ctx);
		return {
			version: host.version,
			cwdName: basename(host.cwd),
			configured: host.configured,
			...(model === undefined ? {} : { model: model.id, provider: model.provider }),
			folders: host.folders(),
			datasources: host.datasources().map(datasourceTitle),
			index: indexLine(),
			locale,
		};
	};

	const install = (pi: ExtensionAPI, ctx: ExtensionContext): Screen => {
		const { ui } = ctx;
		const paint = () => ui.theme;
		const checkHealth = (): void => {
			host.embeddingHealth().then(
				({ alive }) => {
					if (current.embeddingsDown === !alive) return;
					current.embeddingsDown = !alive;
					redraw();
				},
				() => undefined,
			);
		};
		const timer = setInterval(checkHealth, HEALTH_POLL_MS);
		timer.unref();
		const index = watchIndex(() => host.readIndex(), redraw);
		const unsubscribe = host.progress.subscribe(({ active }) => {
			if (active) current.conversation = true;
		});
		const current: Screen = {
			pi,
			ctx,
			index,
			embeddingsDown: false,
			conversation: hasConversation(ctx),
			release: () => {
				clearInterval(timer);
				index.stop();
				unsubscribe();
			},
		};

		ui.setEditorComponent((tui, theme, keybindings) => {
			const editor = new PromptEditor(tui, theme, keybindings, {
				placeholder: PLACEHOLDER,
				history,
				historyText: (text) => originalUserText(text) ?? text,
				paint,
				onEmptyInterrupt: () => {
					if (!host.searchRunning()) return false;
					host.interrupt();
					return true;
				},
			});
			current.tui = tui;
			current.editor = editor;
			return editor;
		});
		ui.setFooter((tui, _theme, data) => {
			current.tui = tui;
			return createFooter(() => footerModel(ctx, data.getExtensionStatuses().size), paint);
		});
		const saved = { ...host.settings.getGlobalSettings(), ...host.settings.getProjectSettings() };
		if (saved.quietStartup !== true) {
			let shown: WelcomeModel | undefined;
			const read = (): WelcomeModel => {
				if (shown === undefined || !current.conversation) shown = welcomeModel(ctx);
				return shown;
			};
			ui.setHeader((tui) => {
				const header = createWelcome(
					read,
					() => tui.terminal.rows,
					paint,
					() => logoInk(ui.theme),
					(width) => rowBelow(tui, header, width),
				);
				return header;
			});
		}
		ui.addAutocompleteProvider(wrapCompletion);
		ui.setHiddenThinkingLabel("");
		checkHealth();
		return current;
	};

	const acceptsGlobalKeys = (): boolean => screen?.editor?.focused ?? true;

	const refreshTitle = (): void => {
		const running = host.searchRunning();
		const settled = wasRunning && !running;
		wasRunning = running;
		if (screen === undefined) return;
		if (settled) {
			screen.tui?.invalidate();
			redraw();
		}
		try {
			const { sessionManager, ui } = screen.ctx;
			ui.setTitle(terminalTitle(sessionManager.getSessionName(), basename(host.cwd), running));
		} catch {}
	};

	const interfaceExtension: ExtensionFactory = (pi) => {
		registerUserText(pi);
		registerToolRows(pi, { cwd: host.cwd, folders: () => host.folders(), sourceTitle });
		registerNotices(pi);
		registerSourcesBlock(pi, store, refOf);
		registerCommands(pi, {
			host,
			store,
			refOf,
			indexLine,
			startRefresh: () => {
				const text = refreshText(refresh.start());
				screen?.index.refresh();
				return text;
			},
			stopRefresh: () => refreshText(refresh.stop()),
		});
		pi.on("session_start", (_event, ctx) => {
			screen?.release();
			screen = undefined;
			if (ctx.mode !== "tui") return;
			screen = install(pi, ctx);
			refreshTitle();
		});
		pi.on("session_shutdown", async ({ reason }) => {
			screen?.release();
			screen = undefined;
			if (reason === "quit") await refresh.dispose();
		});
		installActivity(pi, host, { keysActive: acceptsGlobalKeys, sourceTitle });
	};

	const citationExtension: ExtensionFactory = (pi) => {
		registerCitations(pi, {
			numbers: host.numbers,
			sourceOf: (id) => host.evidenceSource(id),
			isCitableFile: (path) => host.isCitableFile(path),
			refOf,
			rejectedIn: (answer) => store.rejectedIn(answer),
			running: () => host.searchRunning(),
			hyperlinks: () => getCapabilities().hyperlinks,
		});
	};

	return {
		extensions: [interfaceExtension, citationExtension],
		select: createSelectDialog(() => screen?.ctx),
		acceptsGlobalKeys,
		describeFailure,
		showSources: (sources) => {
			if (!hasSourceNews(sources)) return;
			store.add(sources, screen?.ctx.sessionManager.getBranch());
			screen?.pi.appendEntry(SOURCES_ENTRY, sources);
		},
		showInterrupted: (question) => {
			const data: InterruptedData = question === undefined ? {} : { question };
			screen?.pi.appendEntry(INTERRUPTED_ENTRY, data);
		},
		requestWriteAccess: async (reason) =>
			screen === undefined ? false : requestWriteAccess(screen.ctx, host.permissions, reason),
		refreshTitle,
	};
}
