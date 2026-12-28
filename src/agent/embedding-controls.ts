import type { ExtensionAPI, ExtensionContext, ExtensionFactory } from "@earendil-works/pi-coding-agent";
import { ensureInlDaemon, probeInlDaemon, stopInlDaemon } from "../embedding/daemon.ts";
import type { EmbedderHealth, ManagedEmbedder } from "../embedding/embedder.ts";
import type { SelectDialog } from "../tui/contract.ts";

interface SessionFooter {
	setStatus(text: string | undefined): void;
	notify(message: string, type: "info" | "warning" | "error"): void;
}

export const EMBEDDING_STATUS_KEY = "autorag-embedding";
export const EMBEDDING_TOGGLE_KEY = "ctrl+shift+e";
const POLL_INTERVAL_MS = 15_000;

const EMBEDDING_ACTIONS = ["on", "off", "toggle", "status"] as const;
type EmbeddingAction = (typeof EMBEDDING_ACTIONS)[number];

const START_CHOICE = "Start the embedding daemon";
const STOP_CHOICE = "Stop the embedding daemon";
const KEEP_CHOICE = "Leave it as it is";
const DAEMON_OFF =
	"Start the embedding daemon? Without it, AutoRAG finds documents by their words but not by their meaning.";
const KEEP_RUNNING_CHOICE = "Keep it running";

function describeHealth(health: EmbedderHealth): string {
	if (health.alive)
		return `Embedding backend: ${health.backend}${health.detail === undefined ? "" : ` (${health.detail})`}.`;
	return `No embedding backend is alive${health.detail === undefined ? "" : `: ${health.detail}`}. Run /embedding on, or set minSync.embedder to a remote endpoint.`;
}

export interface EmbeddingControlsOptions {
	readonly embedder: ManagedEmbedder;
	readonly remote: boolean;
	readonly resolveMinSyncBinary?: () => Promise<string>;
	readonly keysActive?: () => boolean;
	readonly selectWith?: () => SelectDialog | undefined;
	readonly terminal?: boolean;
}

export function embeddingStatusText(health: EmbedderHealth, toggleKey: string = EMBEDDING_TOGGLE_KEY): string {
	if (health.backend === "remote") {
		return health.alive ? "embedding: remote ● up" : `embedding: remote ○ down (${health.detail ?? "no answer"})`;
	}
	if (health.backend === "daemon") return "embedding: daemon ● up";
	if (health.backend === "in-process") return "embedding: in-process ●";
	return `embedding: off ○ (/embedding on, or ${toggleKey}, starts inl serve)`;
}

export function createEmbeddingControls(options: EmbeddingControlsOptions): ExtensionFactory {
	const terminal = options.terminal === true;
	return (pi: ExtensionAPI) => {
		let timer: NodeJS.Timeout | undefined;
		let busy = false;
		let generation = 0;

		const ui = (ctx: ExtensionContext): SessionFooter => {
			const mine = generation;
			return {
				setStatus: (text: string | undefined): void => {
					if (!terminal && generation === mine) ctx.ui.setStatus(EMBEDDING_STATUS_KEY, text);
				},
				notify: (message: string, type: "info" | "warning" | "error"): void => {
					if (generation === mine) ctx.ui.notify(message, type);
				},
			};
		};

		const select = (ctx: ExtensionContext, title: string, choices: readonly string[]): Promise<string | undefined> =>
			options.selectWith?.()?.(title, choices, { leaveOnTyping: true }) ?? ctx.ui.select(title, [...choices]);

		const mayStop = async (ctx: ExtensionContext): Promise<boolean> =>
			!terminal ||
			(await select(ctx, "Stop the embedding daemon? Other AutoRAG windows may be using it.", [
				KEEP_RUNNING_CHOICE,
				STOP_CHOICE,
			])) === STOP_CHOICE;

		const refresh = async (target: SessionFooter): Promise<void> => {
			if (terminal) return;
			try {
				target.setStatus(embeddingStatusText(await options.embedder.health()));
			} catch {
				target.setStatus("embedding: unknown");
			}
		};

		pi.on("session_start", (_event, ctx) => {
			if (!ctx.hasUI) return;
			generation += 1;
			if (terminal) return;
			const target = ui(ctx);
			void refresh(target);
			clearInterval(timer);
			timer = setInterval(() => {
				if (!busy) void refresh(target);
			}, POLL_INTERVAL_MS);
			timer.unref();
		});
		pi.on("session_shutdown", () => {
			generation += 1;
			clearInterval(timer);
			timer = undefined;
		});

		const start = async (target: SessionFooter): Promise<void> => {
			try {
				const started = await ensureInlDaemon({
					idleTimeoutSeconds: 0,
					...(options.resolveMinSyncBinary === undefined
						? {}
						: { resolveMinSyncBinary: options.resolveMinSyncBinary }),
				});
				const launcher = started.launcher === "minsync" ? "minsync serve" : "inl serve";
				target.notify(`Started ${launcher} at ${started.baseUrl}.`, "info");
			} catch (error) {
				target.notify(error instanceof Error ? error.message : String(error), "error");
			} finally {
				busy = false;
				await refresh(target);
			}
		};

		const act = async (action: EmbeddingAction, ctx: ExtensionContext): Promise<void> => {
			const target = ui(ctx);
			if (action === "status") {
				try {
					const health = await options.embedder.health();
					target.setStatus(embeddingStatusText(health));
					target.notify(describeHealth(health), health.alive ? "info" : "warning");
				} catch (error) {
					target.notify(error instanceof Error ? error.message : String(error), "error");
				}
				return;
			}
			if (options.remote) {
				target.notify("Embedding uses a remote endpoint; there is no local daemon to start or stop.", "info");
				return;
			}
			if (busy) {
				target.notify("The embedding daemon is already being started or stopped.", "info");
				return;
			}
			busy = true;
			let starting: Promise<void> | undefined;
			try {
				const running = await probeInlDaemon();
				if (running !== undefined && action === "on") {
					target.notify(`An embedding daemon is already running at ${running.baseUrl}.`, "info");
				} else if (running === undefined && action === "off") {
					target.notify("No embedding daemon is running.", "info");
				} else if (running !== undefined) {
					if (!(await mayStop(ctx))) return;
					const stopped = await stopInlDaemon();
					target.notify(`Stopped the embedding daemon (pid ${stopped?.pid ?? "?"}).`, "info");
				} else {
					target.setStatus("embedding: starting… (first start may download the model)");
					if (terminal)
						target.notify(
							"Starting the embedding daemon. The first start may download the model. You can keep asking.",
							"info",
						);
					starting = start(target);
				}
			} catch (error) {
				target.notify(error instanceof Error ? error.message : String(error), "error");
			} finally {
				if (starting === undefined) {
					busy = false;
					await refresh(target);
				}
			}
			if (!terminal) await starting;
		};

		const choose = async (ctx: ExtensionContext): Promise<void> => {
			if (options.remote) return act("status", ctx);
			let health: EmbedderHealth;
			try {
				health = await options.embedder.health();
			} catch (error) {
				ui(ctx).notify(error instanceof Error ? error.message : String(error), "error");
				return;
			}
			const running = health.backend === "daemon" && health.alive;
			const change = running ? STOP_CHOICE : START_CHOICE;
			const title = terminal && health.backend === "none" ? DAEMON_OFF : describeHealth(health);
			if ((await select(ctx, title, [change, KEEP_CHOICE])) !== change) return;
			await act(running ? "off" : "on", ctx);
		};

		pi.registerShortcut(EMBEDDING_TOGGLE_KEY, {
			description: "Start or stop the local embedding daemon (inl serve)",
			handler: (ctx) => {
				if (options.keysActive?.() === false) return;
				return act("toggle", ctx);
			},
		});

		pi.registerCommand("embedding", {
			description: terminal
				? "Embedding daemon: /embedding [on|off|toggle|status] (no argument: show and choose)"
				: "Embedding daemon: /embedding [on|off|toggle|status] (no argument: toggle)",
			getArgumentCompletions: (prefix) => {
				const matches = EMBEDDING_ACTIONS.filter((name) => name.startsWith(prefix.trim().toLowerCase()));
				return matches.length === 0 ? null : matches.map((name) => ({ value: name, label: name }));
			},
			handler: async (args, ctx) => {
				const word = args.trim().toLowerCase();
				if (terminal && word === "") return choose(ctx);
				const action = word === "" ? "toggle" : EMBEDDING_ACTIONS.find((name) => name === word);
				if (action === undefined) {
					ui(ctx).notify(
						`Unknown argument "${word}". Use /embedding [${EMBEDDING_ACTIONS.join("|")}].`,
						"warning",
					);
					return;
				}
				await act(action, ctx);
			},
		});
	};
}
