import type { ExtensionAPI, ExtensionContext, ExtensionFactory } from "@earendil-works/pi-coding-agent";
import { ensureInlDaemon, probeInlDaemon, stopInlDaemon } from "../embedding/daemon.ts";
import type { EmbedderHealth, ManagedEmbedder } from "../embedding/embedder.ts";

interface SessionFooter {
	setStatus(text: string | undefined): void;
	notify(message: string, type: "info" | "warning" | "error"): void;
}

export const EMBEDDING_STATUS_KEY = "autorag-embedding";
export const EMBEDDING_TOGGLE_KEY = "ctrl+shift+e";
const POLL_INTERVAL_MS = 15_000;

const EMBEDDING_ACTIONS = ["on", "off", "toggle", "status"] as const;
type EmbeddingAction = (typeof EMBEDDING_ACTIONS)[number];

function describeHealth(health: EmbedderHealth): string {
	if (health.alive)
		return `Embedding backend: ${health.backend}${health.detail === undefined ? "" : ` (${health.detail})`}.`;
	return `No embedding backend is alive${health.detail === undefined ? "" : `: ${health.detail}`}. Run /embedding on, or set minSync.embedder to a remote endpoint.`;
}

export interface EmbeddingControlsOptions {
	readonly embedder: ManagedEmbedder;
	readonly remote: boolean;
	readonly resolveMinSyncBinary?: () => Promise<string>;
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
	return (pi: ExtensionAPI) => {
		let timer: NodeJS.Timeout | undefined;
		let busy = false;
		let generation = 0;

		const ui = (ctx: ExtensionContext): SessionFooter => {
			const mine = generation;
			return {
				setStatus: (text: string | undefined): void => {
					if (generation === mine) ctx.ui.setStatus(EMBEDDING_STATUS_KEY, text);
				},
				notify: (message: string, type: "info" | "warning" | "error"): void => {
					if (generation === mine) ctx.ui.notify(message, type);
				},
			};
		};

		const refresh = async (target: SessionFooter): Promise<void> => {
			try {
				target.setStatus(embeddingStatusText(await options.embedder.health()));
			} catch {
				target.setStatus("embedding: unknown");
			}
		};

		pi.on("session_start", (_event, ctx) => {
			if (!ctx.hasUI) return;
			generation += 1;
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
			try {
				const running = await probeInlDaemon();
				if (running !== undefined && action === "on") {
					target.notify(`An embedding daemon is already running at ${running.baseUrl}.`, "info");
				} else if (running === undefined && action === "off") {
					target.notify("No embedding daemon is running.", "info");
				} else if (running !== undefined) {
					const stopped = await stopInlDaemon();
					target.notify(`Stopped the embedding daemon (pid ${stopped?.pid ?? "?"}).`, "info");
				} else {
					target.setStatus("embedding: starting… (first start may download the model)");
					const started = await ensureInlDaemon({
						idleTimeoutSeconds: 0,
						...(options.resolveMinSyncBinary === undefined
							? {}
							: { resolveMinSyncBinary: options.resolveMinSyncBinary }),
					});
					const launcher = started.launcher === "minsync" ? "minsync serve" : "inl serve";
					target.notify(`Started ${launcher} at ${started.baseUrl}.`, "info");
				}
			} catch (error) {
				target.notify(error instanceof Error ? error.message : String(error), "error");
			} finally {
				busy = false;
				await refresh(target);
			}
		};

		pi.registerShortcut(EMBEDDING_TOGGLE_KEY, {
			description: "Start or stop the local embedding daemon (inl serve)",
			handler: (ctx) => act("toggle", ctx),
		});

		pi.registerCommand("embedding", {
			description: "Embedding daemon: /embedding [on|off|toggle|status] (no argument: toggle)",
			getArgumentCompletions: (prefix) => {
				const matches = EMBEDDING_ACTIONS.filter((name) => name.startsWith(prefix.trim().toLowerCase()));
				return matches.length === 0 ? null : matches.map((name) => ({ value: name, label: name }));
			},
			handler: async (args, ctx) => {
				const word = args.trim().toLowerCase();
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
