import type { ExtensionAPI, ExtensionFactory } from "@earendil-works/pi-coding-agent";

const FAST_PHASE_PASSTHROUGH_TOOLS = new Set(["web_search", "web_fetch", "ask_user"]);

export const DEFAULT_FAST_GREP_TOOL_CAP = 5;

export interface FastPhaseParallelPrefetchOptions {
	readonly toolCap?: number;
}

export interface FastPhaseParallelState {
	readonly baselinePromise: Promise<string>;
	baselineReady: string | undefined;
	baselineSettled: boolean;
	baselineInjected: boolean;
	explorationCalls: number;
	readonly toolCap: number;
	stopReason?: "baseline-injected" | "tool-cap" | "fast-answered";
	readonly abortSignal?: AbortSignal;
}

function awaitBaselineOrAbort(baselinePromise: Promise<string>, signal?: AbortSignal): Promise<string> {
	if (signal === undefined) return baselinePromise.catch(() => "");
	if (signal.aborted) return Promise.resolve("");
	return new Promise<string>((resolve) => {
		const onAbort = (): void => resolve("");
		signal.addEventListener("abort", onAbort, { once: true });
		void baselinePromise.then(
			(value) => {
				signal.removeEventListener("abort", onAbort);
				resolve(value);
			},
			() => {
				signal.removeEventListener("abort", onAbort);
				resolve("");
			},
		);
	});
}

export function buildInjectedBaselineBlock(baseline: string, reason: "arrived" | "tool-cap"): string {
	const header =
		reason === "tool-cap"
			? `[Baseline retrieval evidence arrived — exploration limit reached]`
			: `[Baseline retrieval evidence arrived]`;
	return (
		`\n\n---\n${header}\n` +
		`The reranked MinSync + datasource baseline for this query is now ready:\n\n` +
		`${baseline}\n\n` +
		`IMPORTANT: Stop calling further search/read/grep tools now. Write your immediate fast answer as plain text with inline [eN] citations from the confirmed evidence above (if the question targets the user's records and is unconfirmed, reply with one short line stating it is not confirmed yet and do not pad with unrelated hits or searched keywords; if it is a general-knowledge question with no relevant local hits, ignore unrelated hits and answer directly without citing them). Never mention internal search mechanics (grep, baseline arrival, stopped tools, or verification passes) in your answer.`
	);
}

export function createFastPhaseParallelExtension(getState: () => FastPhaseParallelState | undefined): ExtensionFactory {
	return (pi: ExtensionAPI) => {
		pi.on("tool_call", async (event) => {
			const state = getState();
			if (state === undefined) return;
			if (FAST_PHASE_PASSTHROUGH_TOOLS.has(event.toolName)) return;
			if (state.baselineInjected) {
				return {
					block: true,
					reason:
						`Reranked MinSync + datasource baseline has already been delivered in this fast pass. ` +
						`Do NOT call more tools now — emit your best immediate fast answer as plain text with [eN] citations.`,
				};
			}
			if (state.baselineReady !== undefined) {
				state.baselineInjected = true;
				state.stopReason = "baseline-injected";
				return {
					block: true,
					reason: buildInjectedBaselineBlock(state.baselineReady, "arrived"),
				};
			}
			if (state.explorationCalls >= state.toolCap) {
				const baseline = await awaitBaselineOrAbort(state.baselinePromise, state.abortSignal);
				state.baselineReady = baseline;
				state.baselineSettled = true;
				state.baselineInjected = true;
				state.stopReason = "tool-cap";
				return {
					block: true,
					reason: buildInjectedBaselineBlock(baseline, "tool-cap"),
				};
			}
		});

		pi.on("tool_result", async (event) => {
			const state = getState();
			if (state === undefined) return;
			if (FAST_PHASE_PASSTHROUGH_TOOLS.has(event.toolName)) return;
			state.explorationCalls += 1;
			if (state.baselineInjected) return;

			let injectionReason: "arrived" | "tool-cap" | undefined;
			let baseline: string | undefined;
			if (state.baselineReady !== undefined) {
				baseline = state.baselineReady;
				injectionReason = "arrived";
			} else if (state.explorationCalls >= state.toolCap) {
				baseline = await awaitBaselineOrAbort(state.baselinePromise, state.abortSignal);
				state.baselineReady = baseline;
				state.baselineSettled = true;
				injectionReason = "tool-cap";
			}
			if (baseline === undefined || injectionReason === undefined) return;

			state.baselineInjected = true;
			state.stopReason = injectionReason === "tool-cap" ? "tool-cap" : "baseline-injected";
			const block = buildInjectedBaselineBlock(baseline, injectionReason);
			return {
				content: [...event.content, { type: "text" as const, text: block }],
			};
		});
	};
}
