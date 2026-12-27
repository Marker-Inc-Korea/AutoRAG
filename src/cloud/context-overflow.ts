import {
	type Api,
	type AssistantMessageEventStream,
	createAssistantMessageEventStream,
	isContextOverflow,
	type Model,
	type SimpleStreamOptions,
	type TranscriptContext,
} from "@earendil-works/pi-ai";
import { getApiProvider } from "@earendil-works/pi-ai/compat";

const lastEstimates = new Map<string, number | (() => number)>();
const ceilings = new Map<string, number>();
const modelKey = (model: Pick<Model<Api>, "provider" | "id">): string => `${model.provider}/${model.id}`;

export function recordRequestEstimate(
	model: Pick<Model<Api>, "provider" | "id">,
	estimatedTokens: number | (() => number),
): void {
	lastEstimates.set(modelKey(model), estimatedTokens);
}

export function noteContextOverflow(model: Pick<Model<Api>, "provider" | "id">): void {
	const key = modelKey(model);
	const raw = lastEstimates.get(key);
	if (raw === undefined) return;
	const failed = typeof raw === "function" ? raw() : raw;
	lastEstimates.set(key, failed);
	ceilings.set(key, Math.min(Math.floor(failed / 2), ceilings.get(key) ?? Number.POSITIVE_INFINITY));
}

export function contextOverflowCeiling(model: Pick<Model<Api>, "provider" | "id">): number | undefined {
	return ceilings.get(modelKey(model));
}

export function streamDazziSimple(
	model: Model<Api>,
	context: TranscriptContext,
	options?: SimpleStreamOptions,
): AssistantMessageEventStream {
	const api = getApiProvider(model.api);
	if (api === undefined) throw new Error(`No API provider registered for api: ${model.api}`);
	const inner = api.streamSimple(model, context, options);
	const stream = createAssistantMessageEventStream();
	void (async () => {
		try {
			for await (const event of inner) {
				if (event.type === "error" && event.error.stopReason === "error" && isContextOverflow(event.error)) {
					noteContextOverflow(model);
				}
				stream.push(event);
			}
		} finally {
			stream.end();
		}
	})();
	return stream;
}
