import { API_PATH, DEFAULT_DAZZI_TRANSCRIPTION_MODEL_ID, resolveBaseUrl } from "../cloud/config.ts";
import { readDazziLoginToken } from "../cloud/credential.ts";
import {
	type AudioTranscriptionParserOptions,
	type AudioVadOptions,
	createHttpAudioTranscriber,
} from "../parser/audio-transcribe.ts";

export interface AudioParseAgentOptions {
	readonly enabled?: boolean;
	readonly provider?: "dazzi" | "openrouter";
	readonly model?: string;
	readonly baseUrl?: string;
	readonly apiKeyEnv?: string;
	readonly language?: string;
	readonly includeVideo?: boolean;
	readonly vad?: AudioVadOptions;
	readonly concurrency?: number;
	readonly maxDurationSec?: number;
}

const OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1";

export function resolveAudioParserOptions(params: {
	readonly audioParse: AudioParseAgentOptions | false | undefined;
	readonly agentDir?: string;
	readonly env?: NodeJS.ProcessEnv;
}): AudioTranscriptionParserOptions | undefined {
	const cfg = params.audioParse;
	if (cfg === undefined || cfg === false || cfg.enabled === false) return undefined;

	const env = params.env ?? process.env;
	const model = cfg.model ?? DEFAULT_DAZZI_TRANSCRIPTION_MODEL_ID;
	const explicitProvider = cfg.provider;

	let provider: "dazzi" | "openrouter";
	let apiKey: string | undefined;
	let baseUrl: string;

	if (explicitProvider === "openrouter") {
		provider = "openrouter";
		apiKey = env[cfg.apiKeyEnv ?? "OPENROUTER_API_KEY"];
		baseUrl = cfg.baseUrl ?? OPENROUTER_BASE_URL;
	} else if (explicitProvider === "dazzi") {
		provider = "dazzi";
		apiKey = cfg.apiKeyEnv ? env[cfg.apiKeyEnv] : readDazziLoginToken(params.agentDir);
		baseUrl = cfg.baseUrl ?? `${resolveBaseUrl(env)}${API_PATH}`;
	} else {
		const dazziKey = cfg.apiKeyEnv ? undefined : readDazziLoginToken(params.agentDir);
		if (dazziKey) {
			provider = "dazzi";
			apiKey = dazziKey;
			baseUrl = cfg.baseUrl ?? `${resolveBaseUrl(env)}${API_PATH}`;
		} else {
			provider = "openrouter";
			apiKey = env[cfg.apiKeyEnv ?? "OPENROUTER_API_KEY"];
			baseUrl = cfg.baseUrl ?? OPENROUTER_BASE_URL;
		}
	}

	if (!apiKey) {
		throw new Error(
			provider === "dazzi"
				? "audioParse requires Dazzi Models sign-in (/login) or an OpenRouter API key (OPENROUTER_API_KEY)."
				: `audioParse requires ${cfg.apiKeyEnv ?? "OPENROUTER_API_KEY"} to be set.`,
		);
	}

	const transcriber = createHttpAudioTranscriber({
		baseUrl,
		apiKey,
		model,
		sendZdr: provider === "openrouter",
	});

	return {
		transcriber,
		model,
		...(cfg.language !== undefined ? { language: cfg.language } : {}),
		...(cfg.includeVideo !== undefined ? { includeVideo: cfg.includeVideo } : {}),
		...(cfg.vad !== undefined ? { vad: cfg.vad } : {}),
		...(cfg.concurrency !== undefined ? { concurrency: cfg.concurrency } : {}),
		...(cfg.maxDurationSec !== undefined ? { maxDurationSec: cfg.maxDurationSec } : {}),
		env,
	};
}
