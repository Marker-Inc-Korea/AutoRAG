import { API_PATH, DEFAULT_DAZZI_TRANSCRIPTION_MODEL_ID, resolveBaseUrl } from "../cloud/config.ts";
import { readDazziLoginToken } from "../cloud/credential.ts";
import {
	type AudioTranscriptionParserOptions,
	type AudioVadOptions,
	audioTranscriptionProviderSpec,
	createChatAudioTranscriber,
	createHttpAudioTranscriber,
	createLocalInlAudioTranscriber,
	DEFAULT_LOCAL_AUDIO_CONCURRENCY,
	DEFAULT_LOCAL_AUDIO_MAX_CHUNK_SEC,
	DEFAULT_LOCAL_AUDIO_TRANSCRIPTION_MODEL,
	LOCAL_AUDIO_TRANSCRIPTION_PROVIDER,
} from "../parser/audio-transcribe.ts";

export interface AudioParseAgentOptions {
	readonly enabled?: boolean;
	readonly provider?: string;
	readonly model?: string;
	readonly device?: string;
	readonly dtype?: string;
	readonly baseUrl?: string;
	readonly apiKeyEnv?: string;
	readonly language?: string;
	readonly includeVideo?: boolean;
	readonly vad?: AudioVadOptions;
	readonly concurrency?: number;
	readonly maxDurationSec?: number;
}

export function resolveAudioParserOptions(params: {
	readonly audioParse: AudioParseAgentOptions | false | undefined;
	readonly agentDir?: string;
	readonly env?: NodeJS.ProcessEnv;
}): AudioTranscriptionParserOptions | undefined {
	const cfg = params.audioParse;
	if (cfg === undefined || cfg === false || cfg.enabled === false) return undefined;

	const env = params.env ?? process.env;
	const explicitProvider = cfg.provider?.trim();

	if (explicitProvider === LOCAL_AUDIO_TRANSCRIPTION_PROVIDER || explicitProvider === "inl") {
		const model = cfg.model?.trim() || DEFAULT_LOCAL_AUDIO_TRANSCRIPTION_MODEL;
		const transcriber = cfg.baseUrl
			? createHttpAudioTranscriber({
					baseUrl: cfg.baseUrl,
					model,
				})
			: createLocalInlAudioTranscriber({
					model,
					...(cfg.device !== undefined ? { device: cfg.device } : {}),
					...(cfg.dtype !== undefined ? { dtype: cfg.dtype } : {}),
					env,
				});
		const vad: AudioVadOptions = {
			...cfg.vad,
			maxChunkSec: cfg.vad?.maxChunkSec ?? DEFAULT_LOCAL_AUDIO_MAX_CHUNK_SEC,
		};
		return {
			transcriber,
			model,
			...(cfg.language !== undefined ? { language: cfg.language } : {}),
			...(cfg.includeVideo !== undefined ? { includeVideo: cfg.includeVideo } : {}),
			vad,
			concurrency: cfg.concurrency ?? DEFAULT_LOCAL_AUDIO_CONCURRENCY,
			...(cfg.maxDurationSec !== undefined ? { maxDurationSec: cfg.maxDurationSec } : {}),
			env,
		};
	}

	let provider: string;
	let apiKey: string | undefined;
	let baseUrl: string;
	let sendZdr = false;

	if (explicitProvider === undefined || explicitProvider === "") {
		const dazziKey = cfg.apiKeyEnv ? undefined : readDazziLoginToken(params.agentDir);
		if (dazziKey) {
			provider = "dazzi";
			apiKey = dazziKey;
			baseUrl = cfg.baseUrl ?? `${resolveBaseUrl(env)}${API_PATH}`;
		} else {
			const spec = audioTranscriptionProviderSpec("openrouter")!;
			provider = "openrouter";
			apiKey = env[cfg.apiKeyEnv ?? spec.defaultApiKeyEnv ?? "OPENROUTER_API_KEY"];
			baseUrl = cfg.baseUrl ?? spec.defaultBaseUrl;
			sendZdr = spec.sendZdr === true;
		}
	} else if (explicitProvider === "dazzi") {
		provider = "dazzi";
		apiKey = cfg.apiKeyEnv ? env[cfg.apiKeyEnv] : readDazziLoginToken(params.agentDir);
		baseUrl = cfg.baseUrl ?? `${resolveBaseUrl(env)}${API_PATH}`;
	} else {
		const spec = audioTranscriptionProviderSpec(explicitProvider);
		provider = explicitProvider;
		const keyEnvNames = cfg.apiKeyEnv
			? [cfg.apiKeyEnv]
			: [spec?.defaultApiKeyEnv, spec?.fallbackApiKeyEnv].filter((name): name is string => name !== undefined);
		apiKey = keyEnvNames.map((name) => env[name]).find((value) => value !== undefined && value !== "");
		const envBaseUrl = spec?.baseUrlEnv ? env[spec.baseUrlEnv] : undefined;
		baseUrl = cfg.baseUrl ?? (envBaseUrl || undefined) ?? spec?.defaultBaseUrl ?? "";
		sendZdr = spec?.sendZdr === true;
	}

	if (!baseUrl) {
		throw new Error(`audioParse provider '${provider}' requires baseUrl to be configured.`);
	}
	if (!apiKey) {
		const spec = audioTranscriptionProviderSpec(provider);
		const keyEnv =
			cfg.apiKeyEnv ?? ([spec?.defaultApiKeyEnv, spec?.fallbackApiKeyEnv].filter(Boolean).join(" or ") || undefined);
		throw new Error(
			provider === "dazzi"
				? "audioParse requires Dazzi Models sign-in (/login) or an OpenRouter API key (OPENROUTER_API_KEY)."
				: `audioParse requires ${keyEnv ?? "an API key (apiKeyEnv)"} to be set for provider '${provider}'.`,
		);
	}

	const providerSpec = audioTranscriptionProviderSpec(provider);
	const model = cfg.model ?? providerSpec?.models[0]?.id ?? DEFAULT_DAZZI_TRANSCRIPTION_MODEL_ID;

	const transcriber =
		providerSpec?.protocol === "chat-input-audio"
			? createChatAudioTranscriber({ baseUrl, apiKey, model })
			: createHttpAudioTranscriber({ baseUrl, apiKey, model, sendZdr });

	const vad =
		providerSpec?.defaultMaxChunkSec !== undefined
			? { ...cfg.vad, maxChunkSec: cfg.vad?.maxChunkSec ?? providerSpec.defaultMaxChunkSec }
			: cfg.vad;

	return {
		transcriber,
		model,
		...(cfg.language !== undefined ? { language: cfg.language } : {}),
		...(cfg.includeVideo !== undefined ? { includeVideo: cfg.includeVideo } : {}),
		...(vad !== undefined ? { vad } : {}),
		...(cfg.concurrency !== undefined ? { concurrency: cfg.concurrency } : {}),
		...(cfg.maxDurationSec !== undefined ? { maxDurationSec: cfg.maxDurationSec } : {}),
		env,
	};
}
