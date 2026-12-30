import { API_PATH, DEFAULT_DAZZI_TRANSCRIPTION_MODEL_ID, resolveBaseUrl } from "../cloud/config.ts";
import { readDazziLoginToken } from "../cloud/credential.ts";
import {
	AUDIO_TRANSCRIPTION_PROVIDERS,
	type AudioTranscriptionParserOptions,
	type AudioVadOptions,
	audioTranscriptionProviderSpec,
	createHttpAudioTranscriber,
	createLocalInlAudioTranscriber,
	DEFAULT_GOOGLE_STT_MAX_CHUNK_SEC,
	DEFAULT_LOCAL_AUDIO_CONCURRENCY,
	DEFAULT_LOCAL_AUDIO_MAX_CHUNK_SEC,
	DEFAULT_LOCAL_AUDIO_TRANSCRIPTION_MODEL,
	GOOGLE_STT_MODEL_ID,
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
		const envOnly = env.AUTORAG_AUTH_MODE === "environment" || process.env.AUTORAG_AUTH_MODE === "environment";
		const dazziKey = cfg.apiKeyEnv || envOnly ? undefined : readDazziLoginToken(params.agentDir);
		if (dazziKey) {
			provider = "dazzi";
			apiKey = dazziKey;
			baseUrl = cfg.baseUrl ?? `${resolveBaseUrl(env)}${API_PATH}`;
		} else {
			const remoteProviders = Object.values(AUDIO_TRANSCRIPTION_PROVIDERS).filter(
				(candidate) => candidate.id !== LOCAL_AUDIO_TRANSCRIPTION_PROVIDER && candidate.id !== "dazzi",
			);
			const matched =
				cfg.apiKeyEnv === undefined
					? remoteProviders.find((candidate) => {
							const envName = candidate.defaultApiKeyEnv;
							if (envName === undefined) return false;
							const val = env[envName];
							return typeof val === "string" && val.trim().length > 0;
						})
					: undefined;
			const spec = matched ?? audioTranscriptionProviderSpec("openrouter")!;
			provider = spec.id;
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
		const keyEnv = cfg.apiKeyEnv ?? spec?.defaultApiKeyEnv;
		apiKey = keyEnv ? env[keyEnv] : undefined;
		baseUrl = cfg.baseUrl ?? spec?.defaultBaseUrl ?? "";
		sendZdr = spec?.sendZdr === true;
	}

	if (!baseUrl) {
		throw new Error(`audioParse provider '${provider}' requires baseUrl to be configured.`);
	}
	if (!apiKey) {
		const spec = audioTranscriptionProviderSpec(provider);
		const keyEnv = cfg.apiKeyEnv ?? spec?.defaultApiKeyEnv;
		throw new Error(
			provider === "dazzi"
				? "audioParse requires Dazzi Models sign-in (/login) or an OpenRouter API key (OPENROUTER_API_KEY)."
				: `audioParse requires ${keyEnv ?? "an API key (apiKeyEnv)"} to be set for provider '${provider}'.`,
		);
	}

	const providerDefaultModel = audioTranscriptionProviderSpec(provider)?.models[0]?.id;
	const model = cfg.model ?? providerDefaultModel ?? DEFAULT_DAZZI_TRANSCRIPTION_MODEL_ID;

	const transcriber = createHttpAudioTranscriber({
		baseUrl,
		apiKey,
		model,
		sendZdr,
	});

	const needsGoogleSttChunkCap =
		model === GOOGLE_STT_MODEL_ID || (provider === "dazzi" && model === DEFAULT_DAZZI_TRANSCRIPTION_MODEL_ID);
	const vad: AudioVadOptions | undefined = needsGoogleSttChunkCap
		? {
				...cfg.vad,
				maxChunkSec: Math.min(
					cfg.vad?.maxChunkSec ?? DEFAULT_GOOGLE_STT_MAX_CHUNK_SEC,
					DEFAULT_GOOGLE_STT_MAX_CHUNK_SEC,
				),
			}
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
