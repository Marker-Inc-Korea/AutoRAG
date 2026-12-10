import { normalizeBaseUrl } from "../cloud/config.ts";
import { redactSecrets, secretRedactionEnabled } from "../privacy/index.ts";

export const TRANSCRIPT_TRANSLATION_MODEL = "qwen-mt-flash";
export const DEFAULT_TRANSLATION_HTTP_TIMEOUT_MS = 60_000;

export type TranscriptTranslator = (text: string, signal?: AbortSignal) => Promise<string>;

export interface TranscriptTranslatorOptions {
	readonly baseUrl: string;
	readonly apiKey: string;
	readonly targetLang: string;
	readonly fetchImpl?: typeof fetch;
	readonly timeoutMs?: number;
}

export function createTranscriptTranslator(options: TranscriptTranslatorOptions): TranscriptTranslator {
	const baseUrl = normalizeBaseUrl(options.baseUrl);
	const timeoutMs = options.timeoutMs ?? DEFAULT_TRANSLATION_HTTP_TIMEOUT_MS;
	const doFetch = options.fetchImpl ?? fetch;

	return async (text: string, signal?: AbortSignal): Promise<string> => {
		const outboundText = secretRedactionEnabled() ? redactSecrets(text) : text;
		const timeoutSignal = AbortSignal.timeout(timeoutMs);
		const combinedSignal = signal ? AbortSignal.any([signal, timeoutSignal]) : timeoutSignal;
		const response = await doFetch(`${baseUrl}/chat/completions`, {
			method: "POST",
			headers: {
				"Content-Type": "application/json",
				Authorization: `Bearer ${options.apiKey}`,
			},
			body: JSON.stringify({
				model: TRANSCRIPT_TRANSLATION_MODEL,
				messages: [{ role: "user", content: outboundText }],
				stream: false,
				translation_options: { source_lang: "auto", target_lang: options.targetLang },
			}),
			signal: combinedSignal,
		});
		if (!response.ok) {
			const detail = await response.text().catch(() => "");
			throw new Error(`Transcript translation failed (HTTP ${response.status}): ${detail.slice(0, 300)}`);
		}
		const payload = (await response.json()) as {
			readonly choices?: readonly { readonly message?: { readonly content?: unknown } }[];
		};
		const content = payload.choices?.[0]?.message?.content;
		const translated = typeof content === "string" ? content.trim() : "";
		if (translated.length === 0) {
			throw new Error("Transcript translation returned an empty response.");
		}
		return translated.replace(/\s*\n\s*/gu, " ");
	};
}
