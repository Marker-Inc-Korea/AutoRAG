import type { WebSocketLike } from "../relay/protocol.ts";
import { defaultSocket } from "../relay/socket.ts";

export const DEFAULT_REALTIME_TRANSCRIPTION_MODEL = "qwen3-asr-flash-realtime";
export const REALTIME_SAMPLE_RATE = 16000;
export const REALTIME_CHUNK_BYTES = 3200;
export const DEFAULT_REALTIME_HANDSHAKE_TIMEOUT_MS = 15000;
const REALTIME_BYTES_PER_SECOND = REALTIME_SAMPLE_RATE * 2;

export type RealtimeWsFactory = (url: string, headers: Record<string, string>) => WebSocketLike;

export function realtimeUrlFromBaseUrl(baseUrl: string, model: string): string {
	const url = new URL(baseUrl);
	url.protocol = url.protocol === "https:" ? "wss:" : url.protocol === "http:" ? "ws:" : url.protocol;
	url.pathname = "/api-ws/v1/realtime";
	url.search = "";
	url.searchParams.set("model", model);
	url.hash = "";
	return url.toString();
}

export type RealtimeServerEvent =
	| { readonly kind: "session-created" }
	| { readonly kind: "session-updated" }
	| { readonly kind: "speech-started"; readonly itemId?: string }
	| { readonly kind: "partial"; readonly text: string }
	| { readonly kind: "sentence"; readonly transcript: string; readonly itemId?: string }
	| { readonly kind: "error"; readonly message: string }
	| { readonly kind: "other" };

export function parseRealtimeEvent(data: unknown): RealtimeServerEvent {
	if (typeof data !== "string") return { kind: "other" };
	let parsed: unknown;
	try {
		parsed = JSON.parse(data);
	} catch {
		return { kind: "error", message: data };
	}
	if (typeof parsed !== "object" || parsed === null) return { kind: "other" };
	const event = parsed as Record<string, unknown>;
	switch (event.type) {
		case "session.created":
			return { kind: "session-created" };
		case "session.updated":
			return { kind: "session-updated" };
		case "input_audio_buffer.speech_started":
			return { kind: "speech-started", itemId: eventItemId(event) };
		case "conversation.item.input_audio_transcription.text":
			return { kind: "partial", text: typeof event.text === "string" ? event.text : "" };
		case "conversation.item.input_audio_transcription.completed":
			return {
				kind: "sentence",
				transcript: typeof event.transcript === "string" ? event.transcript : "",
				itemId: eventItemId(event),
			};
		case "error":
			return { kind: "error", message: errorMessage(event.error) ?? data };
		default:
			return { kind: "other" };
	}
}

function eventItemId(event: Record<string, unknown>): string | undefined {
	return typeof event.item_id === "string" ? event.item_id : undefined;
}

function errorMessage(value: unknown): string | undefined {
	if (typeof value === "string" && value.length > 0) return value;
	if (typeof value === "object" && value !== null) {
		const message = (value as Record<string, unknown>).message;
		if (typeof message === "string" && message.length > 0) return message;
	}
	return undefined;
}

export function buildRealtimeSessionUpdate(language?: string): Record<string, unknown> {
	return {
		type: "session.update",
		session: {
			modalities: ["text"],
			input_audio_format: "pcm",
			sample_rate: REALTIME_SAMPLE_RATE,
			input_audio_transcription: language !== undefined ? { language } : {},
			turn_detection: { type: "server_vad", threshold: 0.0, silence_duration_ms: 400 },
		},
	};
}

export interface RealtimeSentence {
	readonly text: string;
	readonly startSec: number;
}

export interface RealtimeTranscribeSummary {
	readonly transcribed: number;
	readonly skipped: number;
}

export interface RealtimeTranscribeOptions {
	readonly url: string;
	readonly apiKey: string;
	readonly language?: string;
	readonly onSentence: (sentence: RealtimeSentence) => void | Promise<void>;
	readonly onPartial?: (text: string) => void;
	readonly signal?: AbortSignal;
	readonly wsFactory?: RealtimeWsFactory;
	readonly handshakeTimeoutMs?: number;
}

export interface RealtimeSession {
	feed(pcm: Uint8Array): void;
	close(): void;
	readonly done: Promise<RealtimeTranscribeSummary>;
}

function closeCode(event: unknown): number | undefined {
	if (typeof event === "object" && event !== null) {
		const code = (event as Record<string, unknown>).code;
		if (typeof code === "number") return code;
	}
	return undefined;
}

function closeReason(event: unknown): string {
	if (typeof event === "object" && event !== null) {
		const reason = (event as Record<string, unknown>).reason;
		if (typeof reason === "string") return reason;
	}
	return "";
}

export async function openRealtimeSession(opts: RealtimeTranscribeOptions): Promise<RealtimeSession> {
	const ws = (opts.wsFactory ?? defaultSocket)(opts.url, { Authorization: `Bearer ${opts.apiKey}` });
	let fedBytes = 0;
	const speechStartSecByItemId = new Map<string, number>();
	let speechStartSec: number | undefined;
	let transcribed = 0;
	let skipped = 0;
	let eventCounter = 0;
	let socketClosed = false;
	let settled = false;
	let appendError: Error | undefined;
	let pendingAppends: Promise<void> = Promise.resolve();

	let resolveOpened!: () => void;
	let rejectOpened!: (error: Error) => void;
	const opened = new Promise<void>((resolvePromise, rejectPromise) => {
		resolveOpened = resolvePromise;
		rejectOpened = rejectPromise;
	});
	let resolveDone!: (summary: RealtimeTranscribeSummary) => void;
	let rejectDone!: (error: Error) => void;
	const done = new Promise<RealtimeTranscribeSummary>((resolvePromise, rejectPromise) => {
		resolveDone = resolvePromise;
		rejectDone = rejectPromise;
	});
	void done.catch(() => undefined);

	const send = (message: Record<string, unknown>): void => {
		eventCounter += 1;
		ws.send(JSON.stringify({ event_id: `e${eventCounter}`, ...message }));
	};
	const closeSocket = (): void => {
		if (socketClosed) return;
		socketClosed = true;
		try {
			ws.close();
		} catch {}
	};
	const fail = (error: Error): void => {
		if (settled) return;
		settled = true;
		clearHandshakeTimer();
		closeSocket();
		rejectOpened(error);
		pendingAppends.then(
			() => rejectDone(error),
			() => rejectDone(error),
		);
	};
	const finish = (): void => {
		if (settled) return;
		settled = true;
		clearHandshakeTimer();
		resolveOpened();
		pendingAppends.then(() => {
			if (appendError !== undefined) rejectDone(appendError);
			else resolveDone({ transcribed, skipped });
		}, rejectDone);
	};
	const close = (): void => {
		closeSocket();
		finish();
	};

	const handshakeTimeoutMs = opts.handshakeTimeoutMs ?? DEFAULT_REALTIME_HANDSHAKE_TIMEOUT_MS;
	let handshakeTimer: NodeJS.Timeout | undefined = setTimeout(() => {
		fail(new Error(`realtime handshake timed out after ${handshakeTimeoutMs}ms`));
	}, handshakeTimeoutMs);
	function clearHandshakeTimer(): void {
		if (handshakeTimer !== undefined) {
			clearTimeout(handshakeTimer);
			handshakeTimer = undefined;
		}
	}

	const feed = (pcm: Uint8Array): void => {
		if (socketClosed) return;
		for (let offset = 0; offset < pcm.length; offset += REALTIME_CHUNK_BYTES) {
			const chunk = pcm.subarray(offset, offset + REALTIME_CHUNK_BYTES);
			fedBytes += chunk.length;
			send({
				type: "input_audio_buffer.append",
				audio: Buffer.from(chunk.buffer, chunk.byteOffset, chunk.byteLength).toString("base64"),
			});
		}
	};

	ws.onmessage = (event) => {
		const parsed = parseRealtimeEvent(event.data);
		switch (parsed.kind) {
			case "session-created":
				send(buildRealtimeSessionUpdate(opts.language));
				break;
			case "session-updated":
				clearHandshakeTimer();
				resolveOpened();
				break;
			case "speech-started": {
				const startSec = fedBytes / REALTIME_BYTES_PER_SECOND;
				if (parsed.itemId !== undefined) speechStartSecByItemId.set(parsed.itemId, startSec);
				else speechStartSec = startSec;
				break;
			}
			case "partial":
				if (parsed.text.length > 0) opts.onPartial?.(parsed.text);
				break;
			case "sentence": {
				const text = parsed.transcript.trim();
				let startSec = parsed.itemId !== undefined ? speechStartSecByItemId.get(parsed.itemId) : undefined;
				if (parsed.itemId !== undefined) speechStartSecByItemId.delete(parsed.itemId);
				if (text.length === 0) {
					skipped += 1;
					break;
				}
				transcribed += 1;
				if (startSec === undefined) {
					startSec = speechStartSec ?? fedBytes / REALTIME_BYTES_PER_SECOND;
					speechStartSec = undefined;
				}
				pendingAppends = pendingAppends
					.then(() => {
						if (appendError !== undefined) return;
						return opts.onSentence({ text, startSec });
					})
					.catch((error: unknown) => {
						appendError = error instanceof Error ? error : new Error(String(error));
						fail(appendError);
					});
				break;
			}
			case "error":
				fail(new Error(parsed.message));
				break;
			case "other":
				break;
		}
	};
	ws.onerror = (event) => {
		fail(new Error(errorMessage(event) ?? String(event)));
	};
	ws.onclose = (event) => {
		if (socketClosed) finish();
		else fail(new Error(`WebSocket closed with code ${closeCode(event) ?? "unknown"}: ${closeReason(event)}`));
	};
	opts.signal?.addEventListener("abort", close, { once: true });
	if (opts.signal?.aborted === true) close();

	await opened;
	return { feed, close, done };
}
