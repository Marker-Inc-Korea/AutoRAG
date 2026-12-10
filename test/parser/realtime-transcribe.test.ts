import { describe, expect, it } from "vitest";
import {
	buildRealtimeSessionUpdate,
	DEFAULT_REALTIME_HANDSHAKE_TIMEOUT_MS,
	DEFAULT_REALTIME_TRANSCRIPTION_MODEL,
	openRealtimeSession,
	parseRealtimeEvent,
	REALTIME_CHUNK_BYTES,
	type RealtimeSentence,
	type RealtimeTranscribeOptions,
	realtimeUrlFromBaseUrl,
} from "../../src/parser/realtime-transcribe.ts";
import type { WebSocketLike } from "../../src/relay/protocol.ts";

class FakeSocket implements WebSocketLike {
	onmessage: ((event: { data: unknown }) => void) | null = null;
	onerror: ((event: unknown) => void) | null = null;
	onclose: ((event: unknown) => void) | null = null;
	readonly sent: string[] = [];
	closeCalls = 0;

	send(data: string): void {
		this.sent.push(data);
	}

	close(): void {
		this.closeCalls += 1;
	}

	emit(payload: Record<string, unknown>): void {
		this.onmessage?.({ data: JSON.stringify(payload) });
	}

	sentMessages(): Array<Record<string, unknown>> {
		return this.sent.map((line) => JSON.parse(line) as Record<string, unknown>);
	}
}

const TEST_URL = "wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime?model=qwen3-asr-flash-realtime";

function startSession(overrides: Partial<RealtimeTranscribeOptions> = {}): {
	socket: FakeSocket;
	opening: ReturnType<typeof openRealtimeSession>;
	sentences: RealtimeSentence[];
	partials: string[];
} {
	const socket = new FakeSocket();
	const sentences: RealtimeSentence[] = [];
	const partials: string[] = [];
	const opening = openRealtimeSession({
		url: TEST_URL,
		apiKey: "test-key",
		onSentence: (sentence) => {
			sentences.push(sentence);
		},
		onPartial: (text) => {
			partials.push(text);
		},
		wsFactory: () => socket,
		...overrides,
	});
	return { socket, opening, sentences, partials };
}

async function openHandshake(overrides: Partial<RealtimeTranscribeOptions> = {}): Promise<{
	socket: FakeSocket;
	session: Awaited<ReturnType<typeof openRealtimeSession>>;
	sentences: RealtimeSentence[];
	partials: string[];
}> {
	const started = startSession(overrides);
	started.socket.emit({ type: "session.created" });
	started.socket.emit({ type: "session.updated" });
	const session = await started.opening;
	return { ...started, session };
}

describe("realtimeUrlFromBaseUrl", () => {
	it("keeps the host, fixes the path, and adds the model query", () => {
		expect(
			realtimeUrlFromBaseUrl("https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "qwen3-asr-flash-realtime"),
		).toBe("wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime?model=qwen3-asr-flash-realtime");
	});

	it("handles a trailing slash on the base URL", () => {
		expect(realtimeUrlFromBaseUrl("https://dashscope.aliyuncs.com/compatible-mode/v1/", "m")).toBe(
			"wss://dashscope.aliyuncs.com/api-ws/v1/realtime?model=m",
		);
	});

	it("keeps a custom host and port", () => {
		expect(realtimeUrlFromBaseUrl("https://gw.example:8443/compatible-mode/v1", "m")).toBe(
			"wss://gw.example:8443/api-ws/v1/realtime?model=m",
		);
	});

	it("maps http to ws", () => {
		expect(realtimeUrlFromBaseUrl("http://127.0.0.1:9000/compatible-mode/v1", "m")).toBe(
			"ws://127.0.0.1:9000/api-ws/v1/realtime?model=m",
		);
	});

	it("encodes the model and drops any base URL query", () => {
		const url = new URL(realtimeUrlFromBaseUrl("https://host/v1?foo=bar", "a b/c"));
		expect(url.searchParams.get("model")).toBe("a b/c");
		expect(url.searchParams.get("foo")).toBeNull();
	});

	it("defaults the realtime model to qwen3-asr-flash-realtime", () => {
		expect(DEFAULT_REALTIME_TRANSCRIPTION_MODEL).toBe("qwen3-asr-flash-realtime");
	});
});

describe("parseRealtimeEvent", () => {
	it("maps the handshake and VAD event types", () => {
		expect(parseRealtimeEvent(JSON.stringify({ type: "session.created" }))).toEqual({ kind: "session-created" });
		expect(parseRealtimeEvent(JSON.stringify({ type: "session.updated" }))).toEqual({ kind: "session-updated" });
		expect(parseRealtimeEvent(JSON.stringify({ type: "input_audio_buffer.speech_started" }))).toEqual({
			kind: "speech-started",
		});
	});

	it("reads item_id from speech_started and completed events", () => {
		expect(
			parseRealtimeEvent(JSON.stringify({ type: "input_audio_buffer.speech_started", item_id: "item_1" })),
		).toEqual({ kind: "speech-started", itemId: "item_1" });
		expect(
			parseRealtimeEvent(
				JSON.stringify({
					type: "conversation.item.input_audio_transcription.completed",
					item_id: "item_2",
					transcript: "문장",
				}),
			),
		).toEqual({ kind: "sentence", transcript: "문장", itemId: "item_2" });
		expect(parseRealtimeEvent(JSON.stringify({ type: "input_audio_buffer.speech_started", item_id: 7 }))).toEqual({
			kind: "speech-started",
		});
	});

	it("reads partial text from the text field and final transcripts from the transcript field", () => {
		expect(
			parseRealtimeEvent(JSON.stringify({ type: "conversation.item.input_audio_transcription.text", text: "부분" })),
		).toEqual({ kind: "partial", text: "부분" });
		expect(
			parseRealtimeEvent(
				JSON.stringify({ type: "conversation.item.input_audio_transcription.completed", transcript: "확정 문장" }),
			),
		).toEqual({ kind: "sentence", transcript: "확정 문장" });
	});

	it("yields empty strings when the text fields are missing", () => {
		expect(parseRealtimeEvent(JSON.stringify({ type: "conversation.item.input_audio_transcription.text" }))).toEqual({
			kind: "partial",
			text: "",
		});
		expect(
			parseRealtimeEvent(JSON.stringify({ type: "conversation.item.input_audio_transcription.completed" })),
		).toEqual({ kind: "sentence", transcript: "" });
	});

	it("extracts the server error message verbatim", () => {
		expect(parseRealtimeEvent(JSON.stringify({ type: "error", error: { message: "Invalid API key" } }))).toEqual({
			kind: "error",
			message: "Invalid API key",
		});
	});

	it("falls back to the raw payload for unparseable or message-less errors", () => {
		expect(parseRealtimeEvent("not json")).toEqual({ kind: "error", message: "not json" });
		const raw = JSON.stringify({ type: "error", error: { code: 42 } });
		expect(parseRealtimeEvent(raw)).toEqual({ kind: "error", message: raw });
	});

	it("ignores unknown types and non-string payloads", () => {
		expect(parseRealtimeEvent(JSON.stringify({ type: "conversation.item.created" }))).toEqual({ kind: "other" });
		expect(parseRealtimeEvent(42)).toEqual({ kind: "other" });
		expect(parseRealtimeEvent(JSON.stringify(null))).toEqual({ kind: "other" });
	});
});

describe("buildRealtimeSessionUpdate", () => {
	it("builds the verified session.update shape with the injected language", () => {
		expect(buildRealtimeSessionUpdate("ko")).toEqual({
			type: "session.update",
			session: {
				modalities: ["text"],
				input_audio_format: "pcm",
				sample_rate: 16000,
				input_audio_transcription: { language: "ko" },
				turn_detection: { type: "server_vad", threshold: 0.0, silence_duration_ms: 400 },
			},
		});
	});

	it("omits language when none is configured", () => {
		const update = buildRealtimeSessionUpdate() as {
			session: { input_audio_transcription: Record<string, unknown> };
		};
		expect(update.session.input_audio_transcription).toEqual({});
	});
});

describe("openRealtimeSession", () => {
	it("sends the Authorization header and session.update after session.created", async () => {
		const socket = new FakeSocket();
		const urls: string[] = [];
		const headers: Array<Record<string, string>> = [];
		const { opening } = startSession({
			language: "ko",
			wsFactory: (url, hdrs) => {
				urls.push(url);
				headers.push(hdrs);
				return socket;
			},
		});
		socket.emit({ type: "session.created" });
		expect(socket.sentMessages()).toEqual([{ event_id: "e1", ...buildRealtimeSessionUpdate("ko") }]);
		socket.emit({ type: "session.updated" });
		await opening;
		expect(urls).toEqual([TEST_URL]);
		expect(headers).toEqual([{ Authorization: "Bearer test-key" }]);
	});

	it("feeds PCM as base64 appends of at most 3200 bytes", async () => {
		const { socket, session } = await openHandshake();
		const pcm = new Uint8Array(7000);
		for (let i = 0; i < pcm.length; i += 1) pcm[i] = i % 251;
		session.feed(pcm);
		const appends = socket.sentMessages().filter((message) => message.type === "input_audio_buffer.append");
		expect(appends.length).toBe(3);
		const decoded = appends.map((message) => Buffer.from(String(message.audio), "base64"));
		expect(decoded.map((chunk) => chunk.length)).toEqual([REALTIME_CHUNK_BYTES, REALTIME_CHUNK_BYTES, 600]);
		expect(Buffer.concat(decoded).equals(Buffer.from(pcm))).toBe(true);
		session.close();
		await session.done;
	});

	it("reports finalized sentences with the speech-start audio clock and keeps partials separate", async () => {
		const { socket, session, sentences, partials } = await openHandshake();
		session.feed(new Uint8Array(32000));
		socket.emit({ type: "input_audio_buffer.speech_started" });
		session.feed(new Uint8Array(16000));
		socket.emit({ type: "conversation.item.input_audio_transcription.text", text: "안녕하" });
		socket.emit({ type: "conversation.item.input_audio_transcription.completed", transcript: " 안녕하세요. " });
		socket.emit({ type: "conversation.item.input_audio_transcription.completed", transcript: "   " });
		await Promise.resolve();
		expect(partials).toEqual(["안녕하"]);
		expect(sentences).toEqual([{ text: "안녕하세요.", startSec: 1 }]);
		session.close();
		expect(await session.done).toEqual({ transcribed: 1, skipped: 1 });
	});

	it("pairs each sentence with its own item_id speech-start clock when events interleave", async () => {
		const { socket, session, sentences } = await openHandshake();
		session.feed(new Uint8Array(32000));
		socket.emit({ type: "input_audio_buffer.speech_started", item_id: "item_1" });
		session.feed(new Uint8Array(32000));
		socket.emit({ type: "input_audio_buffer.speech_started", item_id: "item_2" });
		session.feed(new Uint8Array(32000));
		socket.emit({
			type: "conversation.item.input_audio_transcription.completed",
			item_id: "item_1",
			transcript: "첫 문장",
		});
		socket.emit({
			type: "conversation.item.input_audio_transcription.completed",
			item_id: "item_2",
			transcript: "둘째 문장",
		});
		session.close();
		await session.done;
		expect(sentences).toEqual([
			{ text: "첫 문장", startSec: 1 },
			{ text: "둘째 문장", startSec: 2 },
		]);
	});

	it("falls back to the current audio clock for an unknown item_id", async () => {
		const { socket, session, sentences } = await openHandshake();
		session.feed(new Uint8Array(32000));
		socket.emit({ type: "input_audio_buffer.speech_started", item_id: "item_1" });
		session.feed(new Uint8Array(32000));
		socket.emit({
			type: "conversation.item.input_audio_transcription.completed",
			item_id: "item_unknown",
			transcript: "문장",
		});
		session.close();
		await session.done;
		expect(sentences).toEqual([{ text: "문장", startSec: 2 }]);
	});

	it("drops the item_id clock on an empty transcript so a reused item_id falls back", async () => {
		const { socket, session, sentences } = await openHandshake();
		session.feed(new Uint8Array(32000));
		socket.emit({ type: "input_audio_buffer.speech_started", item_id: "item_1" });
		session.feed(new Uint8Array(128000));
		socket.emit({
			type: "conversation.item.input_audio_transcription.completed",
			item_id: "item_1",
			transcript: "   ",
		});
		socket.emit({
			type: "conversation.item.input_audio_transcription.completed",
			item_id: "item_1",
			transcript: "문장",
		});
		session.close();
		expect(await session.done).toEqual({ transcribed: 1, skipped: 1 });
		expect(sentences).toEqual([{ text: "문장", startSec: 5 }]);
	});

	it("uses the current audio clock when no speech_started was seen", async () => {
		const { socket, session, sentences } = await openHandshake();
		session.feed(new Uint8Array(64000));
		socket.emit({ type: "conversation.item.input_audio_transcription.completed", transcript: "문장" });
		await Promise.resolve();
		expect(sentences).toEqual([{ text: "문장", startSec: 2 }]);
		session.close();
		await session.done;
	});

	it("serializes async onSentence callbacks in event order", async () => {
		const order: string[] = [];
		const { socket, session } = await openHandshake({
			onSentence: async ({ text }) => {
				order.push(`start:${text}`);
				await new Promise((resolvePromise) => setTimeout(resolvePromise, text === "first" ? 20 : 1));
				order.push(`end:${text}`);
			},
		});
		socket.emit({ type: "conversation.item.input_audio_transcription.completed", transcript: "first" });
		socket.emit({ type: "conversation.item.input_audio_transcription.completed", transcript: "second" });
		session.close();
		await session.done;
		expect(order).toEqual(["start:first", "end:first", "start:second", "end:second"]);
	});

	it("rejects done when onSentence fails", async () => {
		const { socket, session } = await openHandshake({
			onSentence: () => {
				throw new Error("ENOSPC: no space left on device");
			},
		});
		socket.emit({ type: "conversation.item.input_audio_transcription.completed", transcript: "문장" });
		session.close();
		await expect(session.done).rejects.toThrow("ENOSPC");
	});

	it("fails the session on a sentence append rejection while the socket stays open", async () => {
		const unhandled: unknown[] = [];
		const onUnhandled = (reason: unknown): void => {
			unhandled.push(reason);
		};
		process.on("unhandledRejection", onUnhandled);
		try {
			const { socket, session } = await openHandshake({
				onSentence: () => {
					throw new Error("ENOSPC: no space left on device");
				},
			});
			socket.emit({ type: "conversation.item.input_audio_transcription.completed", transcript: "문장" });
			await expect(session.done).rejects.toThrow("ENOSPC");
			expect(socket.closeCalls).toBe(1);
			await new Promise((resolvePromise) => setImmediate(resolvePromise));
			await new Promise((resolvePromise) => setImmediate(resolvePromise));
			expect(unhandled).toEqual([]);
		} finally {
			process.off("unhandledRejection", onUnhandled);
		}
	});

	it("rejects done only after the pending sentence write finishes on server close", async () => {
		const order: string[] = [];
		let releaseWrite!: () => void;
		const writeGate = new Promise<void>((resolvePromise) => {
			releaseWrite = resolvePromise;
		});
		const { socket, session } = await openHandshake({
			onSentence: async ({ text }) => {
				order.push(`write-start:${text}`);
				await writeGate;
				order.push(`write-end:${text}`);
			},
		});
		socket.emit({ type: "conversation.item.input_audio_transcription.completed", transcript: "문장" });
		await Promise.resolve();
		socket.onclose?.({ code: 1006, reason: "connection dropped" });
		let settled = false;
		void session.done.then(
			() => {
				settled = true;
			},
			() => {
				settled = true;
			},
		);
		await new Promise((resolvePromise) => setImmediate(resolvePromise));
		expect(order).toEqual(["write-start:문장"]);
		expect(settled).toBe(false);
		releaseWrite();
		await expect(session.done).rejects.toThrow("1006");
		expect(order).toEqual(["write-start:문장", "write-end:문장"]);
	});

	it("resolves done only after the pending sentence write finishes on explicit close", async () => {
		const order: string[] = [];
		let releaseWrite!: () => void;
		const writeGate = new Promise<void>((resolvePromise) => {
			releaseWrite = resolvePromise;
		});
		const { socket, session } = await openHandshake({
			onSentence: async ({ text }) => {
				order.push(`write-start:${text}`);
				await writeGate;
				order.push(`write-end:${text}`);
			},
		});
		socket.emit({ type: "conversation.item.input_audio_transcription.completed", transcript: "문장" });
		await Promise.resolve();
		session.close();
		let settled = false;
		void session.done.then(() => {
			settled = true;
		});
		await new Promise((resolvePromise) => setImmediate(resolvePromise));
		expect(order).toEqual(["write-start:문장"]);
		expect(settled).toBe(false);
		releaseWrite();
		expect(await session.done).toEqual({ transcribed: 1, skipped: 0 });
		expect(order).toEqual(["write-start:문장", "write-end:문장"]);
	});

	it("propagates server error events verbatim and closes the socket", async () => {
		const { socket, session } = await openHandshake();
		socket.emit({ type: "error", error: { message: "Invalid API key" } });
		await expect(session.done).rejects.toThrow("Invalid API key");
		expect(socket.closeCalls).toBe(1);
	});

	it("rejects with the verbatim message on WebSocket error events", async () => {
		const { socket, session } = await openHandshake();
		socket.onerror?.({ message: "connect ECONNREFUSED 127.0.0.1:443" });
		await expect(session.done).rejects.toThrow("connect ECONNREFUSED 127.0.0.1:443");
	});

	it("rejects on abnormal close with the code and reason", async () => {
		const { socket, session } = await openHandshake();
		socket.onclose?.({ code: 1006, reason: "connection dropped" });
		await expect(session.done).rejects.toThrow("1006");
		await expect(session.done).rejects.toThrow("connection dropped");
	});

	it("rejects with the code and reason when the server closes with 1000 after a successful open", async () => {
		const { socket, session } = await openHandshake();
		socket.emit({ type: "conversation.item.input_audio_transcription.completed", transcript: "문장" });
		socket.onclose?.({ code: 1000, reason: "session ended by server" });
		await expect(session.done).rejects.toThrow("WebSocket closed with code 1000: session ended by server");
	});

	it("rejects the opening promise when the server closes with 1000 before session.updated", async () => {
		const { socket, opening } = startSession();
		socket.onclose?.({ code: 1000, reason: "bye" });
		await expect(opening).rejects.toThrow("WebSocket closed with code 1000: bye");
	});

	it("resolves done when the session closes its own socket", async () => {
		const { socket, session } = await openHandshake();
		socket.emit({ type: "conversation.item.input_audio_transcription.completed", transcript: "문장" });
		session.close();
		socket.onclose?.({ code: 1000, reason: "" });
		expect(await session.done).toEqual({ transcribed: 1, skipped: 0 });
	});

	it("rejects the handshake when session.updated never arrives before the timeout", async () => {
		const { socket, opening } = startSession({ handshakeTimeoutMs: 20 });
		socket.emit({ type: "session.created" });
		await expect(opening).rejects.toThrow("realtime handshake timed out after 20ms");
		expect(socket.closeCalls).toBe(1);
	});

	it("clears the handshake timer after a successful open", async () => {
		const { socket, session } = await openHandshake({ handshakeTimeoutMs: 20 });
		await new Promise((resolvePromise) => setTimeout(resolvePromise, 60));
		socket.emit({ type: "conversation.item.input_audio_transcription.completed", transcript: "문장" });
		session.close();
		expect(await session.done).toEqual({ transcribed: 1, skipped: 0 });
	});

	it("defaults the handshake timeout to 15000 ms", () => {
		expect(DEFAULT_REALTIME_HANDSHAKE_TIMEOUT_MS).toBe(15000);
	});

	it("closes the socket and resolves done on abort", async () => {
		const controller = new AbortController();
		const { socket, session } = await openHandshake({ signal: controller.signal });
		controller.abort();
		expect(socket.closeCalls).toBe(1);
		expect(await session.done).toEqual({ transcribed: 0, skipped: 0 });
		session.feed(new Uint8Array(3200));
		expect(socket.sentMessages().filter((message) => message.type === "input_audio_buffer.append")).toEqual([]);
	});

	it("rejects the opening promise when the handshake fails", async () => {
		const { socket, opening } = startSession();
		socket.emit({ type: "error", error: { message: "handshake rejected" } });
		await expect(opening).rejects.toThrow("handshake rejected");
		expect(socket.closeCalls).toBe(1);
	});
});
