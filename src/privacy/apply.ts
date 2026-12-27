import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { BackendRequest, BackendResponse, JevBackend } from "jev-use";
import { anonymizePii } from "./pii/index.ts";
import { piiRedactionEnabled, redactSecrets, secretRedactionEnabled } from "./redact.ts";

export type RedactionSurface = "local" | "mcp" | "remote";

const SKIP_KEYS = new Set([
	"type",
	"role",
	"id",
	"toolCallId",
	"toolName",
	"name",
	"mimeType",
	"thinkingSignature",
	"thoughtSignature",
	"textSignature",
	"provider",
	"api",
	"model",
	"stopReason",
]);

function isBinaryBlock(record: Record<string, unknown>): boolean {
	return typeof record.data === "string" && typeof record.mimeType === "string";
}

function isPlainObject(value: object): boolean {
	const proto = Object.getPrototypeOf(value);
	return proto === Object.prototype || proto === null;
}

function surfaceFlags(
	surface: RedactionSurface,
	env: Readonly<Record<string, string | undefined>>,
): { readonly secrets: boolean; readonly pii: boolean } {
	return {
		secrets: secretRedactionEnabled(env, surface === "mcp" ? "mcp" : "default"),
		pii: piiRedactionEnabled(env, surface === "remote" ? "remote" : "local"),
	};
}

function transformValue<T>(value: T, transformString: (text: string) => string): T {
	if (typeof value === "string") return transformString(value) as T;
	if (value === null || typeof value !== "object") return value;
	if (Array.isArray(value)) {
		let changed = false;
		const next = new Array<unknown>(value.length);
		for (let i = 0; i < value.length; i++) {
			const item = value[i];
			const masked = transformValue(item, transformString);
			next[i] = masked;
			if (masked !== item) changed = true;
		}
		return (changed ? next : value) as T;
	}
	if (!isPlainObject(value)) return value;
	const record = value as Record<string, unknown>;
	const binary = isBinaryBlock(record);
	let changed = false;
	const next: Record<string, unknown> = {};
	for (const key of Object.keys(record)) {
		const item = record[key];
		const masked = SKIP_KEYS.has(key) || (binary && key === "data") ? item : transformValue(item, transformString);
		next[key] = masked;
		if (masked !== item) changed = true;
	}
	return (changed ? next : value) as T;
}

export function redactTextForSurface(
	text: string,
	surface: RedactionSurface = "local",
	env: Readonly<Record<string, string | undefined>> = process.env,
): string {
	const { secrets, pii } = surfaceFlags(surface, env);
	if (!secrets && !pii) return text;
	let out = secrets ? redactSecrets(text) : text;
	if (pii) out = anonymizePii(out).text;
	return out;
}

export function redactValueForSurface<T>(
	value: T,
	surface: RedactionSurface = "local",
	env: Readonly<Record<string, string | undefined>> = process.env,
): T {
	const { secrets, pii } = surfaceFlags(surface, env);
	if (!secrets && !pii) return value;
	return transformValue(value, (text) => {
		let out = secrets ? redactSecrets(text) : text;
		if (pii) out = anonymizePii(out).text;
		return out;
	});
}

export function redactValue<T>(value: T): T {
	return transformValue(value, redactSecrets);
}

export function redactMessages(messages: AgentMessage[]): AgentMessage[] {
	if (messages.length === 0) return messages;
	const { secrets, pii } = surfaceFlags("local", process.env);
	if (!secrets && !pii) return messages;
	let changed = false;
	const next = new Array<AgentMessage>(messages.length);
	for (let i = 0; i < messages.length; i++) {
		const message = messages[i]!;
		const masked = redactValueForSurface(message, "local");
		next[i] = masked;
		if (masked !== message) changed = true;
	}
	return changed ? next : messages;
}

export function withSecretRedaction(backend: JevBackend): JevBackend {
	return {
		get name() {
			return backend.name;
		},
		judge(request: BackendRequest): Promise<BackendResponse> {
			const { secrets, pii } = surfaceFlags("local", process.env);
			if (!secrets && !pii) return backend.judge(request);
			const state = redactValueForSurface(request.state, "local");
			const questions = redactValueForSurface(request.questions, "local");
			if (state === request.state && questions === request.questions) {
				return backend.judge(request);
			}
			return backend.judge({ ...request, state, questions });
		},
	};
}
