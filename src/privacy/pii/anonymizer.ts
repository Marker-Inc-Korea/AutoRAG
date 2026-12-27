import { createCipheriv, createDecipheriv, createHash, randomBytes } from "node:crypto";
import { type AnalyzePiiOptions, analyzePii, type PiiSpan } from "./analyzer.ts";
import type { PiiEntityType } from "./recognizers.ts";

export type AnonymizerOperator =
	| { readonly type: "replace"; readonly newValue?: string }
	| { readonly type: "redact" }
	| {
			readonly type: "mask";
			readonly maskingChar?: string;
			readonly charsToMask?: number;
			readonly fromEnd?: boolean;
			readonly keepPrefix?: number;
			readonly keepSuffix?: number;
	  }
	| {
			readonly type: "hash";
			readonly algorithm?: "sha256" | "sha512";
			readonly salt?: string;
			readonly prefix?: string;
	  }
	| { readonly type: "encrypt"; readonly key: string | Buffer }
	| { readonly type: "keep" }
	| { readonly type: "custom"; readonly fn: (span: PiiSpan, original: string) => string };

export interface AnonymizePiiOptions extends AnalyzePiiOptions {
	readonly operator?: AnonymizerOperator;
	readonly operators?: Readonly<Record<string, AnonymizerOperator>>;
}

export interface AnonymizedItem {
	readonly entityType: PiiEntityType;
	readonly start: number;
	readonly end: number;
	readonly score: number;
	readonly operator: AnonymizerOperator["type"];
	readonly text: string;
}

export interface AnonymizePiiResult {
	readonly text: string;
	readonly items: readonly AnonymizedItem[];
	readonly counts: Readonly<Record<string, number>>;
	readonly totalRedacted: number;
}

export interface PiiVaultOptions extends AnalyzePiiOptions {
	readonly formatPlaceholder?: (entityType: PiiEntityType, index: number) => string;
}

export interface PiiVaultEntry {
	readonly entityType: PiiEntityType;
	readonly placeholder: string;
	readonly original: string;
}

export interface PiiVault {
	readonly size: number;
	anonymize(text: string): AnonymizePiiResult;
	anonymizeJson<T>(value: T): {
		readonly value: T;
		readonly counts: Readonly<Record<string, number>>;
		readonly totalRedacted: number;
	};
	deanonymize(text: string): string;
	deanonymizeJson<T>(value: T): T;
	entries(): readonly PiiVaultEntry[];
	clear(): void;
}

const DEFAULT_OPERATOR: AnonymizerOperator = { type: "replace" };
const ENC_TOKEN_RE = /\[ENC:([A-Z0-9_]+):([A-Za-z0-9_-]+)\.([A-Za-z0-9_-]+)\.([A-Za-z0-9_-]*)\]/g;

function normalizeAesKey(key: string | Buffer): Buffer {
	if (Buffer.isBuffer(key)) {
		if (key.length === 32) return key;
		return createHash("sha256").update(key).digest();
	}
	return createHash("sha256").update(key, "utf8").digest();
}

function applyMaskOperator(original: string, operator: Extract<AnonymizerOperator, { type: "mask" }>): string {
	const maskChar = operator.maskingChar ?? "*";
	const chars = [...original];
	const len = chars.length;
	if (len === 0) return original;

	if (operator.keepPrefix !== undefined || operator.keepSuffix !== undefined) {
		const keepPrefix = Math.max(0, Math.min(len, operator.keepPrefix ?? 0));
		const keepSuffix = Math.max(0, Math.min(len - keepPrefix, operator.keepSuffix ?? 0));
		const maskedCount = Math.max(0, len - keepPrefix - keepSuffix);
		return `${chars.slice(0, keepPrefix).join("")}${maskChar.repeat(maskedCount)}${chars.slice(len - keepSuffix).join("")}`;
	}

	const count = Math.max(0, Math.min(len, operator.charsToMask ?? len));
	if (operator.fromEnd === true) {
		return `${chars.slice(0, len - count).join("")}${maskChar.repeat(count)}`;
	}
	return `${maskChar.repeat(count)}${chars.slice(count).join("")}`;
}

function applyHashOperator(original: string, operator: Extract<AnonymizerOperator, { type: "hash" }>): string {
	const algorithm = operator.algorithm ?? "sha256";
	const digest = createHash(algorithm)
		.update(operator.salt ?? "")
		.update(original, "utf8")
		.digest("hex");
	return operator.prefix === undefined ? digest : `${operator.prefix}${digest}`;
}

function applyEncryptOperator(
	span: PiiSpan,
	original: string,
	operator: Extract<AnonymizerOperator, { type: "encrypt" }>,
): string {
	const key = normalizeAesKey(operator.key);
	const iv = randomBytes(12);
	const cipher = createCipheriv("aes-256-gcm", key, iv);
	cipher.setAAD(Buffer.from(span.entityType, "utf8"));
	const encrypted = Buffer.concat([cipher.update(original, "utf8"), cipher.final()]);
	const tag = cipher.getAuthTag();
	return `[ENC:${span.entityType}:${iv.toString("base64url")}.${tag.toString("base64url")}.${encrypted.toString("base64url")}]`;
}

function applyOperator(span: PiiSpan, original: string, operator: AnonymizerOperator): string {
	switch (operator.type) {
		case "replace":
			return operator.newValue ?? `[${span.entityType}]`;
		case "redact":
			return "";
		case "mask":
			return applyMaskOperator(original, operator);
		case "hash":
			return applyHashOperator(original, operator);
		case "encrypt":
			return applyEncryptOperator(span, original, operator);
		case "keep":
			return original;
		case "custom":
			return operator.fn(span, original);
	}
}

export function anonymizePii(text: string, options: AnonymizePiiOptions = {}): AnonymizePiiResult {
	const spans = analyzePii(text, options);
	if (spans.length === 0) {
		return { text, items: [], counts: {}, totalRedacted: 0 };
	}

	const counts: Record<string, number> = {};
	const replacements: string[] = new Array<string>(spans.length);
	const operatorTypes: AnonymizerOperator["type"][] = new Array<AnonymizerOperator["type"]>(spans.length);

	for (let i = 0; i < spans.length; i++) {
		const span = spans[i]!;
		const operator = options.operators?.[span.entityType] ?? options.operator ?? DEFAULT_OPERATOR;
		const original = text.slice(span.start, span.end);
		replacements[i] = applyOperator(span, original, operator);
		operatorTypes[i] = operator.type;
		counts[span.entityType] = (counts[span.entityType] ?? 0) + 1;
	}

	let output = text;
	for (let i = spans.length - 1; i >= 0; i--) {
		const span = spans[i]!;
		output = output.slice(0, span.start) + replacements[i]! + output.slice(span.end);
	}

	const items: AnonymizedItem[] = [];
	let delta = 0;
	for (let i = 0; i < spans.length; i++) {
		const span = spans[i]!;
		const replacement = replacements[i]!;
		const outStart = span.start + delta;
		const outEnd = outStart + replacement.length;
		delta += replacement.length - (span.end - span.start);
		items.push({
			entityType: span.entityType,
			start: outStart,
			end: outEnd,
			score: span.score,
			operator: operatorTypes[i]!,
			text: replacement,
		});
	}

	return {
		text: output,
		items,
		counts,
		totalRedacted: spans.length,
	};
}

export function deanonymizePii(text: string, key: string | Buffer): string {
	const normalizedKey = normalizeAesKey(key);
	return text.replace(ENC_TOKEN_RE, (_full, entityType: string, ivB64: string, tagB64: string, ctB64: string) => {
		const iv = Buffer.from(ivB64, "base64url");
		const tag = Buffer.from(tagB64, "base64url");
		const ct = Buffer.from(ctB64, "base64url");
		const decipher = createDecipheriv("aes-256-gcm", normalizedKey, iv);
		decipher.setAAD(Buffer.from(entityType, "utf8"));
		decipher.setAuthTag(tag);
		return Buffer.concat([decipher.update(ct), decipher.final()]).toString("utf8");
	});
}

function escapeRegExp(value: string): string {
	return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function mergeCounts(into: Record<string, number>, from: Readonly<Record<string, number>>): void {
	for (const [label, count] of Object.entries(from)) {
		into[label] = (into[label] ?? 0) + count;
	}
}

export function createPiiVault(options: PiiVaultOptions = {}): PiiVault {
	const formatPlaceholder = options.formatPlaceholder ?? ((entityType, index) => `[${entityType}_${index}]`);
	const forward = new Map<string, PiiVaultEntry>();
	const reverse = new Map<string, string>();
	const entityCounters = new Map<string, number>();

	const placeholderFor = (entityType: PiiEntityType, original: string): string => {
		const key = `${entityType}\0${original}`;
		const existing = forward.get(key);
		if (existing !== undefined) return existing.placeholder;
		const nextIndex = (entityCounters.get(entityType) ?? 0) + 1;
		entityCounters.set(entityType, nextIndex);
		const placeholder = formatPlaceholder(entityType, nextIndex);
		forward.set(key, { entityType, placeholder, original });
		reverse.set(placeholder, original);
		return placeholder;
	};

	const anonymize = (text: string): AnonymizePiiResult =>
		anonymizePii(text, {
			...options,
			operator: {
				type: "custom",
				fn: (span, original) => placeholderFor(span.entityType, original),
			},
		});

	const anonymizeJson = <T>(
		value: T,
	): { readonly value: T; readonly counts: Readonly<Record<string, number>>; readonly totalRedacted: number } => {
		const counts: Record<string, number> = {};
		const walk = (node: unknown): unknown => {
			if (typeof node === "string") {
				const redacted = anonymize(node);
				mergeCounts(counts, redacted.counts);
				return redacted.text;
			}
			if (Array.isArray(node)) return node.map(walk);
			if (typeof node === "object" && node !== null) {
				return Object.fromEntries(Object.entries(node).map(([key, child]) => [key, walk(child)]));
			}
			return node;
		};
		const redacted = walk(value) as T;
		const totalRedacted = Object.values(counts).reduce((sum, count) => sum + count, 0);
		return { value: redacted, counts, totalRedacted };
	};

	const deanonymize = (text: string): string => {
		if (reverse.size === 0) return text;
		const placeholders = [...reverse.keys()].sort((a, b) => b.length - a.length);
		const pattern = new RegExp(placeholders.map(escapeRegExp).join("|"), "g");
		return text.replace(pattern, (match) => reverse.get(match) ?? match);
	};

	const deanonymizeJson = <T>(value: T): T => {
		const walk = (node: unknown): unknown => {
			if (typeof node === "string") return deanonymize(node);
			if (Array.isArray(node)) return node.map(walk);
			if (typeof node === "object" && node !== null) {
				return Object.fromEntries(Object.entries(node).map(([key, child]) => [key, walk(child)]));
			}
			return node;
		};
		return walk(value) as T;
	};

	return {
		get size(): number {
			return forward.size;
		},
		anonymize,
		anonymizeJson,
		deanonymize,
		deanonymizeJson,
		entries: () => [...forward.values()],
		clear: () => {
			forward.clear();
			reverse.clear();
			entityCounters.clear();
		},
	};
}
