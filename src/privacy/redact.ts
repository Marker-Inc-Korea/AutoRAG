import { AsyncLocalStorage } from "node:async_hooks";
/**
 * Secret and one-time-code redaction, applied wherever text leaves the user's machine for a model
 * (agent context, decision/judgment requests) or lands in an index (mirror markdown, connector chunks).
 *
 * The vendor-token patterns are ported from Gitleaks (https://github.com/gitleaks/gitleaks, MIT,
 * Copyright (c) 2019 Zachary Rice; see licenses/gitleaks-MIT.txt). Gitleaks' per-rule `keywords`
 * pre-filter is kept: a rule's regex only runs when a cheap `includes` finds one of its keywords, so
 * ordinary text costs a handful of substring scans. Every pattern is linear: bounded quantifiers, no
 * nested repetition, no unbounded lazy scans.
 *
 * Redaction is idempotent and never echoes a secret; it replaces the secret part with
 * `[REDACTED:<rule>]` and keeps the surrounding text (key names, `Bearer`, URL host).
 */

export type RedactionFindings = Record<string, number>;

export interface RedactionResult {
	readonly text: string;
	readonly findings: RedactionFindings;
}

interface Rule {
	readonly id: string;
	readonly keywords?: readonly string[];
	readonly keywordsLower?: readonly string[];
	readonly regex: RegExp;
	readonly accept?: (secret: string, before: string) => boolean;
}

const CONTEXT_CHARS = 30;

const TERMINATOR = String.raw`(?![\w-])`;

function entropy(value: string): number {
	const counts = new Map<string, number>();
	for (const char of value) counts.set(char, (counts.get(char) ?? 0) + 1);
	let bits = 0;
	for (const count of counts.values()) {
		const p = count / value.length;
		bits -= p * Math.log2(p);
	}
	return bits;
}

const PLACEHOLDER = /^(?:[*#x•._-]+|\$.*|\{\{.*|<.*|%.*|\[REDACTED.*)$/iu;
const PLACEHOLDER_WORDS = /your|example|placeholder|changeme|process\.env|os\.environ|getenv|env\./iu;

function isPlaceholder(value: string): boolean {
	return PLACEHOLDER.test(value) || PLACEHOLDER_WORDS.test(value) || /[()]/u.test(value);
}

const NOT_A_SECRET_SHAPE = [
	/^(?:[~.]{0,2}\/|[a-z][a-z0-9+.-]*:\/\/|[a-z]:\\)/iu,
	/^\d{4}-\d{2}-\d{2}(?:[T\s]|$)/u,
	/^[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+$/u,
	/^[a-z][a-z0-9]*(?:[_-][a-z0-9]+)+$/u,
	/^(?:true|false|null|undefined|none)$/iu,
];

function looksLikeCredential(value: string): boolean {
	if (isPlaceholder(value)) return false;
	if (NOT_A_SECRET_SHAPE.some((shape) => shape.test(value))) return false;
	const mixed = /\d/u.test(value) || /[^\w]/u.test(value);
	const bits = entropy(value);
	return (mixed && bits >= 2.5) || (value.length >= 24 && bits >= 3.5);
}

const PASSWORD_VALUE = String.raw`[^\s"'\x60,;)\]}>]`;
const KEY_TAIL = "(?:s|[_-]?(?:access[_-]?)?(?:key|token|value|string))?";

const OTP_WORDS = [
	"otp",
	"totp",
	"2fa",
	"mfa",
	"passcode",
	"one[- ]?time (?:pass(?:word|code)|code|pin)",
	"(?:verification|security|authentication|authorization|confirmation|login|sign-?in|auth) (?:code|pin)",
	String.raw`\d[- ]digit (?:code|pin|otp)`,
	"your code",
	String.raw`인증\s?(?:번호|코드)`,
	String.raw`보안\s?(?:번호|코드)`,
	String.raw`확인\s?(?:번호|코드)`,
	String.raw`일회용\s?(?:비밀번호|번호|코드)`,
].join("|");
const OTP_GAP = String.raw`(?:[\s:：=\-–\[("'은는이가]|\b(?:is|are|was)\b){0,10}`;

const SECRET_RULES: readonly Rule[] = [
	{
		id: "private-key",
		keywords: ["-----BEGIN"],
		regex: /-----BEGIN[ A-Z0-9_-]{0,100}PRIVATE KEY(?: BLOCK)?-----[A-Za-z0-9+/=\s:,.-]{16,16384}(?:-----END[ A-Z0-9_-]{0,100}PRIVATE KEY(?: BLOCK)?-----)?/u,
	},
	{
		id: "anthropic-api-key",
		keywords: ["sk-ant-"],
		regex: new RegExp(String.raw`\bsk-ant-[a-z0-9]{2,12}-[A-Za-z0-9_-]{40,200}${TERMINATOR}`, "u"),
	},
	{
		id: "openrouter-api-key",
		keywords: ["sk-or-"],
		regex: new RegExp(String.raw`\bsk-or-v1-[a-f0-9]{48,80}${TERMINATOR}`, "u"),
	},
	{
		id: "openai-api-key",
		keywords: ["sk-"],
		regex: new RegExp(
			String.raw`\bsk-(?:(?:proj|svcacct|admin)-[A-Za-z0-9_-]{40,200}|[A-Za-z0-9]{20}T3BlbkFJ[A-Za-z0-9]{20}|[A-Za-z0-9]{40,})${TERMINATOR}`,
			"u",
		),
	},
	{
		id: "aws-access-token",
		keywords: ["AKIA", "ASIA", "ABIA", "ACCA", "A3T"],
		regex: /\b(?:A3T[A-Z0-9]|AKIA|ASIA|ABIA|ACCA)[A-Z0-9]{16}\b/u,
	},
	{
		id: "github-token",
		keywords: ["gh", "github_pat_"],
		regex: new RegExp(String.raw`\b(?:gh[pousr]_[0-9a-zA-Z]{36}|github_pat_\w{82})${TERMINATOR}`, "u"),
	},
	{
		id: "gitlab-token",
		keywords: ["glpat-"],
		regex: new RegExp(String.raw`\bglpat-[\w-]{20,100}${TERMINATOR}`, "u"),
	},
	{
		id: "slack-token",
		keywords: ["xox"],
		regex: /\bxox[abeprs]-[0-9a-zA-Z-]{10,200}/u,
	},
	{
		id: "slack-webhook",
		keywords: ["hooks.slack.com"],
		regex: /hooks\.slack\.com\/(?:services|workflows|triggers)\/(?<sec>[A-Za-z0-9+/_-]{20,100})/u,
	},
	{
		id: "stripe-access-token",
		keywords: ["sk_", "rk_"],
		regex: new RegExp(String.raw`\b[sr]k_(?:test|live|prod)_[a-zA-Z0-9]{10,99}${TERMINATOR}`, "u"),
	},
	{
		id: "gcp-api-key",
		keywords: ["AIza"],
		regex: new RegExp(String.raw`\bAIza[\w-]{35}${TERMINATOR}`, "u"),
	},
	{
		id: "google-oauth-token",
		keywords: ["ya29."],
		regex: new RegExp(String.raw`\bya29\.[\w-]{20,300}${TERMINATOR}`, "u"),
	},
	{
		id: "huggingface-access-token",
		keywords: ["hf_"],
		regex: new RegExp(String.raw`\bhf_[A-Za-z]{34}${TERMINATOR}`, "u"),
	},
	{
		id: "xai-api-key",
		keywords: ["xai-"],
		regex: new RegExp(String.raw`\bxai-[A-Za-z0-9]{60,100}${TERMINATOR}`, "u"),
	},
	{
		id: "groq-api-key",
		keywords: ["gsk_"],
		regex: new RegExp(String.raw`\bgsk_[A-Za-z0-9]{40,60}${TERMINATOR}`, "u"),
	},
	{
		id: "npm-access-token",
		keywords: ["npm_"],
		regex: new RegExp(String.raw`\bnpm_[A-Za-z0-9]{36}${TERMINATOR}`, "u"),
	},
	{
		id: "sendgrid-api-token",
		keywords: ["SG."],
		regex: new RegExp(String.raw`\bSG\.[A-Za-z0-9=_.-]{66}${TERMINATOR}`, "u"),
	},
	{
		id: "telegram-bot-token",
		keywords: [":AA"],
		regex: new RegExp(String.raw`\b\d{8,10}:AA[A-Za-z0-9_-]{33}${TERMINATOR}`, "u"),
	},
	{
		id: "discord-bot-token",
		keywords: ["."],
		regex: new RegExp(String.raw`\b[MNO][A-Za-z\d]{23,25}\.[\w-]{6}\.[\w-]{27,38}${TERMINATOR}`, "u"),
		accept: (value) => entropy(value) >= 3.5 && /\d/u.test(value),
	},
	{
		id: "jwt",
		keywords: ["ey"],
		regex: /\bey[A-Za-z0-9]{17,}\.ey[A-Za-z0-9/\\_-]{17,}\.(?:[A-Za-z0-9/\\_-]{10,}={0,2})?/u,
	},
	{
		id: "totp-secret",
		keywordsLower: ["otpauth"],
		regex: /otpauth(?:-migration)?:\/\/[^\s"'<>]{0,300}?[?&](?:secret|data)=(?<sec>[A-Za-z0-9%+/=_-]{8,500})/iu,
	},
	{
		id: "bearer-token",
		keywordsLower: ["bearer"],
		regex: /\bbearer\s+(?<sec>[A-Za-z0-9._~+/=-]{20,2000})/iu,
		accept: (value) => !isPlaceholder(value),
	},
	{
		id: "url-credentials",
		keywords: ["://"],
		regex: /\b[a-z][a-z0-9+.-]{1,20}:\/\/[^\s:/@]{1,100}:(?<sec>[^\s/@]{3,200})@/iu,
		accept: (value) => !isPlaceholder(value),
	},
	{
		id: "otp-code",
		keywordsLower: [
			"otp",
			"2fa",
			"mfa",
			"passcode",
			"one-time",
			"one time",
			"onetime",
			"code",
			"pin",
			"sign in",
			"sign-in",
			"log in",
			"log-in",
			"verify",
			"authenticate",
			"인증",
			"보안",
			"확인",
			"일회용",
		],
		regex: new RegExp(
			String.raw`(?:${OTP_WORDS})${OTP_GAP}(?<sec>\d{4,8})(?!\d)|(?<![\w-])(?<sec2>\d{4,8})(?![\w-])(?=\s+(?:(?:is|as)\s+(?:your|the)\s+(?:\w+\s+){0,3}(?:code|otp|passcode|pin)|to\s+(?:sign[- ]?in|log[- ]?in|verify|authenticate|confirm))\b)`,
			"iu",
		),
	},
	{
		id: "password",
		keywordsLower: ["password", "passwd", "pwd", "비밀번호", "패스워드", "비번"],
		regex: new RegExp(
			String.raw`(?:password|passwd|pwd|비밀번호|패스워드|비번)s?["']?\s*(?:[:：=]|=>|은|는)\s*["']?(?<sec>${PASSWORD_VALUE}{6,200})`,
			"iu",
		),
		accept: looksLikeCredential,
	},
	{
		id: "generic-secret",
		keywordsLower: [
			"secret",
			"token",
			"api_key",
			"api-key",
			"apikey",
			"access_key",
			"access-key",
			"credential",
			"private_key",
		],
		regex: new RegExp(
			String.raw`(?:secret|token|api[_-]?key|access[_-]?key|private[_-]?key|credential)${KEY_TAIL}["']?\s*(?:[:：=]|=>)\s*["']?(?<sec>${PASSWORD_VALUE}{8,200})`,
			"iu",
		),
		accept: looksLikeCredential,
	},
];

export const PII_RULE_IDS = ["kr-rrn", "kr-bizno", "kr-phone", "email"] as const;
export type PiiRuleId = (typeof PII_RULE_IDS)[number];

const NOT_INSIDE_TOKEN = String.raw`(?<![\w-])`;
const RRN_CONTEXT = /주민|등록번호|외국인|resident|rrn/iu;
const BIZNO_CONTEXT = /사업자|business/iu;
const RRN_WEIGHTS = [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5];
const BIZNO_WEIGHTS = [1, 3, 7, 1, 3, 7, 1, 3, 5];

function weightedSum(digits: string, weights: readonly number[]): number {
	let sum = 0;
	for (const [index, weight] of weights.entries()) sum += Number(digits[index]) * weight;
	return sum;
}

function isCalendarDate(year: number, month: number, day: number): boolean {
	const date = new Date(Date.UTC(year, month - 1, day));
	return date.getUTCFullYear() === year && date.getUTCMonth() === month - 1 && date.getUTCDate() === day;
}

function acceptRrn(match: string, before: string): boolean {
	const digits = match.replace("-", "");
	const gender = Number(digits[6]);
	const century = gender === 1 || gender === 2 || gender === 5 || gender === 6 ? 1900 : 2000;
	const year = century + Number(digits.slice(0, 2));
	if (!isCalendarDate(year, Number(digits.slice(2, 4)), Number(digits.slice(4, 6)))) return false;
	if (RRN_CONTEXT.test(before)) return true;
	if (!match.includes("-")) return false;
	const check = (11 - (weightedSum(digits, RRN_WEIGHTS) % 11)) % 10;
	const expected = gender >= 5 ? (check + 2) % 10 : check;
	return expected === Number(digits[12]);
}

function acceptBizno(match: string, before: string): boolean {
	const digits = match.replaceAll("-", "");
	const sum = weightedSum(digits, BIZNO_WEIGHTS) + Math.floor((Number(digits[8]) * 5) / 10);
	if ((10 - (sum % 10)) % 10 !== Number(digits[9])) return false;
	return match.includes("-") || BIZNO_CONTEXT.test(before);
}

const PII_RULES: readonly (Rule & { readonly id: PiiRuleId })[] = [
	{
		id: "kr-rrn",
		regex: new RegExp(
			String.raw`${NOT_INSIDE_TOKEN}\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])-?[1-8]\d{6}${TERMINATOR}`,
			"u",
		),
		accept: acceptRrn,
	},
	{
		id: "kr-bizno",
		regex: new RegExp(String.raw`${NOT_INSIDE_TOKEN}\d{3}(-?)\d{2}\1\d{5}${TERMINATOR}`, "u"),
		accept: acceptBizno,
	},
	{
		id: "kr-phone",
		regex: new RegExp(
			String.raw`${NOT_INSIDE_TOKEN}(?:01[016789]([-. ]?)\d{3,4}\1\d{4}|\+82[-. ]?1[016789][-. ]?\d{3,4}[-. ]?\d{4}|0(?:2|[3-6][1-5]|70)-\d{3,4}-\d{4})${TERMINATOR}`,
			"u",
		),
	},
	{
		id: "email",
		keywords: ["@"],
		regex: /(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}/u,
	},
];

export type SecretRedactionSurface = "default" | "mcp";

export interface SecretRedactionSettings {
	readonly redact?: boolean;
	readonly redactMcp?: boolean;
	readonly pii?: boolean | readonly PiiRuleId[];
}

export const DEFAULT_REDACT_SECRETS = false;
export const DEFAULT_REDACT_SECRETS_MCP = true;

let processSurface: SecretRedactionSurface = "default";
let configured: SecretRedactionSettings = {};

export function setSecretRedactionSurface(surface: SecretRedactionSurface): void {
	processSurface = surface;
}

export function configureSecretRedaction(settings: SecretRedactionSettings | undefined): void {
	configured = settings ?? {};
}

function envOverride(env: Readonly<Record<string, string | undefined>>): boolean | undefined {
	const value = env.AUTORAG_REDACT_SECRETS?.trim().toLowerCase();
	if (value === "0" || value === "false" || value === "off") return false;
	if (value === "1" || value === "true" || value === "on") return true;
	return undefined;
}

export function secretRedactionEnabled(
	env: Readonly<Record<string, string | undefined>> = process.env,
	surface: SecretRedactionSurface = processSurface,
): boolean {
	const override = envOverride(env);
	if (override !== undefined) return override;
	return surface === "mcp"
		? (configured.redactMcp ?? DEFAULT_REDACT_SECRETS_MCP)
		: (configured.redact ?? DEFAULT_REDACT_SECRETS);
}

export function isPiiRuleId(value: unknown): value is PiiRuleId {
	return (PII_RULE_IDS as readonly unknown[]).includes(value);
}

function piiEnvOverride(env: Readonly<Record<string, string | undefined>>): readonly PiiRuleId[] | undefined {
	const value = env.AUTORAG_REDACT_PII?.trim().toLowerCase();
	if (value === undefined || value === "") return undefined;
	if (value === "0" || value === "false" || value === "off") return [];
	if (value === "1" || value === "true" || value === "on") return PII_RULE_IDS;
	const ids = value.split(",").map((id) => id.trim());
	return ids.every(isPiiRuleId) ? ids : PII_RULE_IDS;
}

export function unknownPiiEnvRules(env: Readonly<Record<string, string | undefined>> = process.env): string[] {
	const value = env.AUTORAG_REDACT_PII?.trim().toLowerCase();
	if (value === undefined || value === "") return [];
	if (["0", "false", "off", "1", "true", "on"].includes(value)) return [];
	return value
		.split(",")
		.map((id) => id.trim())
		.filter((id) => !isPiiRuleId(id));
}

export function enabledPiiRules(env: Readonly<Record<string, string | undefined>> = process.env): readonly PiiRuleId[] {
	const selected = piiEnvOverride(env) ?? configured.pii ?? false;
	if (selected === true) return PII_RULE_IDS;
	if (selected === false) return [];
	return PII_RULE_IDS.filter((id) => selected.includes(id));
}

const NO_RULES: readonly Rule[] = [];

function activeRules(
	env: Readonly<Record<string, string | undefined>>,
	surface: SecretRedactionSurface,
): readonly Rule[] {
	const secrets = secretRedactionEnabled(env, surface) ? SECRET_RULES : NO_RULES;
	const pii = enabledPiiRules(env);
	if (pii.length === 0) return secrets;
	return [...PII_RULES.filter((rule) => pii.includes(rule.id)), ...secrets];
}

export function redactionEnabled(
	env: Readonly<Record<string, string | undefined>> = process.env,
	surface: SecretRedactionSurface = processSurface,
): boolean {
	return activeRules(env, surface).length > 0;
}

const GLOBAL_FLAGS = (flags: string) => (flags.includes("g") ? flags : `${flags}g`);
const globalRegex = new Map<Rule, RegExp>();
function matcherFor(rule: Rule): RegExp {
	let regex = globalRegex.get(rule);
	if (regex === undefined) {
		regex = new RegExp(rule.regex.source, GLOBAL_FLAGS(rule.regex.flags));
		globalRegex.set(rule, regex);
	}
	return regex;
}

function applies(rule: Rule, text: string, lower: () => string): boolean {
	if (rule.keywords === undefined && rule.keywordsLower === undefined) return true;
	if (rule.keywords?.some((keyword) => text.includes(keyword))) return true;
	if (rule.keywordsLower !== undefined) {
		const haystack = lower();
		return rule.keywordsLower.some((keyword) => haystack.includes(keyword));
	}
	return false;
}

const MIN_LENGTH = 6;

function redactWith(rules: readonly Rule[], text: string): RedactionResult {
	if (text.length < MIN_LENGTH) return { text, findings: {} };
	let current = text;
	let findings: RedactionFindings | undefined;
	let lowered: string | undefined;
	let loweredFor: string | undefined;
	const lower = (): string => {
		if (loweredFor !== current) {
			lowered = current.toLowerCase();
			loweredFor = current;
		}
		return lowered as string;
	};
	for (const rule of rules) {
		if (!applies(rule, current, lower)) continue;
		const marker = `[REDACTED:${rule.id}]`;
		let count = 0;
		const replaced = current.replace(matcherFor(rule), (...args) => {
			const groups = args[args.length - 1] as Record<string, string | undefined> | string;
			const named = typeof groups === "object" ? groups : undefined;
			const match = args[0] as string;
			const offset = args[args.length - (named === undefined ? 2 : 3)] as number;
			const before = current.slice(Math.max(0, offset - CONTEXT_CHARS), offset);
			const secret = named?.sec ?? named?.sec2;
			if (secret === undefined) {
				if (rule.accept !== undefined && !rule.accept(match, before)) return match;
				count += 1;
				return marker;
			}
			if (rule.accept !== undefined && !rule.accept(secret, before)) return match;
			count += 1;
			const at = match.lastIndexOf(secret);
			return `${match.slice(0, at)}${marker}${match.slice(at + secret.length)}`;
		});
		if (count > 0) {
			current = replaced;
			findings ??= {};
			findings[rule.id] = (findings[rule.id] ?? 0) + count;
		}
	}
	return { text: current, findings: findings ?? {} };
}

export function redactSecretsWithReport(text: string): RedactionResult {
	return redactWith(SECRET_RULES, text);
}

export function redactSecrets(text: string): string {
	return redactSecretsWithReport(text).text;
}

export function redactPiiWithReport(text: string, ids: readonly PiiRuleId[] = PII_RULE_IDS): RedactionResult {
	return redactWith(
		PII_RULES.filter((rule) => ids.includes(rule.id)),
		text,
	);
}

export function redact(
	text: string,
	env: Readonly<Record<string, string | undefined>> = process.env,
	surface: SecretRedactionSurface = processSurface,
): string {
	const rules = activeRules(env, surface);
	if (rules.length === 0) return text;
	const result = redactWith(rules, text);
	const tally = tallyScope.getStore();
	if (tally !== undefined) {
		for (const [id, count] of Object.entries(result.findings)) tally[id] = (tally[id] ?? 0) + count;
	}
	return result.text;
}

const tallyScope = new AsyncLocalStorage<RedactionFindings>();

export function withRedactionTally<T>(tally: RedactionFindings, run: () => T): T {
	return tallyScope.run(tally, run);
}
