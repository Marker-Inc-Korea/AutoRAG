import type { ExtensionAPI, MessageRenderer } from "@earendil-works/pi-coding-agent";
import type { Component } from "@earendil-works/pi-tui";
import {
	DECISION_MODEL_UNAVAILABLE_CODE,
	type DecisionModelFailureReason,
	DecisionModelUnavailableError,
} from "../agent/decision-model-error.ts";
import { MinSyncRequiredError } from "../minsync/errors.ts";
import { redactValue } from "../privacy/apply.ts";
import {
	ERROR_TYPE,
	INTERRUPTED_ENTRY,
	type InterruptedData,
	type NoticeDetails,
	RERANK_FAILED_TYPE,
	UPDATE_TYPE,
} from "./contract.ts";
import { clip, GLYPH, oneLine, type Paint, plainLines, wrap } from "./style.ts";
import { renderQuestion } from "./user-text.ts";

type Explanation = Pick<NoticeDetails, "title" | "reason" | "action">;

const ASK_AGAIN = "press ↑ and Enter to ask again";
const LOGIN = `Run /login, then ${ASK_AGAIN}`;
const RETRY = `Wait a moment, then ${ASK_AGAIN}`;
const CHECK_NETWORK = `Check the network connection, then ${ASK_AGAIN}`;
const CHOOSE_DECISION_MODEL = "Set jev.model to one listed by: autorag models list --decision";

const DECISION_MODEL: Readonly<Record<DecisionModelFailureReason, (backend: string) => Explanation>> = {
	disabled: () => ({
		title: "The decision model is turned off",
		reason: "AutoRAG needs it to choose where to look.",
		action: "Remove jev: false from the config file",
	}),
	"missing-credential": (backend) => ({
		title: "The decision model is not connected",
		reason: `${backend} has no API key.`,
		action: LOGIN,
	}),
	unauthorized: (backend) => ({
		title: "The decision model is not connected",
		reason: `${backend} rejected the API key.`,
		action: LOGIN,
	}),
	"payment-required": (backend) => ({
		title: "The decision model has no credit left",
		reason: `The ${backend} account is out of credit.`,
		action: "Add credit, or set jev.backend to another service",
	}),
	"model-not-found": (backend) => ({
		title: "The decision model was not found",
		reason: `${backend} does not serve this model.`,
		action: CHOOSE_DECISION_MODEL,
	}),
	"rate-limited": (backend) => ({
		title: "The decision model is busy",
		reason: `${backend} is limiting requests.`,
		action: RETRY,
	}),
	unreachable: (backend) => ({
		title: "The decision model cannot be reached",
		reason: `${backend} did not respond.`,
		action: CHECK_NETWORK,
	}),
	"unsupported-question": () => ({
		title: "The decision model does not fit",
		reason: "It cannot answer the questions AutoRAG asks.",
		action: CHOOSE_DECISION_MODEL,
	}),
	"invalid-response": (backend) => ({
		title: "The decision model gave no usable answer",
		reason: `${backend} replied in an unexpected form.`,
		action: "Check jev.backend and jev.model in the config file",
	}),
};

const NETWORK_CODES: ReadonlySet<string> = new Set([
	"ECONNREFUSED",
	"ECONNRESET",
	"ENOTFOUND",
	"EAI_AGAIN",
	"ETIMEDOUT",
	"EHOSTUNREACH",
	"ENETUNREACH",
	"UND_ERR_CONNECT_TIMEOUT",
	"UND_ERR_SOCKET",
]);
const NETWORK_TEXT = /\b(?:fetch failed|socket hang up|connection error|network error)\b/iu;
const STATUS_TEXT = /^(?:error:\s*)?(\d{3})\b|\b(?:http|status)(?:\s+(?:code|error))?[\s:(]+(\d{3})\b/iu;
const NO_CREDENTIAL_TEXT = /\bno api key\b|\binvalid (?:api key|x-api-key)\b/iu;
const NO_ENGINE_TEXT = /^MinSync (?:is required|\S+ or newer is required)/u;
const RAW_LIMIT = 8_000;

function field(value: unknown, key: string): unknown {
	return value !== null && typeof value === "object" ? (value as Record<string, unknown>)[key] : undefined;
}

function causes(error: unknown): unknown[] {
	const chain: unknown[] = [];
	for (let current = error; current !== undefined && current !== null && chain.length < 5; ) {
		if (chain.includes(current)) break;
		chain.push(current);
		current = field(current, "cause");
	}
	return chain;
}

function messageOf(error: unknown): string {
	const message = field(error, "message");
	if (typeof message === "string") return message;
	return typeof error === "string" || typeof error === "number" ? String(error) : "";
}

function httpStatus(chain: readonly unknown[], message: string): number | undefined {
	for (const error of chain) {
		for (const value of [
			field(error, "status"),
			field(error, "statusCode"),
			field(field(error, "response"), "status"),
		]) {
			if (typeof value === "number") return value;
		}
	}
	const match = STATUS_TEXT.exec(message);
	const text = match?.[1] ?? match?.[2];
	return text === undefined ? undefined : Number(text);
}

function decisionFailure(error: unknown, message: string): Explanation | undefined {
	if (error instanceof DecisionModelUnavailableError)
		return DECISION_MODEL[error.reason](oneLine(error.backend ?? "The service"));
	if (!message.startsWith(`[${DECISION_MODEL_UNAVAILABLE_CODE}]`)) return undefined;
	const match = /unavailable \(([a-z-]+)\)\.\s+(?:([\w.-]+) \/ )?/u.exec(message);
	const reason = match?.[1] ?? "";
	return Object.hasOwn(DECISION_MODEL, reason)
		? DECISION_MODEL[reason as DecisionModelFailureReason](match?.[2] ?? "The service")
		: undefined;
}

function explain(error: unknown, message: string): Explanation {
	const decision = decisionFailure(error, message);
	if (decision !== undefined) return decision;
	const firstLine = oneLine(message.split("\n").find((line) => line.trim() !== "") ?? "");
	const chain = causes(error);
	if (chain.some((entry) => entry instanceof MinSyncRequiredError) || NO_ENGINE_TEXT.test(message))
		return {
			title: "The search engine is not installed",
			action: "Run /refresh, or autorag setup if automatic installs are off",
		};
	const status = httpStatus(chain, message);
	if (status === 401 || status === 403 || NO_CREDENTIAL_TEXT.test(message))
		return { title: "The model is not connected", reason: firstLine, action: LOGIN };
	if (status === 429) return { title: "The model is limiting requests", reason: firstLine, action: RETRY };
	const offline = chain.some(
		(entry) => NETWORK_CODES.has(String(field(entry, "code"))) || NETWORK_TEXT.test(messageOf(entry)),
	);
	if (offline) return { title: "The service cannot be reached", reason: firstLine, action: CHECK_NETWORK };
	return { title: firstLine === "" ? "The search failed" : firstLine };
}

export function describeFailure(error: unknown, undeliveredQuestion: string | undefined): NoticeDetails {
	const message = messageOf(error);
	const { title, reason, action } = explain(error, message);
	const raw = causes(error)
		.map(messageOf)
		.filter((text) => text !== "")
		.join("\n")
		.slice(0, RAW_LIMIT);
	return {
		title: redactValue(title),
		...(reason === undefined || reason === "" ? {} : { reason: redactValue(reason) }),
		...(action === undefined ? {} : { action }),
		raw: redactValue(raw === "" ? title : raw),
		...(undeliveredQuestion === undefined ? {} : { question: undeliveredQuestion }),
	};
}

function textOf(content: Parameters<MessageRenderer>[0]["content"]): string {
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	return content.flatMap((block) => (block.type === "text" ? [block.text] : [])).join("\n");
}

function parseDetails(value: unknown): NoticeDetails | undefined {
	const title = field(value, "title");
	const raw = field(value, "raw");
	if (typeof title !== "string" || typeof raw !== "string") return undefined;
	const optional = (key: "reason" | "action" | "question"): Partial<NoticeDetails> => {
		const text = field(value, key);
		return typeof text === "string" ? { [key]: text } : {};
	};
	return { title, raw, ...optional("reason"), ...optional("action"), ...optional("question") };
}

function block(lead: string, text: string, width: number): string[] {
	const column = 3;
	return text
		.split("\n")
		.flatMap((line) => wrap(line, width - column))
		.map((row, index) => clip((index === 0 ? lead : " ".repeat(column)) + row, width));
}

function component(render: (width: number) => string[]): Component {
	return { render, invalidate: () => undefined };
}

function questionRows(question: string | undefined, width: number, paint: Paint): string[] {
	return question === undefined || question.trim() === "" ? [] : [...renderQuestion(question, width, paint), ""];
}

function drawFailure(details: NoticeDetails, expanded: boolean, key: string, width: number, paint: Paint): string[] {
	const { question } = details;
	const [title, raw] = [plainLines(details.title), plainLines(details.raw)];
	const reason = details.reason === undefined ? undefined : plainLines(details.reason);
	const action = details.action === undefined ? undefined : plainLines(details.action);
	return [
		...questionRows(question, width, paint),
		...block(` ${paint.fg("error", GLYPH.failed)} `, paint.fg("text", title), width),
		...(reason === undefined ? [] : block("   ", paint.fg("text", reason), width)),
		...(action === undefined ? [] : block("   ", paint.fg("accent", `→ ${action}`), width)),
		...(expanded
			? block("   ", paint.fg("muted", raw), width)
			: raw.trim() === title
				? []
				: [clip(paint.fg("dim", `   ${key} for details`), width)]),
	];
}

export function registerNotices(pi: ExtensionAPI): void {
	pi.registerMessageRenderer(ERROR_TYPE, (message, { expanded, keyText }, theme) => {
		const details = parseDetails(message.details) ?? describeFailure(textOf(message.content), undefined);
		return component((width) => drawFailure(details, expanded, keyText("app.tools.expand"), width, theme));
	});
	pi.registerMessageRenderer(UPDATE_TYPE, (message, _options, theme) => {
		const text = plainLines(textOf(message.content)).trim();
		return component((width) => block(` ${theme.fg("accent", "→")} `, theme.fg("muted", text), width));
	});
	pi.registerMessageRenderer(RERANK_FAILED_TYPE, (message, { expanded, keyText }, theme) => {
		const text = redactValue(plainLines(textOf(message.content)).trim());
		return component((width) => {
			const lead = ` ${theme.fg("warning", GLYPH.failed)} `;
			if (expanded) return block(lead, theme.fg("muted", text), width);
			const row = clip(lead + theme.fg("muted", oneLine(text)), width);
			return [row, clip(theme.fg("dim", `   ${keyText("app.tools.expand")} for details`), width)];
		});
	});
	pi.registerEntryRenderer<InterruptedData>(INTERRUPTED_ENTRY, (entry, _options, theme) => {
		const value = field(entry.data, "question");
		const question = typeof value === "string" && value.trim() !== "" ? value : undefined;
		const text = question === undefined ? "Stopped" : `Stopped ${GLYPH.separator} press ↑ to edit and ask again`;
		return component((width) => [
			...questionRows(question, width, theme),
			clip(` ${theme.fg("dim", GLYPH.branch)} ${theme.fg("muted", text)}`, width),
		]);
	});
}
