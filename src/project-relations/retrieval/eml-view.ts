import type { AddressObject, EmailAddress, ParsedMail } from "mailparser";
import { simpleParser } from "mailparser";
import type { Clue, Excerpt, Resource } from "../types.ts";
import {
	clue,
	EML_VIEW_ID,
	type Extraction,
	lineExcerpt,
	makeExcerpt,
	paragraphBlocks,
	patternClues,
	viewLines,
} from "./excerpts.ts";

type HeaderKind = "subject" | "sender" | "recipient" | "date" | "thread" | "attachment";

interface HeaderLine {
	readonly kind: HeaderKind;
	readonly text: string;
	readonly values: readonly string[];
}

export interface EmlView {
	readonly lines: readonly string[];
	readonly headerCount: number;
	readonly headers: readonly HeaderLine[];
}

export async function renderEmlView(bytes: Uint8Array): Promise<EmlView> {
	const parsed = await simpleParser(Buffer.from(bytes));
	const headers: HeaderLine[] = [];
	const add = (kind: HeaderKind, name: string, value: string | undefined, values: readonly string[]): void => {
		const flat = singleLine(value ?? "");
		if (flat.length === 0) return;
		headers.push({ kind, text: `${name}: ${flat}`, values });
	};
	add("subject", "Subject", parsed.subject, parsed.subject === undefined ? [] : [singleLine(parsed.subject)]);
	add("sender", "From", addressText(parsed.from), addresses(parsed.from));
	add("recipient", "To", addressText(parsed.to), addresses(parsed.to));
	add("recipient", "Cc", addressText(parsed.cc), addresses(parsed.cc));
	const date = parsed.date?.toISOString();
	add("date", "Date", date, date === undefined ? [] : [date]);
	add("thread", "Message-ID", parsed.messageId, parsed.messageId === undefined ? [] : [parsed.messageId]);
	add("thread", "In-Reply-To", parsed.inReplyTo, parsed.inReplyTo === undefined ? [] : [parsed.inReplyTo]);
	const references = referenceList(parsed);
	add("thread", "References", references.join(" "), references);
	for (const attachment of parsed.attachments) {
		const filename = attachment.filename === undefined ? "" : singleLine(attachment.filename);
		add("attachment", "Attachment", filename, [filename]);
	}
	const body = typeof parsed.text === "string" ? viewLines(parsed.text) : [];
	return {
		lines: [...headers.map((header) => header.text), "", ...body],
		headerCount: headers.length,
		headers,
	};
}

export async function extractEml(resource: Resource, bytes: Uint8Array): Promise<Extraction> {
	const view = await renderEmlView(bytes);
	const excerpts: Excerpt[] = [];
	const clues: Clue[] = [];
	view.headers.forEach((header, index) => {
		const line = index + 1;
		const excerpt = makeExcerpt(resource, { viewId: EML_VIEW_ID, startLine: line, endLine: line }, header.text);
		excerpts.push(excerpt);
		clues.push(...headerClues(header, excerpt));
	});
	const bodyStart = view.headerCount + 2;
	for (const block of paragraphBlocks(view.lines.slice(bodyStart - 1), bodyStart)) {
		const excerpt = lineExcerpt(resource, EML_VIEW_ID, block);
		excerpts.push(excerpt);
		clues.push(...patternClues(excerpt, block.lines));
	}
	return { excerpts, clues, diagnostics: [] };
}

function headerClues(header: HeaderLine, excerpt: Excerpt): Clue[] {
	switch (header.kind) {
		case "subject":
			return [
				...header.values.map((subject) => clue("subject", subject, excerpt, subject, "content")),
				...patternClues(excerpt, [header.text]),
			];
		case "sender":
			return header.values.flatMap((address) => addressClues("sender", address, excerpt));
		case "recipient":
			return header.values.flatMap((address) => addressClues("recipient", address, excerpt));
		case "thread":
			return header.values.map((id) => clue("thread_id", id, excerpt, id, "content"));
		case "attachment":
			return [
				clue("attachment_name", header.values[0]!, excerpt, header.values[0]!, "content"),
				...patternClues(excerpt, [header.text]).filter((item) => item.kind === "identifier"),
			];
		case "date":
			return header.values.map((date) => clue("date", date, excerpt, date, "content"));
	}
}

function addressClues(kind: "sender" | "recipient", address: string, excerpt: Excerpt): Clue[] {
	const domain = address.split("@")[1];
	return [
		clue(kind, address, excerpt, address, "content"),
		...(domain === undefined || domain.length === 0 ? [] : [clue("domain", domain, excerpt, address, "content")]),
	];
}

function singleLine(value: string): string {
	return value.replace(/\s*[\r\n]+\s*/g, " ").trim();
}

function addressText(address: AddressObject | AddressObject[] | undefined): string | undefined {
	if (address === undefined) return undefined;
	return (Array.isArray(address) ? address : [address]).map((item) => item.text).join(", ");
}

function addresses(address: AddressObject | AddressObject[] | undefined): string[] {
	if (address === undefined) return [];
	const objects = Array.isArray(address) ? address : [address];
	return flatten(objects.flatMap((item) => item.value));
}

function flatten(entries: readonly EmailAddress[]): string[] {
	return entries.flatMap((entry) =>
		entry.group !== undefined
			? flatten(entry.group)
			: entry.address !== undefined && entry.address.length > 0
				? [entry.address]
				: [],
	);
}

function referenceList(parsed: ParsedMail): string[] {
	if (parsed.references === undefined) return [];
	const values = Array.isArray(parsed.references) ? parsed.references : [parsed.references];
	return values.flatMap((value) => value.split(/\s+/)).filter((value) => value.length > 0);
}
