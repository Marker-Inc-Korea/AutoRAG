import { MAIL_ADDRESS } from "../mail-common.ts";
import { MessagingError } from "../types.ts";

export interface RawMail {
	readonly to: readonly string[];
	readonly subject: string;
	readonly text: string;
}

const LINE = 76;

function wrap(base64: string): string {
	return base64.match(new RegExp(`.{1,${LINE}}`, "g"))?.join("\r\n") ?? "";
}

function encodeSubject(subject: string): string {
	// eslint-disable-next-line no-control-regex
	return /^[\x20-\x7e]*$/.test(subject) ? subject : `=?UTF-8?B?${Buffer.from(subject, "utf8").toString("base64")}?=`;
}

/**
 * An RFC 5322 message as the Gmail API wants it: base64url of the whole mail. Plain UTF-8 text, base64 body, CRLF
 * line ends. No From (Gmail uses the logged-in account), no Cc, no Bcc: only what the person saw on the card.
 */
export function buildRawMessage(mail: RawMail): string {
	if (/[\r\n]/.test(mail.subject)) throw new MessagingError("An email subject must be one line.");
	for (const address of mail.to) {
		if (!MAIL_ADDRESS.test(address)) throw new MessagingError("That is not an email address.");
	}
	const body = wrap(Buffer.from(mail.text.replace(/\r?\n/g, "\r\n"), "utf8").toString("base64"));
	const head = [
		`To: ${mail.to.join(", ")}`,
		`Subject: ${encodeSubject(mail.subject)}`,
		"MIME-Version: 1.0",
		'Content-Type: text/plain; charset="UTF-8"',
		"Content-Transfer-Encoding: base64",
	].join("\r\n");
	return Buffer.from(`${head}\r\n\r\n${body}\r\n`, "utf8").toString("base64url");
}
