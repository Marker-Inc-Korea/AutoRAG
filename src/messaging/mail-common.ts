import { MessagingError } from "./types.ts";

/** One send reaches at most this many addresses, so a prompt-injected "email everyone" stays small. */
export const MAX_RECIPIENTS = 10;

/** No whitespace, no list separators, no display-name syntax, and no leading dash. */
export const MAIL_ADDRESS = /^(?!-)[^\s@<>(),;:"\\]+@[^\s@<>(),;:"\\]+\.[^\s@<>(),;:"\\]+$/;

export function oneLine(text: string): string {
	return text.replace(/[\r\n]+/g, " ");
}

/** The checks every email channel makes before it touches the network. Returns the trimmed subject. */
export function checkMail(to: readonly string[], subject: string | undefined): string {
	if (to.length === 0) throw new MessagingError("Email needs at least one recipient in `to`.");
	if (to.length > MAX_RECIPIENTS) {
		throw new MessagingError(`Email to ${to.length} recipients refused: at most ${MAX_RECIPIENTS} per message.`);
	}
	const bad = to.find((address) => !MAIL_ADDRESS.test(address));
	if (bad !== undefined) throw new MessagingError(`"${oneLine(bad)}" is not an email address.`);
	const trimmed = subject?.trim() ?? "";
	if (trimmed === "") throw new MessagingError("Email needs a subject.");
	if (/[\r\n]/.test(trimmed)) throw new MessagingError("An email subject must be one line.");
	return trimmed;
}
