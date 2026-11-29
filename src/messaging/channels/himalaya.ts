import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { spawnProcess } from "../../minsync/process.ts";
import type { ChannelKind } from "../registry.ts";
import { MessagingConfigError, MessagingError, type OutboundChannel } from "../types.ts";

/**
 * The user's own mailbox, through the Himalaya account that mailcrawl already reads. One login serves both: mailcrawl
 * syncs the account for search and this channel sends from it. Nothing secret is configured here: the account's
 * password lives where Himalaya keeps it (its own `password.command`, normally the OS keychain), and AutoRAG never
 * sees it.
 *
 * `send` mode sends the message; `draft` mode only saves it to the Drafts mailbox for the user to send themselves.
 */
export interface HimalayaChannelConfig {
	readonly kind: "himalaya";
	/** The Himalaya account name (`himalaya account list`), the same one a mailcrawl connection names. */
	readonly account: string;
	readonly mode: "send" | "draft";
	/** Explicit himalaya binary; default is a bare `himalaya` lookup. */
	readonly binaryPath?: string;
	/** Explicit Himalaya config file; default is Himalaya's own. */
	readonly himalayaConfig?: string;
}

/** One send reaches at most this many addresses, so a prompt-injected "email everyone" stays small. */
export const MAX_RECIPIENTS = 10;

const FIELDS = new Set(["kind", "account", "mode", "binaryPath", "himalayaConfig"]);
const ACCOUNT = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
/** No whitespace, no list separators, no display-name syntax (Himalaya splits `--to` on commas), and no leading dash. */
const ADDRESS = /^(?!-)[^\s@<>(),;:"\\]+@[^\s@<>(),;:"\\]+\.[^\s@<>(),;:"\\]+$/;
const SEND_TIMEOUT_MS = 90_000;
const ERROR_TEXT_CHARS = 600;
const INSTALL = "brew install himalaya   (other platforms: https://github.com/pimalaya/himalaya/releases)";

function optionalPath(raw: Record<string, unknown>, key: string, path: string): string | undefined {
	const value = raw[key];
	if (value === undefined) return undefined;
	if (typeof value !== "string" || value.trim() === "") {
		throw new MessagingConfigError(`${path}.${key} must be a non-empty path`);
	}
	return value;
}

function oneLine(text: string): string {
	return text.replace(/[\r\n]+/g, " ");
}

interface Receipt {
	readonly id?: string;
	readonly saved: boolean;
	readonly sent: boolean;
	readonly queued: boolean;
	readonly errors: readonly string[];
}

/** Himalaya prints `{"id":…,"saved":…,"sent":…,"queued":…,"errors":[…]}` for `--json`; anything else is unconfirmed. */
function parseReceipt(stdout: string): Receipt | undefined {
	let parsed: unknown;
	try {
		parsed = JSON.parse(stdout);
	} catch {
		return undefined;
	}
	if (typeof parsed !== "object" || parsed === null) return undefined;
	const record = parsed as Record<string, unknown>;
	if (typeof record.sent !== "boolean" && typeof record.saved !== "boolean") return undefined;
	const errors = Array.isArray(record.errors) ? record.errors.map((entry) => String(entry)) : [];
	return {
		...(typeof record.id === "string" || typeof record.id === "number" ? { id: String(record.id) } : {}),
		saved: record.saved === true,
		sent: record.sent === true,
		queued: record.queued === true,
		errors,
	};
}

export const himalayaKind: ChannelKind<HimalayaChannelConfig> = {
	kind: "himalaya",
	validate(raw, path) {
		for (const key of Object.keys(raw)) {
			if (!FIELDS.has(key)) throw new MessagingConfigError(`${path}.${key} is not a recognized field`);
		}
		if (typeof raw.account !== "string" || !ACCOUNT.test(raw.account)) {
			throw new MessagingConfigError(
				`${path}.account must be a Himalaya account name (letters, digits, "." "_" "-"), as \`himalaya account list\` shows it`,
			);
		}
		const mode = raw.mode ?? "send";
		if (mode !== "send" && mode !== "draft") {
			throw new MessagingConfigError(`${path}.mode must be "send" or "draft"`);
		}
		const binaryPath = optionalPath(raw, "binaryPath", path);
		const himalayaConfig = optionalPath(raw, "himalayaConfig", path);
		return {
			kind: "himalaya",
			account: raw.account,
			mode,
			...(binaryPath === undefined ? {} : { binaryPath }),
			...(himalayaConfig === undefined ? {} : { himalayaConfig }),
		};
	},
	create(id, config, runtime): OutboundChannel {
		const exec = runtime.exec ?? ((command, args, options) => spawnProcess(command, args, tmpdir(), options));
		const binary = config.binaryPath ?? "himalaya";
		const draft = config.mode === "draft";
		return {
			id,
			kind: "himalaya",
			addressing: "recipient",
			whereTo: () =>
				draft
					? `a draft in your own mailbox (Himalaya account "${config.account}"), not sent`
					: `your own mailbox (Himalaya account "${config.account}")`,
			describe: () =>
				draft
					? `drafts in your own mailbox (Himalaya account "${config.account}"); nothing is sent, you send it yourself; needs "to" and "subject"`
					: `email from your own mailbox (Himalaya account "${config.account}"); needs "to" and "subject"`,
			async send(message, signal) {
				const to = message.to ?? [];
				if (to.length === 0) throw new MessagingError("Email needs at least one recipient in `to`.");
				if (to.length > MAX_RECIPIENTS) {
					throw new MessagingError(
						`Email to ${to.length} recipients refused: at most ${MAX_RECIPIENTS} per message.`,
					);
				}
				const bad = to.find((address) => !ADDRESS.test(address));
				if (bad !== undefined) throw new MessagingError(`"${oneLine(bad)}" is not an email address.`);
				const subject = message.subject?.trim() ?? "";
				if (subject === "") throw new MessagingError("Email needs a subject.");
				if (/[\r\n]/.test(subject)) throw new MessagingError("An email subject must be one line.");

				// The body goes through a private file: not argv (visible to other processes, size-limited).
				const dir = mkdtempSync(join(tmpdir(), "autorag-mail-"));
				const bodyFile = join(dir, "body.txt");
				try {
					writeFileSync(bodyFile, message.text, { mode: 0o600 });
					// Every value is fused to its flag (`--to=x`), so a value can never be read as another option.
					const args = [
						`--account=${config.account}`,
						...(config.himalayaConfig === undefined ? [] : [`--config=${config.himalayaConfig}`]),
						"message",
						"compose",
						...to.map((address) => `--to=${address}`),
						`--subject=${subject}`,
						`--body-file=${bodyFile}`,
						...(draft ? ["--save=drafts"] : ["--send"]),
						"--json",
					];
					let result: Awaited<ReturnType<typeof exec>>;
					try {
						result = await exec(binary, args, {
							timeoutMs: SEND_TIMEOUT_MS,
							...(signal === undefined ? {} : { signal }),
						});
					} catch (error) {
						if (signal?.aborted === true) throw error;
						if ((error as { code?: unknown }).code === "ENOENT") {
							throw new MessagingError(
								`himalaya is not installed or not on PATH (${binary}). Install it with: ${INSTALL}`,
							);
						}
						throw new MessagingError(
							`himalaya could not be started: ${error instanceof Error ? error.message : String(error)}`,
						);
					}
					if (result.timedOut === true) {
						throw new MessagingError(
							`himalaya timed out after ${SEND_TIMEOUT_MS} ms; the message may not have been sent.`,
						);
					}
					if (!result.ok) {
						const why = oneLine(
							(result.stderr.trim() || result.stdout.trim() || `exit code ${result.code}`).slice(
								0,
								ERROR_TEXT_CHARS,
							),
						);
						throw new MessagingError(`himalaya did not ${draft ? "save the draft" : "send the message"}: ${why}`);
					}
					const receipt = parseReceipt(result.stdout);
					if (receipt === undefined) {
						throw new MessagingError(
							"himalaya answered without a receipt, so the message cannot be confirmed as " +
								`${draft ? "saved" : "sent"}. Check your ${draft ? "Drafts" : "Sent"} mailbox before trying again.`,
						);
					}
					if (receipt.errors.length > 0) {
						throw new MessagingError(
							`himalaya reported: ${oneLine(receipt.errors.join("; ").slice(0, ERROR_TEXT_CHARS))}`,
						);
					}
					const recipients = to.join(", ");
					if (draft) {
						if (receipt.sent) {
							throw new MessagingError(
								"himalaya sent a message in draft mode, which must not send. Check your Sent mailbox.",
							);
						}
						if (!receipt.saved) throw new MessagingError("himalaya did not confirm that the draft was saved.");
						return {
							destination: `a draft in your Drafts mailbox for ${recipients} (not sent)`,
							ids: [receipt.id ?? "draft"],
						};
					}
					if (!receipt.sent) {
						throw new MessagingError(
							receipt.queued
								? "himalaya queued the message but did not send it, so it is not confirmed as sent."
								: "himalaya did not confirm that the message was sent.",
						);
					}
					return { destination: recipients, ids: [receipt.id ?? "sent"] };
				} finally {
					rmSync(dir, { recursive: true, force: true });
				}
			},
		};
	},
};
