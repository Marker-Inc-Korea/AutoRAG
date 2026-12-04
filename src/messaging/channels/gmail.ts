import { buildRawMessage } from "../gmail/mime.ts";
import { GoogleOAuthError, RELOGIN_HINT } from "../gmail/oauth.ts";
import { createGmailTokenSource, osSecretStore } from "../gmail/tokens.ts";
import { checkMail, MAIL_ADDRESS } from "../mail-common.ts";
import type { ChannelKind } from "../registry.ts";
import { scrubSecrets } from "../support.ts";
import { MessagingConfigError, MessagingError, type OutboundChannel } from "../types.ts";

/**
 * The user's own Gmail, through Google's OAuth and the Gmail API. `autorag connect gmail` does the login (the
 * browser, Google's own page); the tokens live in the OS keychain and never in this config, which names only the
 * mailbox. `send` mode sends the message; `draft` mode only saves it to Drafts for the user to send.
 */
export interface GmailChannelConfig {
	readonly kind: "gmail";
	/** The Gmail address that was logged in. */
	readonly account: string;
	readonly mode: "send" | "draft";
}

const FIELDS = new Set(["kind", "account", "mode"]);
const API = "https://gmail.googleapis.com/gmail/v1/users/me";
const SEND_TIMEOUT_MS = 30_000;
const ERROR_TEXT_CHARS = 400;

function oneLine(text: string): string {
	return text.replace(/[\r\n]+/g, " ");
}

interface ApiError {
	readonly message?: string;
	readonly status?: string;
	readonly errors?: readonly { reason?: string }[];
}

function parseApiError(raw: string): ApiError {
	try {
		const parsed = JSON.parse(raw) as { error?: ApiError };
		return typeof parsed.error === "object" && parsed.error !== null ? parsed.error : {};
	} catch {
		return {};
	}
}

export const gmailKind: ChannelKind<GmailChannelConfig> = {
	kind: "gmail",
	validate(raw, path) {
		for (const key of Object.keys(raw)) {
			if (!FIELDS.has(key)) throw new MessagingConfigError(`${path}.${key} is not a recognized field`);
		}
		if (typeof raw.account !== "string" || !MAIL_ADDRESS.test(raw.account)) {
			throw new MessagingConfigError(
				`${path}.account must be the Gmail address you logged in with (\`autorag connect gmail\`)`,
			);
		}
		const mode = raw.mode ?? "send";
		if (mode !== "send" && mode !== "draft") throw new MessagingConfigError(`${path}.mode must be "send" or "draft"`);
		return { kind: "gmail", account: raw.account.toLowerCase(), mode };
	},
	create(id, config, runtime): OutboundChannel {
		const draft = config.mode === "draft";
		const source = createGmailTokenSource({
			store: runtime.secrets ?? osSecretStore(),
			fetch: runtime.fetch,
			email: config.account,
			...(runtime.now === undefined ? {} : { now: runtime.now }),
		});
		return {
			id,
			kind: "gmail",
			addressing: "recipient",
			where: () => ({ kind: "gmail", account: config.account, mode: draft ? "draft" : "send" }),
			whereTo: () =>
				draft ? `a draft in your own Gmail (${config.account}), not sent` : `your own Gmail (${config.account})`,
			describe: () =>
				draft
					? `drafts in your own Gmail (${config.account}); nothing is sent, you send it yourself; needs "to" and "subject"`
					: `email from your own Gmail (${config.account}); needs "to" and "subject"`,
			async send(message, signal) {
				const to = message.to ?? [];
				const subject = checkMail(to, message.subject);
				const raw = buildRawMessage({ to, subject, text: message.text });

				const login = await source.read();
				if (login === undefined) {
					throw new MessagingError(`There is no Gmail login for ${config.account}. ${RELOGIN_HINT}`);
				}
				const secrets = [login.accessToken ?? "", login.refreshToken, login.clientSecret];
				const url = draft ? `${API}/drafts` : `${API}/messages/send`;
				const body = JSON.stringify(draft ? { message: { raw } } : { raw });

				const attempt = async (force: boolean): Promise<Response> => {
					const token = await source.accessToken({ force });
					secrets.push(token);
					const timeout = AbortSignal.timeout(SEND_TIMEOUT_MS);
					try {
						return await runtime.fetch(url, {
							method: "POST",
							headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
							body,
							signal: signal === undefined ? timeout : AbortSignal.any([signal, timeout]),
						});
					} catch (error) {
						if (signal?.aborted === true) throw error;
						const why = timeout.aborted
							? `timed out after ${SEND_TIMEOUT_MS} ms`
							: scrubSecrets(error instanceof Error ? error.message : String(error), secrets);
						throw new MessagingError(
							`Gmail request ${why}; the message may not have been ${draft ? "saved" : "sent"}. Check your ${draft ? "Drafts" : "Sent"} mailbox before trying again.`,
						);
					}
				};

				let response: Response;
				try {
					response = await attempt(false);
					// A 401 means Gmail did not look at the message at all, so one retry with a new token cannot send twice.
					if (response.status === 401) {
						await response.text().catch(() => undefined);
						response = await attempt(true);
					}
				} catch (error) {
					if (error instanceof GoogleOAuthError) throw new MessagingError(error.message);
					throw error;
				}
				const text = await response.text();
				if (!response.ok) {
					const detail = parseApiError(text);
					const reason = detail.errors?.[0]?.reason;
					if (
						response.status === 401 ||
						/insufficient/i.test(detail.message ?? "") ||
						detail.status === "PERMISSION_DENIED"
					) {
						throw new MessagingError(
							`Gmail refused this login (HTTP ${response.status}): it may not have permission to send. ${RELOGIN_HINT}`,
						);
					}
					if (reason === "accessNotConfigured" || /has not been used|is disabled/i.test(detail.message ?? "")) {
						throw new MessagingError(
							"The Gmail API is switched off in the Google project this login belongs to. Enable it in the Google Cloud console (APIs & Services > Gmail API).",
						);
					}
					const why = oneLine(scrubSecrets(detail.message ?? text, secrets).slice(0, ERROR_TEXT_CHARS));
					const unsure = response.status >= 500 || response.status === 429;
					throw new MessagingError(
						`Gmail rejected the ${draft ? "draft" : "message"} (HTTP ${response.status}): ${why}.${unsure ? ` The message may not have been ${draft ? "saved" : "sent"}: check your ${draft ? "Drafts" : "Sent"} mailbox before trying again.` : ""}`,
					);
				}
				let reply: { id?: string; labelIds?: readonly string[]; message?: { id?: string } };
				try {
					reply = JSON.parse(text);
				} catch {
					reply = {};
				}
				const recipients = to.join(", ");
				if (draft) {
					if (reply.id === undefined) throw new MessagingError("Gmail did not confirm that the draft was saved.");
					return { destination: `a draft in your Gmail Drafts for ${recipients} (not sent)`, ids: [reply.id] };
				}
				if (reply.id === undefined || reply.labelIds?.includes("SENT") !== true) {
					throw new MessagingError(
						"Gmail did not confirm that the message was sent: it is not confirmed as sent, check your Sent mailbox.",
					);
				}
				return { destination: recipients, ids: [reply.id] };
			},
		};
	},
};
