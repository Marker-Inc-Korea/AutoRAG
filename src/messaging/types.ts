/** What the model hands a channel. `to` and `subject` apply only to channels that address a recipient. */
export interface OutboundMessage {
	readonly text: string;
	readonly subject?: string;
	readonly to?: readonly string[];
}

/** Proof a channel accepted the message: where it went and the provider's own ids for it. */
export interface SendReceipt {
	readonly destination: string;
	readonly ids: readonly string[];
}

/**
 * One configured way out. `fixed` channels deliver to a destination written in the user's config (a chat, a
 * channel, a webhook), so the model picks only the channel. `recipient` channels (email) take the destination
 * from the call, which is why every send is approved by the user.
 */
/** Where a channel sends, as data: one variant per built-in kind that has a person-facing place. */
export type SendDestination = { readonly kind: "gmail"; readonly account: string; readonly mode: "send" | "draft" };

export interface OutboundChannel {
	readonly id: string;
	readonly kind: string;
	readonly addressing: "fixed" | "recipient";
	/** One line for the model and the approval dialog: kind and destination, never a secret. */
	describe(): string;
	/**
	 * One line for the person in the approval card: where this goes and from whom ("Gmail, from
	 * you@gmail.com"). No usage notes for the model: `describe()` is the model's text and may say how to call the channel.
	 * Absent: the card falls back to `describe()`.
	 */
	whereTo?(): string;
	/** Where this goes as data, so a host can say it in the person's own language; `whereTo()` is the English line. */
	where?(): SendDestination;
	send(message: OutboundMessage, signal?: AbortSignal): Promise<SendReceipt>;
}

/** A send failed; the message is safe to show the model and the user (secrets scrubbed). */
export class MessagingError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "MessagingError";
	}
}

/** The `messaging` config section is invalid. */
export class MessagingConfigError extends MessagingError {
	constructor(message: string) {
		super(message);
		this.name = "MessagingConfigError";
	}
}

/** Where a login's secrets live (the OS keychain in the real app, memory in tests): one value per (service, account). */
export interface SecretStore {
	get(service: string, account: string): Promise<string | undefined>;
	set(service: string, account: string, value: string): Promise<void>;
	delete(service: string, account: string): Promise<void>;
}

/** What a channel needs from the host: the environment its secrets are named in, the HTTP client, and its logins. */
export interface ChannelRuntime {
	readonly env: Readonly<Record<string, string | undefined>>;
	readonly fetch: typeof fetch;
	/** Where logins made with `autorag connect` are kept; absent means the OS keychain. */
	readonly secrets?: SecretStore;
	/** The clock in milliseconds; absent means `Date.now`. Tests replace it. */
	readonly now?: () => number;
}
