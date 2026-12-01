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
export interface OutboundChannel {
	readonly id: string;
	readonly kind: string;
	readonly addressing: "fixed" | "recipient";
	/** One line for the model and the approval dialog: kind and destination, never a secret. */
	describe(): string;
	/**
	 * One line for the person in the approval card: where this goes and from whom ("your own mailbox, Himalaya account
	 * gmail"). No usage notes for the model: `describe()` is the model's text and may say how to call the channel.
	 * Absent: the card falls back to `describe()`.
	 */
	whereTo?(): string;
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

/** The result of running a program: what {@link ChannelRuntime.exec} hands back. */
export interface ExecResult {
	readonly ok: boolean;
	readonly stdout: string;
	readonly stderr: string;
	readonly code: number | null;
	readonly timedOut?: boolean;
}

/** Where a login's secrets live (the OS keychain in the real app, memory in tests): one value per (service, account). */
export interface SecretStore {
	get(service: string, account: string): Promise<string | undefined>;
	set(service: string, account: string, value: string): Promise<void>;
	delete(service: string, account: string): Promise<void>;
}

/** What a channel needs from the host: the environment its secrets are named in, the HTTP client, and a way to run a program. */
export interface ChannelRuntime {
	readonly env: Readonly<Record<string, string | undefined>>;
	readonly fetch: typeof fetch;
	/** Where logins made with `autorag connect` are kept; absent means the OS keychain. */
	readonly secrets?: SecretStore;
	/** The clock in milliseconds; absent means `Date.now`. Tests replace it. */
	readonly now?: () => number;
	/**
	 * Runs a program with no shell (`args` are argv, never parsed). Channels that drive a CLI (Himalaya) use it;
	 * absent means the real process runner. Tests replace it.
	 */
	readonly exec?: (
		command: string,
		args: readonly string[],
		options: { readonly timeoutMs?: number; readonly signal?: AbortSignal },
	) => Promise<ExecResult>;
}
