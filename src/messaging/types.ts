export interface OutboundMessage {
	readonly text: string;
	readonly subject?: string;
	readonly to?: readonly string[];
}

export interface SendReceipt {
	readonly destination: string;
	readonly ids: readonly string[];
}

export type SendDestination = { readonly kind: "gmail"; readonly account: string; readonly mode: "send" | "draft" };

export interface OutboundChannel {
	readonly id: string;
	readonly kind: string;
	readonly addressing: "fixed" | "recipient";
	describe(): string;
	whereTo?(): string;
	where?(): SendDestination;
	send(message: OutboundMessage, signal?: AbortSignal): Promise<SendReceipt>;
}

export class MessagingError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "MessagingError";
	}
}

export class MessagingConfigError extends MessagingError {
	constructor(message: string) {
		super(message);
		this.name = "MessagingConfigError";
	}
}

export interface SecretStore {
	get(service: string, account: string): Promise<string | undefined>;
	set(service: string, account: string, value: string): Promise<void>;
	delete(service: string, account: string): Promise<void>;
}

export interface ChannelRuntime {
	readonly env: Readonly<Record<string, string | undefined>>;
	readonly fetch: typeof fetch;
	readonly secrets?: SecretStore;
	readonly now?: () => number;
}
