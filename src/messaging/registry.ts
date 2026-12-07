import { type ChannelRuntime, MessagingConfigError, MessagingError, type OutboundChannel } from "./types.ts";

export interface ChannelConfig {
	readonly kind: string;
}

export interface MessagingConfig {
	readonly channels: Readonly<Record<string, ChannelConfig>>;
}

export interface ChannelKind<C extends ChannelConfig = ChannelConfig> {
	readonly kind: C["kind"];
	validate(raw: Record<string, unknown>, path: string): C;
	create(id: string, config: C, runtime: ChannelRuntime): OutboundChannel;
}

const kinds = new Map<string, ChannelKind>();

export function registerChannelKind<C extends ChannelConfig>(definition: ChannelKind<C>): void {
	if (kinds.has(definition.kind)) throw new Error(`Channel kind "${definition.kind}" is already registered`);
	kinds.set(definition.kind, definition as unknown as ChannelKind);
}

export function unregisterChannelKind(kind: string): void {
	kinds.delete(kind);
}

export function channelKinds(): string[] {
	return [...kinds.keys()];
}

const CHANNEL_ID = /^[A-Za-z0-9_-]{1,40}$/;

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function normalizeMessagingConfig(raw: unknown): MessagingConfig {
	if (raw === undefined) return { channels: {} };
	if (!isRecord(raw)) throw new MessagingConfigError("Config field 'messaging' must be an object");
	for (const key of Object.keys(raw)) {
		if (key !== "channels") throw new MessagingConfigError(`messaging.${key} is not a recognized field`);
	}
	if (raw.channels === undefined) return { channels: {} };
	if (!isRecord(raw.channels)) throw new MessagingConfigError("messaging.channels must be an object");
	const channels: Record<string, ChannelConfig> = {};
	for (const [id, entry] of Object.entries(raw.channels)) {
		const path = `messaging.channels.${id}`;
		if (!CHANNEL_ID.test(id)) {
			throw new MessagingConfigError(`${path}: a channel id is 1-40 letters, digits, "_" or "-"`);
		}
		if (!isRecord(entry)) throw new MessagingConfigError(`${path} must be an object`);
		const kind = entry.kind;
		if (typeof kind !== "string")
			throw new MessagingConfigError(`${path}.kind must name a channel kind: ${channelKinds().join(", ")}`);
		const definition = kinds.get(kind);
		if (definition === undefined) {
			throw new MessagingConfigError(
				`${path}.kind "${kind}" is not a channel kind; use one of: ${channelKinds().join(", ")}`,
			);
		}
		channels[id] = definition.validate(entry, path);
	}
	return { channels };
}

export function createChannels(config: MessagingConfig, runtime: ChannelRuntime): Map<string, OutboundChannel> {
	const out = new Map<string, OutboundChannel>();
	for (const [id, channelConfig] of Object.entries(config.channels)) {
		const definition = kinds.get(channelConfig.kind);
		if (definition === undefined) {
			throw new MessagingError(`Channel "${id}" uses kind "${channelConfig.kind}", which is not registered.`);
		}
		out.set(id, definition.create(id, channelConfig, runtime));
	}
	return out;
}
