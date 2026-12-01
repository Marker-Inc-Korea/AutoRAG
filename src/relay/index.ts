export { RelayClient, type RelayClientOptions } from "./client.ts";
export {
	type AckTranscript,
	ackTranscript,
	type CipherFrame,
	createSession,
	type DeriveSessionKeysInput,
	deriveSessionKeys,
	E2eeCryptoError,
	type E2eeCryptoErrorCode,
	E2eeSession,
	type E2eeSessionOptions,
	fingerprint,
	generateEphemeralKeyPair,
	generateIdentityKeyPair,
	type InitTranscript,
	initTranscript,
	type KeyPair,
	randomNonce,
	type SessionKeys,
	signTranscript,
	verifyTranscript,
} from "./crypto.ts";
export {
	createOutboundGateway,
	type GatewayAccessMode,
	type GatewayToken,
	type McpFetchHandler,
	type OutboundGatewayOptions,
} from "./outbound-gateway.ts";
export {
	type AsyncRedactOptions,
	type PiiLanguage,
	type RedactJsonResult,
	type RedactOptions,
	type RedactTextResult,
	redactJson,
	redactJsonAsync,
	redactText,
	redactTextAsync,
} from "./pii-redactor.ts";
export type {
	HttpTunnelHandler,
	RelayPeer,
	RpcRequestHandler,
	TunnelHttpRequest,
	TunnelHttpResponse,
	WebSocketLike,
} from "./protocol.ts";
export { type RelayConfig, resolveRelayConfig, startRelay } from "./runtime.ts";
export { buildRelayUrl, type RelayUrlOptions } from "./socket.ts";
