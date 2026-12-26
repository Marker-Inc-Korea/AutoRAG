export { redactMessages, redactValue, withSecretRedaction } from "./apply.ts";
export * from "./pii/index.ts";
export {
	configureSecretRedaction,
	DEFAULT_REDACT_SECRETS,
	DEFAULT_REDACT_SECRETS_MCP,
	type RedactionFindings,
	type RedactionResult,
	redactSecrets,
	redactSecretsWithReport,
	type SecretRedactionSettings,
	type SecretRedactionSurface,
	secretRedactionEnabled,
	setSecretRedactionSurface,
} from "./redact.ts";
