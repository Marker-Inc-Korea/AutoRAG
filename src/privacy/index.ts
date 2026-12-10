export { redactMessages, redactValue, withSecretRedaction } from "./apply.ts";
export {
	configureSecretRedaction,
	DEFAULT_REDACT_SECRETS,
	DEFAULT_REDACT_SECRETS_MCP,
	describeRedactionFindings,
	type RedactionFindings,
	type RedactionResult,
	redactSecrets,
	redactSecretsWithReport,
	type SecretRedactionSettings,
	type SecretRedactionSurface,
	secretRedactionEnabled,
	setSecretRedactionSurface,
} from "./redact.ts";
