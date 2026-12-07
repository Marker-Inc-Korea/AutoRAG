export const DEFAULT_CONNECTOR_SYNC_TIMEOUT_MS = 3_600_000;

export function connectorSyncTimeoutHint(): string {
	return (
		"the connector.indexTimeoutMs budget cut this sync/index step short; the first " +
		"full sync/index of a large archive can take many minutes, and a timed-out step " +
		"does not commit its cursor, so the next refresh restarts from scratch. Raise " +
		"connector.indexTimeoutMs to let it finish."
	);
}
