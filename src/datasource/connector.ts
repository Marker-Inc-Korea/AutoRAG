import { createHash } from "node:crypto";
import type { DatasourceDiagnosticCode } from "./types.ts";

export type ConnectorFailureReason =
	"not-configured" | "auth" | "permission" | "rate-limited" | "unavailable" | "api-error" | "invalid-data" | "empty";

export interface ConnectorDocument {
	readonly docId: string;
	readonly hierarchy?: readonly string[];
	readonly title?: string;
	readonly content: string;
	readonly publishedAt?: number;
	readonly noSplit?: boolean;
	readonly metadata?: Readonly<Record<string, unknown>>;
}

export interface ConnectorFetchOk {
	readonly ok: true;
	readonly documents: readonly ConnectorDocument[];
	readonly changed?: boolean;
	readonly deletedDocIds?: readonly string[];
	readonly warnings?: readonly string[];
}

export interface ConnectorFetchFail {
	readonly ok: false;
	readonly reason: ConnectorFailureReason;
	readonly message?: string;
}

export type ConnectorFetchResult = ConnectorFetchOk | ConnectorFetchFail;

export interface DatasourceConnector {
	fetch(signal?: AbortSignal): Promise<ConnectorFetchResult>;
}

export function connectorFailureToDiagnosticCode(reason: ConnectorFailureReason): DatasourceDiagnosticCode {
	switch (reason) {
		case "auth":
			return "datasource-auth-error";
		case "permission":
			return "datasource-permission-denied";
		case "rate-limited":
			return "datasource-rate-limited";
		case "unavailable":
		case "not-configured":
			return "datasource-unavailable";
		case "empty":
			return "datasource-empty";
		case "api-error":
		case "invalid-data":
			return "datasource-index-failed";
	}
}

export function boundDiagnosticText(value: string): string {
	const trimmed = value.trim();
	return trimmed.length > 500 ? `${trimmed.slice(0, 500)}...` : trimmed;
}

export function sanitizeIdSegment(value: string): string {
	const normalized = value.replace(/[^\p{L}\p{N}._-]+/gu, "-");
	let start = 0;
	while (start < normalized.length && (normalized[start] === "-" || normalized[start] === ".")) start += 1;
	let end = normalized.length;
	while (end > start && (normalized[end - 1] === "-" || normalized[end - 1] === ".")) end -= 1;
	const cleaned = normalized.slice(start, end);
	if (cleaned === value && cleaned.length > 0 && cleaned.length <= 80) return cleaned;
	const hash = createHash("sha256").update(value).digest("hex").slice(0, 8);
	const stem = cleaned.slice(0, 60);
	return stem.length > 0 ? `${stem}-${hash}` : hash;
}
