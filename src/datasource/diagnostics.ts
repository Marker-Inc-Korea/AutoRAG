import type { RetrievalDiagnostic, RetrievalDiagnosticCode } from "../retrieval/types.ts";
import type { DatasourceDiagnostic, DatasourceDiagnosticCode } from "./types.ts";

export function mapDatasourceDiagnostic(ds: DatasourceDiagnostic): RetrievalDiagnostic {
	return {
		code: datasourceCodeToRetrieval(ds.code),
		severity: ds.severity,
		message: `[datasource:${ds.code}] ${ds.message}`,
		source: ds.source ?? (ds.instanceId ? `datasource:${ds.instanceId}` : "datasource"),
	};
}

export function mapDatasourceDiagnostics(diagnostics: readonly DatasourceDiagnostic[]): RetrievalDiagnostic[] {
	return diagnostics.map(mapDatasourceDiagnostic);
}

function datasourceCodeToRetrieval(code: DatasourceDiagnosticCode): RetrievalDiagnosticCode {
	switch (code) {
		case "datasource-unavailable":
		case "datasource-cli-error":
		case "datasource-empty":
		case "datasource-rate-limited":
		case "datasource-auth-error":
		case "datasource-embedding-egress-rejected":
		case "datasource-index-failed":
		case "datasource-index-partial":
		case "datasource-permission-denied":
		case "datasource-remote-embedding-rejected":
			return "retrieval-method-failed";
	}
}
