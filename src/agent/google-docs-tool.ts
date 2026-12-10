import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import { Type } from "typebox";
import { EVIDENCE_CONTENT_CHARS } from "../retrieval/evidence-id.ts";
import type { EvidenceLedger } from "./evidence-ledger.ts";
import { type GoogleDocReadResult, normalizeGoogleDocUrl, readGoogleDoc } from "./google-docs-reader.ts";

export const READ_GOOGLE_DOC_TOOL_NAME = "read_google_doc";

type ReadFailure = Extract<GoogleDocReadResult, { ok: false }>["reason"] | "offset-out-of-range";
type GoogleDocsToolDetails =
	| { readonly ok: true; readonly url: string; readonly evidenceId: string; readonly nextOffset?: number }
	| { readonly ok: false; readonly reason: ReadFailure; readonly url?: string };

const schema = Type.Object(
	{
		url: Type.String({ description: "The Google Docs edit link in a search result or the user's question." }),
		offset: Type.Optional(
			Type.Integer({
				minimum: 0,
				description: "Start at this UTF-16 offset. Use nextOffset from the previous result to continue.",
			}),
		),
	},
	{ additionalProperties: false },
);

function failed(reason: ReadFailure, url?: string): AgentToolResult<GoogleDocsToolDetails> {
	return {
		content: [{ type: "text", text: `Google Docs read failed (${reason}).` }],
		details: { ok: false, reason, ...(url === undefined ? {} : { url }) },
	};
}

export function createGoogleDocsReadTool(
	ledger: EvidenceLedger,
	fetchImpl?: typeof fetch,
): AgentTool<typeof schema, GoogleDocsToolDetails> {
	return {
		name: READ_GOOGLE_DOC_TOOL_NAME,
		label: "Read Google Doc",
		description:
			"Read a Google Docs edit link that is viewable without signing in and allows text export. Follow document links found in mail or chat search results when the answer needs the original text. Cite the returned [eN]. A forbidden link needs access from its owner.",
		parameters: schema,
		async execute(_toolCallId, { url, offset = 0 }, signal) {
			const canonical = normalizeGoogleDocUrl(url);
			if (canonical === undefined) return failed("invalid-url");
			if (signal?.aborted) return failed("aborted", canonical);
			if (!Number.isSafeInteger(offset) || offset < 0) return failed("offset-out-of-range", canonical);

			const doc = await readGoogleDoc(canonical, {
				...(signal === undefined ? {} : { signal }),
				...(fetchImpl === undefined ? {} : { fetchImpl }),
			});
			if (!doc.ok) return failed(doc.reason, canonical);
			if (signal?.aborted) return failed("aborted", canonical);
			if (offset >= doc.text.length || /^[\uDC00-\uDFFF]/u.test(doc.text.slice(offset, offset + 1))) {
				return failed("offset-out-of-range", canonical);
			}

			const excerpt = doc.text.slice(offset, offset + EVIDENCE_CONTENT_CHARS).replace(/[\uD800-\uDBFF]$/u, "");
			const next = offset + excerpt.length;
			const more = next < doc.text.length;
			const evidenceId = ledger.register({ method: READ_GOOGLE_DOC_TOOL_NAME, source: doc.url, content: excerpt });
			const continuation = more
				? `\n\nMore text is available. Read the same URL with offset=${next} to continue.`
				: "";
			return {
				content: [{ type: "text", text: `[${evidenceId}] ${doc.url}\n${excerpt}${continuation}` }],
				details: { ok: true, url: doc.url, evidenceId, ...(more ? { nextOffset: next } : {}) },
			};
		},
	};
}
