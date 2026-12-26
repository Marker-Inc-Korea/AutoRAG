import { readdirSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

type EgressClass =
	| "masked"
	| "masked-upstream"
	| "model-authored"
	| "inbound"
	| "local-service"
	| "no-corpus-text"
	| "user-approved"
	| "relay-policy"
	| "unmasked-by-design";

const EGRESS_CALL =
	/(?<![.\w])fetch\(|fetchImpl\(|fetchFn\(|\.fetch\(|completeSimple\(|streamSimple\(|(?<![.\w])complete\(|\.rerank\(|new WebSocket\(/u;
const MASK_CALL = /\bredact\(|\bredactValue\(|\bredactMessages\(|\bwithSecretRedaction\(/u;

const EGRESS_MAP: Readonly<Record<string, EgressClass>> = {
	"agent/agent.ts": "user-approved",
	"agent/image-generation-tool.ts": "model-authored",
	"agent/query-decomposition.ts": "masked",
	"agent/sllm-decision.ts": "masked-upstream",
	"cli/commands/health.ts": "no-corpus-text",
	"cli/update-check.ts": "no-corpus-text",
	"cloud/context-overflow.ts": "masked-upstream",
	"convert/installer.ts": "no-corpus-text",
	"datasource/connector-skill.ts": "inbound",
	"datasource/connector.ts": "inbound",
	"datasource/http.ts": "inbound",
	"datasource/skills/apple-notes/connector.ts": "inbound",
	"datasource/skills/github-gist/connector.ts": "inbound",
	"datasource/skills/github/connector.ts": "inbound",
	"datasource/skills/nogon/client.ts": "local-service",
	"datasource/skills/rss/connector.ts": "inbound",
	"dupey/version-diff.ts": "masked",
	"embedding/daemon.ts": "local-service",
	"embedding/http-embedder.ts": "masked",
	"embedding/managed.ts": "no-corpus-text",
	"mcp/http.ts": "no-corpus-text",
	"messaging/channels/gmail.ts": "user-approved",
	"messaging/gmail/login.ts": "no-corpus-text",
	"messaging/gmail/oauth.ts": "no-corpus-text",
	"messaging/support.ts": "user-approved",
	"parser/remote-ocr.ts": "unmasked-by-design",
	"parser/visual-extractor.ts": "masked",
	"profiles/agent-factory.ts": "masked-upstream",
	"providers/image-catalog.ts": "no-corpus-text",
	"providers/upstage.ts": "no-corpus-text",
	"relay/outbound-gateway.ts": "relay-policy",
	"relay/runtime.ts": "no-corpus-text",
	"retrieval/rerank.ts": "masked",
	"web/fetch/convert.ts": "model-authored",
	"web/fetch/html-renderer.ts": "model-authored",
	"web/fetch/page-loader.ts": "model-authored",
	"web/search/browser-page.ts": "model-authored",
	"web/search/providers/anthropic.ts": "model-authored",
	"web/search/providers/gemini.ts": "model-authored",
	"web/search/providers/parallel.ts": "model-authored",
	"web/search/providers/perplexity.ts": "model-authored",
	"web/search/providers/responses-api.ts": "model-authored",
};

const MASKED_CALL_COUNTS: Readonly<Record<string, number>> = {
	"agent/query-decomposition.ts": 2,
	"dupey/version-diff.ts": 2,
	"embedding/http-embedder.ts": 1,
	"parser/visual-extractor.ts": 2,
	"retrieval/rerank.ts": 3,
};

const SRC = new URL("../../src/", import.meta.url);

function sourceFiles(): string[] {
	return (readdirSync(SRC, { recursive: true }) as string[])
		.map((path) => path.replaceAll("\\", "/"))
		.filter((path) => path.endsWith(".ts") && !path.endsWith(".d.ts"))
		.sort();
}

function read(path: string): string {
	return readFileSync(new URL(path, SRC), "utf-8");
}

describe("egress map", () => {
	const egressFiles = sourceFiles().filter((path) => EGRESS_CALL.test(read(path)));

	it("classifies every source file that calls a network or model API", () => {
		expect(egressFiles.filter((path) => !(path in EGRESS_MAP))).toEqual([]);
	});

	it("has no entry for a file that no longer calls out", () => {
		expect(Object.keys(EGRESS_MAP).filter((path) => !egressFiles.includes(path))).toEqual([]);
	});

	it("finds a masking call in every file classified as masked", () => {
		const masked = Object.keys(EGRESS_MAP).filter((path) => EGRESS_MAP[path] === "masked");
		expect(masked.filter((path) => !MASK_CALL.test(read(path)))).toEqual([]);
	});

	it("pins how many outbound calls each masked file makes, so a new call in a reviewed file is looked at again", () => {
		const counts = Object.fromEntries(
			Object.keys(MASKED_CALL_COUNTS).map((path) => [
				path,
				read(path).match(new RegExp(EGRESS_CALL, "gu"))?.length ?? 0,
			]),
		);
		expect(counts).toEqual(MASKED_CALL_COUNTS);
		expect(Object.keys(MASKED_CALL_COUNTS).sort()).toEqual(
			Object.keys(EGRESS_MAP)
				.filter((path) => EGRESS_MAP[path] === "masked")
				.sort(),
		);
	});
});
