import { createHash } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { EvidenceLedger, highestOrdinal, parseLedgerEntries } from "../../src/agent/evidence-ledger.ts";
import { normalizeSessionEvidenceRef } from "../../src/memory/memory.ts";
import type { RetrievalResult } from "../../src/retrieval/types.ts";

let root: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-ledger-"));
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

function result(source: string, content: string, metadata: Record<string, unknown> = {}): RetrievalResult {
	return { id: `r:${source}`, source, content, score: 1, metadata };
}

const allowLocal = { allowLocalFiles: true };
const denyLocal = { allowLocalFiles: false };

describe("EvidenceLedger", () => {
	it("hands out short sequential ids and reuses the id for the same chunk", () => {
		const ledger = new EvidenceLedger();
		const first = ledger.registerResult("search_all_documents", result("/a.txt", "alpha"));
		const second = ledger.registerResult("search_all_documents", result("/b.txt", "beta"));
		const again = ledger.registerResult("semantic_search_local_docs", result("/a.txt", "alpha"));

		expect(first).toBe("e1");
		expect(second).toBe("e2");
		expect(again).toBe("e1");
	});

	it("reports each tool's ranked result list, with the query it answered, to the observer", () => {
		const ledger = new EvidenceLedger();
		const seen: { tool: string; query: string; sources: string[] }[] = [];
		ledger.observeResults((tool, query, results) =>
			seen.push({ tool, query, sources: results.map((entry) => entry.source) }),
		);
		const ids = ledger.registerResults("search_all_documents", "budget", [
			result("/a.txt", "alpha"),
			result("/b.txt", "beta"),
		]);
		ledger.observeResults(undefined);
		ledger.registerResults("search_all_documents", "later", [result("/c.txt", "gamma")]);

		expect(ids).toEqual(["e1", "e2"]);
		expect(seen).toEqual([{ tool: "search_all_documents", query: "budget", sources: ["/a.txt", "/b.txt"] }]);
	});

	it("resolves ids (bare or bracketed) to harness-held evidence, never model text", () => {
		const ledger = new EvidenceLedger();
		const id = ledger.registerResult(
			"search_all_documents",
			result("/docs/a.txt", "the real chunk", { method: "bm25" }),
		);

		const [bare] = ledger.lookup(id, allowLocal);
		const [bracketed] = ledger.lookup(`[${id}]`, allowLocal);

		expect(bare).toMatchObject({ method: "bm25", source: "/docs/a.txt", content: "the real chunk" });
		expect(bracketed).toEqual(bare);
	});

	it("accumulates every method that surfaced a chunk into retrieverMix", () => {
		const ledger = new EvidenceLedger();
		const id = ledger.registerResult("tool", result("/a.txt", "same", { method: "bm25" }));
		ledger.registerResult("tool", result("/a.txt", "same", { method: "minsync" }));

		const [ref] = ledger.lookup(id, allowLocal);

		expect(ref?.method).toBe("bm25");
		expect(ref?.retrieverMix).toEqual(["bm25", "minsync"]);
	});

	it("falls back to the tool name when a result carries no method", () => {
		const ledger = new EvidenceLedger();
		const id = ledger.registerResult("search_all_documents", result("/a.txt", "x"));
		expect(ledger.lookup(id, allowLocal)[0]?.method).toBe("search_all_documents");
	});

	it("resolves the exact source string of observed evidence (web urls, paths)", () => {
		const ledger = new EvidenceLedger();
		ledger.register({ method: "web_search", source: "https://example.com/x", content: "Title — snippet" });

		const [ref] = ledger.lookup("https://example.com/x", allowLocal);

		expect(ref).toMatchObject({ method: "web_search", source: "https://example.com/x", content: "Title — snippet" });
	});

	it("returns every recorded chunk of a source when the source string is cited", () => {
		const ledger = new EvidenceLedger();
		ledger.register({ method: "tool", source: "/a.txt", content: "one" });
		ledger.register({ method: "tool", source: "/a.txt", content: "two" });

		const refs = ledger.lookup("/a.txt", allowLocal);

		expect(refs.map((ref) => ref.content)).toEqual(["one", "two"]);
	});

	it("resolves a cited path whose Unicode normalization differs from the recorded source, keeping the recorded form", () => {
		const nfcPath = "/docs/한글_이력서.pdf";
		const nfdPath = nfcPath.normalize("NFD");
		const ledger = new EvidenceLedger();
		ledger.register({ method: "minsync", source: nfdPath, content: "decomposed chunk" });
		ledger.register({ method: "minsync", source: "/docs/보고서.pdf", content: "composed chunk" });

		const fromNfc = ledger.lookup(`[${nfcPath}]`, denyLocal);
		const fromNfd = ledger.lookup("/docs/보고서.pdf".normalize("NFD"), denyLocal);

		expect(fromNfc).toHaveLength(1);
		expect(fromNfc[0]).toMatchObject({ method: "minsync", source: nfdPath, content: "decomposed chunk" });
		expect(fromNfd).toHaveLength(1);
		expect(fromNfd[0]).toMatchObject({ method: "minsync", source: "/docs/보고서.pdf", content: "composed chunk" });
	});

	it("returns no match for an id the run never issued, so the caller drops it", () => {
		const ledger = new EvidenceLedger();
		ledger.registerResult("tool", result("/a.txt", "x"));

		expect(ledger.lookup("e99", allowLocal)).toEqual([]);
	});

	it("returns no match for a hallucinated path that is not a real file", () => {
		const ledger = new EvidenceLedger();
		expect(ledger.lookup("/docs/invented.txt", allowLocal)).toEqual([]);
	});

	it("returns no match for a datasource virtual id that was never retrieved", () => {
		const ledger = new EvidenceLedger();
		expect(ledger.lookup("/kakao/acct-1/room", allowLocal)).toEqual([]);
	});

	it("accepts a real local file the model opened itself, taking the content from the file", () => {
		const ledger = new EvidenceLedger();
		const file = join(root, "read-with-bash.txt");
		writeFileSync(file, "file contents");

		const [ref] = ledger.lookup(file, allowLocal);

		expect(ref).toMatchObject({ method: "bash", source: file, content: "file contents" });
	});

	it("falls back to the path for a local file that is not readable text", () => {
		const ledger = new EvidenceLedger();
		const file = join(root, "binary.bin");
		writeFileSync(file, Buffer.from([0x00, 0x01, 0x02, 0xff]));

		const [ref] = ledger.lookup(file, allowLocal);

		expect(ref).toMatchObject({ method: "bash", source: file, content: file });
	});

	it("refuses unobserved local files when the session forbids them", () => {
		const ledger = new EvidenceLedger();
		const file = join(root, "secret.txt");
		writeFileSync(file, "contents");

		expect(ledger.lookup(file, denyLocal)).toEqual([]);
	});

	it("never resolves a directory as evidence", () => {
		const ledger = new EvidenceLedger();
		expect(ledger.lookup(root, allowLocal)).toEqual([]);
	});

	it("forgets everything on clear and never reissues an id, so a stale id cannot alias new evidence", () => {
		const ledger = new EvidenceLedger();
		ledger.registerResult("tool", result("/a.txt", "x"));
		ledger.clear();

		expect(ledger.lookup("e1", allowLocal)).toEqual([]);
		const next = ledger.registerResult("tool", result("/z.txt", "z"));
		expect(next).toBe("e2");
		expect(ledger.lookup("e1", allowLocal)).toEqual([]);
	});

	it("restores persisted evidence under its original ids and keeps counting past them", () => {
		const before = new EvidenceLedger();
		before.registerResult("tool", result("/a.txt", "alpha"));
		before.registerResult("tool", result("/b.txt", "beta"));
		const saved = parseLedgerEntries(JSON.parse(JSON.stringify({ entries: before.takeUnsaved() })));

		const after = new EvidenceLedger();
		after.restore(saved);

		expect(after.lookup("e2", allowLocal)[0]).toMatchObject({ source: "/b.txt", content: "beta" });
		expect(after.registerResult("tool", result("/a.txt", "alpha"))).toBe("e1");
		expect(after.registerResult("tool", result("/c.txt", "gamma"))).toBe("e3");
	});

	it("never reissues an id issued on another branch of the conversation", () => {
		const ledger = new EvidenceLedger();
		ledger.restore([], 7);

		expect(ledger.registerResult("tool", result("/a.txt", "alpha"))).toBe("e8");
		expect(ledger.lookup("e3", allowLocal)).toEqual([]);
	});

	it("hands out only what changed since the last save, including a new retriever on a known chunk", () => {
		const ledger = new EvidenceLedger();
		ledger.registerResult("tool", result("/a.txt", "alpha", { method: "bm25" }));
		expect(ledger.takeUnsaved().map((entry) => entry.id)).toEqual(["e1"]);
		expect(ledger.takeUnsaved()).toEqual([]);

		ledger.registerResult("tool", result("/a.txt", "alpha", { method: "bm25" }));
		expect(ledger.takeUnsaved()).toEqual([]);
		ledger.registerResult("tool", result("/a.txt", "alpha", { method: "minsync" }));
		const [changed] = ledger.takeUnsaved();
		expect(changed).toMatchObject({ id: "e1", retrieverMix: ["bm25", "minsync"] });
	});

	it("skips persisted entries that are malformed instead of mis-resolving them", () => {
		const good = new EvidenceLedger();
		good.registerResult("tool", result("/a.txt", "alpha"));
		const [entry] = good.takeUnsaved();

		const parsed = parseLedgerEntries({ entries: [entry, { ...entry, id: "e0" }, { id: "e9" }, null, "e2"] });

		expect(parsed).toEqual([entry]);
		expect(highestOrdinal(parsed)).toBe(1);
		expect(parseLedgerEntries("nonsense")).toEqual([]);
	});

	it("keeps the stable evidence id independent of what the model writes", () => {
		const ledger = new EvidenceLedger();
		const id = ledger.registerResult("tool", result("/a.txt", "the exact chunk text"));
		const [ref] = ledger.lookup(id, allowLocal);
		const again = new EvidenceLedger();
		const sameId = again.registerResult("tool", result("/a.txt", "the exact chunk text"));
		const [sameRef] = again.lookup(sameId, allowLocal);

		expect(ref).toBeDefined();
		expect(normalizeSessionEvidenceRef(ref as never).stableEvidenceId).toBe(
			normalizeSessionEvidenceRef(sameRef as never).stableEvidenceId,
		);
		expect(ref?.content).toBe("the exact chunk text");
	});

	it("caps stored content so one huge chunk cannot bloat the run", () => {
		const ledger = new EvidenceLedger();
		const id = ledger.registerResult("tool", result("/big.txt", "x".repeat(50_000)));
		expect((ledger.lookup(id, allowLocal)[0]?.content ?? "").length).toBeLessThanOrEqual(2_000);
	});

	it("keeps same-source chunks with identical stored prefixes distinct", () => {
		const ledger = new EvidenceLedger();
		const shared = "a".repeat(2_000);
		const first = ledger.registerResult("tool", result("/a.txt", `${shared} tail one`, { chunkIndex: 0 }));
		const second = ledger.registerResult("tool", result("/a.txt", `${shared} tail two`, { chunkIndex: 1 }));

		expect(first).not.toBe(second);
		expect(ledger.lookup(first, allowLocal)[0]?.chunkIndex).toBe(0);
		expect(ledger.lookup(second, allowLocal)[0]?.chunkIndex).toBe(1);
	});

	it("carries chunk-level metadata the backend provided", () => {
		const ledger = new EvidenceLedger();
		const id = ledger.registerResult(
			"tool",
			result("/a.pdf", "x", {
				chunkIndex: 7,
				lineNumber: 12,
				parserType: "kordoc",
				documentType: "pdf",
				documentArea: "body",
				evidenceType: "quote",
				lineEnd: 14,
				section: "제5조(회원의 의무)",
			}),
		);
		expect(ledger.lookup(id, allowLocal)[0]).toMatchObject({
			chunkIndex: 7,
			lineNumber: 12,
			parserType: "kordoc",
			documentType: "pdf",
			documentArea: "body",
			evidenceType: "quote",
			lineEnd: 14,
			section: "제5조(회원의 의무)",
		});
		expect(ledger.lookup(id, allowLocal)[0]).not.toHaveProperty("evidenceLocation");
	});

	it("records the local source version and SHA-256 and keeps it across persistence", () => {
		const file = join(root, "doc.txt");
		writeFileSync(file, "alpha");
		const ledger = new EvidenceLedger();
		const id = ledger.registerResult("tool", result(file, "alpha"));
		const [entry] = ledger.takeUnsaved();

		expect(entry?.sourceVersion).toMatchObject({
			kind: "local-file",
			sha256: createHash("sha256").update("alpha").digest("hex"),
		});
		const parsed = parseLedgerEntries({ entries: [entry] });
		expect(parsed).toEqual([entry]);

		const restored = new EvidenceLedger();
		restored.restore(parsed);
		const [ref] = restored.lookup(id, allowLocal);
		expect(ref?.sourceVersion).toEqual(entry?.sourceVersion);
		expect(restored.reusedSourceKeys().has(file.normalize("NFC"))).toBe(true);
	});

	it("captures the version of a local file cited directly by path", () => {
		const file = join(root, "direct.txt");
		writeFileSync(file, "direct");
		const ledger = new EvidenceLedger();

		const [ref] = ledger.lookup(file, allowLocal);

		expect(ref?.sourceVersion).toMatchObject({
			kind: "local-file",
			sha256: createHash("sha256").update("direct").digest("hex"),
		});
	});

	it("marks earlier entries as reused and clears the mark when a new run collects the chunk again", () => {
		const ledger = new EvidenceLedger();
		const sourceKey = "/a.txt".normalize("NFC");
		ledger.registerResult("tool", result("/a.txt", "alpha"));

		expect(ledger.reusedSourceKeys().has(sourceKey)).toBe(false);
		ledger.beginRun();
		expect(ledger.reusedSourceKeys().has(sourceKey)).toBe(true);
		ledger.registerResult("tool", result("/a.txt", "alpha"));
		expect(ledger.reusedSourceKeys().has(sourceKey)).toBe(false);
	});

	it("keeps a versioned local entry marked reused when re-collection finds its source gone", () => {
		const file = join(root, "gone.txt");
		writeFileSync(file, "gone soon");
		const ledger = new EvidenceLedger();
		const id = ledger.registerResult("tool", result(file, "gone soon"));
		ledger.takeUnsaved();
		ledger.beginRun();
		rmSync(file);

		const same = ledger.registerResult("tool", result(file, "gone soon"));

		expect(same).toBe(id);
		expect(ledger.reusedSourceKeys().has(file.normalize("NFC"))).toBe(true);
		expect(ledger.lookup(id, allowLocal)[0]?.sourceVersion).toBeDefined();
	});

	it("gives one chunk one id when it is recorded under both Unicode normalization forms of its path", () => {
		const ledger = new EvidenceLedger();
		const nfd = "/docs/한글_이력서.pdf".normalize("NFD");
		const first = ledger.register({ method: "minsync", source: nfd, content: "same chunk" });
		const second = ledger.register({
			method: "read_parsed_file",
			source: nfd.normalize("NFC"),
			content: "same chunk",
		});

		expect(second).toBe(first);
		expect(ledger.lookup(first, denyLocal)[0]?.retrieverMix).toEqual(["minsync", "read_parsed_file"]);
	});
});
