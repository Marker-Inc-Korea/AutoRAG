import { describe, expect, it } from "vitest";
import {
	compressGrepHits,
	compressRetrievalResults,
	formatDiscriminatingPathTags,
	type IBPackGrepInputHit,
	splitStructuredMicroBlocks,
} from "../../src/retrieval/ib-pack.ts";
import type { RetrievalResult } from "../../src/retrieval/types.ts";

describe("ib-pack", () => {
	it("formatDiscriminatingPathTags strips common prefix and opaque hashes", () => {
		const tags = formatDiscriminatingPathTags([
			"/workspace/corpus/confluence/eng-sre/dsid_9c8cb10d65324c03a8ededbd98c1b058__enterprise-tenant-cutover-go-live-runbook.txt",
			"/workspace/corpus/slack/eng-infra/dsid_1122334455667788aabbccddeeff0011__weekly-oncall-handoff-notes-2026.txt",
		]);
		const first = tags.get(
			"/workspace/corpus/confluence/eng-sre/dsid_9c8cb10d65324c03a8ededbd98c1b058__enterprise-tenant-cutover-go-live-runbook.txt",
		)!;
		expect(first).not.toContain("/workspace/corpus");
		expect(first).not.toContain("dsid_9c8cb10d65324c03a8ededbd98c1b058");
		expect(first.length).toBeLessThan(40);
	});

	it("splitStructuredMicroBlocks keeps contiguous bullet items together", () => {
		const text = "SLOs:\n- P95 latency > 2000ms\n- Sustained for 10 minutes\n\nUnrelated appendix paragraph here.";
		const blocks = splitStructuredMicroBlocks(text);
		expect(blocks[0]!.text).toContain("2000ms");
		expect(blocks[0]!.text).toContain("10 minutes");
	});

	it("compressGrepHits defeats starvation and pivots to answer span", () => {
		const hits: IBPackGrepInputHit[] = [];
		for (let i = 0; i < 120; i++) {
			hits.push({
				mirrorPath: `/tmp/noise_${i}.md`,
				sourcePath: `/corpus/logs/noise_${i}.txt`,
				lineNumber: 1,
				text: "enterprise telemetry heartbeat ok status green",
				isMatch: true,
			});
		}
		hits.push({
			mirrorPath: "/tmp/gold.md",
			sourcePath: "/corpus/runbooks/tenant-cutover-go-live-runbook.txt",
			lineNumber: 1,
			text: "# Enterprise Tenant Cutover Go-Live Runbook",
			isMatch: true,
		});
		const mirrorMap = new Map<string, string>([
			[
				"/tmp/gold.md",
				"# Enterprise Tenant Cutover Go-Live Runbook\n\nOverview of deployment.\n\n## Escalation\nEscalation is triggered if P95 latency exceeds 2000 ms for 10 minutes.\n",
			],
		]);
		const packed = compressGrepHits(hits, {
			pattern: "enterprise",
			query: "In the tenant cutover go-live runbook what P95 latency threshold triggers escalation?",
			options: { mode: "unified", metadataMode: "mdpt", grepBudgetTokens: 400 },
			readMirrorText: (p) => mirrorMap.get(p) ?? "enterprise telemetry heartbeat ok status green",
		});
		expect(packed.blocks.some((b) => b.sourcePath.includes("tenant-cutover-go-live-runbook"))).toBe(true);
		expect(packed.blocks.some((b) => b.snippet.includes("2000 ms"))).toBe(true);
		expect(packed.stats.compressionRatio).toBeGreaterThan(2);
	});

	it("compressRetrievalResults preserves top core and compresses multi-hop tail within budget", () => {
		const results: RetrievalResult[] = [];
		const ids: string[] = [];
		for (let i = 0; i < 20; i++) {
			ids.push(`e${i + 1}`);
			const filler = "Background industry commentary repeated across multiple filings and press releases. ".repeat(
				14,
			);
			const content =
				i === 0
					? `${filler} The Verge portrayed Sam Bankman-Fried as the trustworthy face of crypto.`
					: i === 12
						? `${filler} TechCrunch reported prosecution alleged fraud for personal gain.`
						: `${filler} Generic market summary paragraph number ${i}.`;
			results.push({
				id: `c${i}`,
				source: `/corpus/news/article_${i}.md`,
				content,
				score: 0.7 - i * 0.015,
				metadata: {},
			});
		}
		const packed = compressRetrievalResults(
			results,
			ids,
			"Who was portrayed as trustworthy by The Verge and alleged to have committed fraud according to TechCrunch?",
			{
				mode: "unified",
				metadataMode: "mdpt",
				retrievalBudgetTokens: 900,
				retrievalTriggerTokens: 500,
				scoreKneeRatio: 0.95,
			},
		);
		expect(packed.stats.compressionRatio).toBeGreaterThan(2);
		expect(packed.stats.coreCount).toBeGreaterThanOrEqual(1);
		expect(packed.items.some((it) => it.content.includes("The Verge"))).toBe(true);
		expect(packed.items.some((it) => it.content.includes("TechCrunch"))).toBe(true);
		expect(packed.stats.cpuMs).toBeLessThan(50);
	});

	it("compressRetrievalResults keeps lossless score-knee core and deduplicates near-identical core chunks", () => {
		const duplicateBody =
			"Section 6.03 defines Superior Proposal as a bona fide written Acquisition Proposal for a majority of Shares or consolidated assets, not solicited in breach, determined in good faith by the Board after consulting financial and legal advisors. ".repeat(
				3,
			);
		const results: RetrievalResult[] = [
			{ id: "c0", source: "/docs/merger.pdf", content: duplicateBody, score: 0.92, metadata: {} },
			{ id: "c1", source: "/docs/merger.pdf", content: duplicateBody, score: 0.89, metadata: {} },
			{
				id: "c2",
				source: "/docs/merger.pdf",
				content:
					"Section 6.03(a) defines Acquisition Proposal with a 20% equity or consolidated asset threshold for third-party offers. ".repeat(
						3,
					),
				score: 0.78,
				metadata: {},
			},
			...Array.from({ length: 12 }, (_, idx) => ({
				id: `t${idx}`,
				source: `/docs/noise_${idx}.pdf`,
				content:
					`General corporate filing boilerplate section ${idx} unrelated to merger proposal thresholds. `.repeat(
						6,
					),
				score: 0.12 - idx * 0.005,
				metadata: {},
			})),
		];
		const ids = results.map((_, i) => `e${i + 1}`);
		const packed = compressRetrievalResults(
			results,
			ids,
			"What defines Superior Proposal and Acquisition Proposal?",
			{
				mode: "unified",
				metadataMode: "mdpt",
				retrievalBudgetTokens: 1_200,
				retrievalTriggerTokens: 400,
				scoreKneeRatio: 0.45,
				emitStubs: false,
			},
		);
		expect(packed.stats.foldedDuplicates).toBeGreaterThanOrEqual(1);
		expect(packed.stats.coreCount).toBe(2);
		expect(packed.stats.stubCount).toBe(0);
		expect(packed.items.some((it) => it.content.includes("20% equity"))).toBe(true);
	});

	it("preserves prose-less direct multimodal hits regardless of lexical overlap", () => {
		const results: RetrievalResult[] = [
			...Array.from({ length: 8 }, (_, idx) => ({
				id: `p${idx}`,
				source: `/docs/guide_${idx}.pdf`,
				content:
					`Architecture travel guide paragraph ${idx} discussing European cities and historic landmarks. `.repeat(
						8,
					),
				score: 0.9 - idx * 0.05,
				metadata: {},
			})),
			{
				id: "img1",
				source: "/docs/Scenery/Florence Cathedral_1.jpeg",
				content: "Image: Florence Cathedral_1.jpeg",
				score: 0.15,
				metadata: { evidenceType: "direct-media" },
			},
		];
		const ids = results.map((_, i) => `e${i + 1}`);
		const packed = compressRetrievalResults(results, ids, "Which cathedral photos do I have?", {
			mode: "unified",
			metadataMode: "mdpt",
			retrievalBudgetTokens: 600,
			retrievalTriggerTokens: 300,
			scoreKneeRatio: 0.7,
		});
		expect(packed.items.some((it) => it.result.source.includes("Florence Cathedral_1.jpeg"))).toBe(true);
	});

	it("never folds distinct quarterly files in core and preserves all matched files in grep pivot", () => {
		const quarters = ["Q3-24", "Q4-24", "Q1-25", "Q2-25", "Q3-25"];
		const results: RetrievalResult[] = quarters.map((q, idx) => ({
			id: `q${idx}`,
			source: `/docs/Uber/Uber-${q}-Earnings.pdf`,
			content:
				`Uber ${q} Gross Bookings grew ${14 + idx}% YoY with Mobility ${13 + idx}% and Delivery ${15 + idx}% YoY. `.repeat(
					10,
				),
			score: 0.92 - idx * 0.03,
			metadata: {},
		}));
		const packed = compressRetrievalResults(
			results,
			results.map((_, i) => `e${i + 1}`),
			"Compare Uber Mobility and Delivery growth across Q3-24 to Q3-25",
			{
				mode: "unified",
				metadataMode: "mdpt",
				retrievalBudgetTokens: 2_600,
				retrievalTriggerTokens: 300,
				scoreKneeRatio: 0.45,
			},
		);
		expect(packed.stats.coreCount).toBe(5);
		for (const q of quarters) {
			expect(packed.items.some((it) => it.result.source.includes(q))).toBe(true);
		}

		const mirrorTexts = new Map<string, string>();
		const hits: IBPackGrepInputHit[] = [];
		for (const [qi, q] of quarters.entries()) {
			const m = `/mirror/uber-${q}.md`;
			const s = `Uber/Uber-${q}-Earnings.pdf`;
			const body = Array.from(
				{ length: 12 },
				(_, li) =>
					`Line ${li + 1}: Uber ${q} Consolidated Earnings Summary Gross Bookings grew ${14 + qi}% YoY across Mobility and Delivery.`,
			).join("\n");
			mirrorTexts.set(m, body);
			for (let li = 1; li <= 6; li++) {
				hits.push({
					mirrorPath: m,
					sourcePath: s,
					lineNumber: li,
					text: `Uber ${q} Consolidated Earnings Summary Gross Bookings grew ${14 + qi}% YoY.`,
					isMatch: true,
				});
			}
		}
		const grepPacked = compressGrepHits(hits, {
			pattern: "Gross Bookings",
			query: "Compare Uber Mobility and Delivery growth across quarters",
			options: { mode: "unified", metadataMode: "mdpt", grepBudgetTokens: 650, grepPivotDocs: 8 },
			readMirrorText: (mp) => mirrorTexts.get(mp),
		});
		expect(grepPacked.stats.selectedFiles).toBe(5);
	});
});
