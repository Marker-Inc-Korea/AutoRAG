import { Value } from "typebox/value";
import { describe, expect, it } from "vitest";
import { reportSchema } from "../../src/agent/results.ts";
import * as publicApi from "../../src/index.ts";

describe("public AutoRAG-lite facade", () => {
	it("exports a loop-free factory for headless retrieval", () => {
		const factory = "createAutoRAGLite" in publicApi ? publicApi.createAutoRAGLite : undefined;
		expect(typeof factory).toBe("function");
	});
});

describe("reportSchema", () => {
	function validReport() {
		return {
			answer: "answer [1]",
			results: [
				{
					number: 1,
					title: "Result one",
					summary: "summary one",
					evidence: [{ excerpt: "snippet", lineNumber: 12 }],
					confidence: 0.9,
				},
			],
			mapping: [
				{
					number: 1,
					source: "/data/one.txt",
					method: "bm25",
					content: "snippet text",
					evidenceRefs: [{ method: "bm25", source: "/data/one.txt", content: "snippet text", chunkIndex: 3 }],
				},
			],
		};
	}

	it("accepts a well-formed report with an explicit number -> source mapping", () => {
		expect(Value.Check(reportSchema, validReport())).toBe(true);
	});

	it("accepts a report whose mapping entry omits the optional evidenceRefs and warnings", () => {
		const report = validReport();
		const { evidenceRefs: _evidenceRefs, ...mapping } = report.mapping[0] as Record<string, unknown>;
		expect(Value.Check(reportSchema, { ...report, mapping: [mapping] })).toBe(true);
	});

	it("requires answer, results, and mapping", () => {
		const report = validReport() as Record<string, unknown>;
		for (const key of ["answer", "results", "mapping"]) {
			const { [key]: _omitted, ...rest } = report;
			expect(Value.Check(reportSchema, rest)).toBe(false);
		}
	});

	it("rejects a confidence outside 0..1", () => {
		const report = validReport();
		expect(Value.Check(reportSchema, { ...report, results: [{ ...report.results[0], confidence: 1.5 }] })).toBe(
			false,
		);
	});

	it("rejects a non-integer result number", () => {
		const report = validReport();
		expect(Value.Check(reportSchema, { ...report, results: [{ ...report.results[0], number: 1.5 }] })).toBe(false);
	});

	it("rejects an evidence ref missing its method or source", () => {
		const report = validReport();
		expect(
			Value.Check(reportSchema, {
				...report,
				mapping: [{ ...report.mapping[0], evidenceRefs: [{ source: "/data/one.txt" }] }],
			}),
		).toBe(false);
	});
});
