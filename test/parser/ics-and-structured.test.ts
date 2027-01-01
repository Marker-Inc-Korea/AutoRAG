import { describe, expect, it } from "vitest";
import { createDefaultParserRegistry } from "../../src/parser/defaults.ts";
import { IcsParser } from "../../src/parser/ics.ts";
import { IpynbParser, StructuredTextParser } from "../../src/parser/structured-text.ts";

describe("IcsParser", () => {
	it("keeps colons in quoted names and mailto addresses", async () => {
		const ics = [
			"BEGIN:VCALENDAR",
			"BEGIN:VEVENT",
			'ATTENDEE;CN="Team: Lead";ROLE=CHAIR:mailto:lead@example.org',
			'ORGANIZER;CN="Office: Seoul":mailto:office@example.org',
			"END:VEVENT",
			"END:VCALENDAR",
		].join("\r\n");
		const output = await new IcsParser().parse({ virtualPath: "meeting.ics", bytes: Buffer.from(ics) });
		expect(output.markdown).toContain("Team: Lead <lead@example.org>");
		expect(output.markdown).toContain("Office: Seoul <office@example.org>");
	});

	it("parses folded VEVENTs in chronological order with reminders and attendees", async () => {
		const ics = [
			"BEGIN:VCALENDAR",
			"X-WR-CALNAME:Personal Schedule",
			"BEGIN:VEVENT",
			"DTSTART;TZID=Asia/Singapore:20251124T090000",
			"DTEND;TZID=Asia/Singapore:20251124T120000",
			"SUMMARY:Art Camp Drop-off",
			"LOCATION:Little Creators Studio",
			"DESCRIPTION:Bring smock\\nand water bottle\\, label bag",
			"ATTENDEE;CN=Mark Tan:mailto:mark@example.com",
			"BEGIN:VALARM",
			"TRIGGER:-PT30M",
			"DESCRIPTION:Leave home",
			"END:VALARM",
			"END:VEVENT",
			"BEGIN:VEVENT",
			"DTSTART:20251102T080000Z",
			"DTEND:20251102T100000Z",
			"SUMMARY:Japanese Work",
			" shop Live",
			"RRULE:FREQ=WEEKLY;BYDAY=SU",
			"END:VEVENT",
			"END:VCALENDAR",
		].join("\r\n");

		const parser = new IcsParser();
		const output = await parser.parse({ virtualPath: "/cal/schedule.ics", bytes: Buffer.from(ics, "utf8") });

		expect(output.metadata).toEqual({ parser: "ics", eventCount: 2 });
		expect(output.markdown).toContain("# Calendar: Personal Schedule");
		expect(output.markdown).toContain("Japanese Workshop Live");
		expect(output.markdown).toContain("2025-11-02 08:00 UTC");
		expect(output.markdown).toContain("2025-11-24 09:00 (Asia/Singapore)");
		expect(output.markdown).toContain("Little Creators Studio");
		expect(output.markdown).toContain("Mark Tan <mark@example.com>");
		expect(output.markdown).toContain("-PT30M");
		expect(output.markdown).toContain("FREQ=WEEKLY;BYDAY=SU");
		expect(output.markdown.indexOf("2025-11-02")).toBeLessThan(output.markdown.indexOf("2025-11-24"));
	});
});

describe("StructuredTextParser and IpynbParser", () => {
	it("preserves exact numeric tokens when pretty-printing JSON", async () => {
		const output = await new StructuredTextParser().parse({
			virtualPath: "records.json",
			bytes: Buffer.from('{"ids":[9007199254740993,-9007199254740993],"value":1.234567890123456789}'),
		});
		expect(output.markdown).toContain("\n    9007199254740993,");
		expect(output.markdown).toContain("\n    -9007199254740993");
		expect(output.markdown).toContain('"value": 1.234567890123456789');
	});

	it("keeps grouped vCard fields alongside ordinary fields", async () => {
		const vcf = [
			"BEGIN:VCARD",
			"FN:Jane Doe",
			"item1.EMAIL;TYPE=HOME:jane@example.org",
			"item2.tel:+1-555-0100",
			"EMAIL:work@example.org",
			"END:VCARD",
		].join("\r\n");
		const output = await new StructuredTextParser().parse({ virtualPath: "contacts.vcf", bytes: Buffer.from(vcf) });
		expect(output.markdown).toContain("- EMAIL: jane@example.org");
		expect(output.markdown).toContain("- TEL: +1-555-0100");
		expect(output.markdown).toContain("- EMAIL: work@example.org");
	});

	it("pretty-prints compact JSON and formats VCF cards", async () => {
		const parser = new StructuredTextParser();
		const jsonOut = await parser.parse({
			virtualPath: "/data/config.json",
			bytes: Buffer.from('{"project":"dazzi","count":3}', "utf8"),
		});
		expect(jsonOut.markdown).toContain('\n  "project": "dazzi"');
		expect(jsonOut.metadata).toEqual({ parser: "structured-text", format: "json" });

		const vcf = "BEGIN:VCARD\nFN:Jane Doe\nEMAIL:jane@example.com\nTEL:+1-555-0100\nEND:VCARD\n";
		const vcfOut = await parser.parse({ virtualPath: "/contacts/jane.vcf", bytes: Buffer.from(vcf, "utf8") });
		expect(vcfOut.markdown).toContain("## Jane Doe");
		expect(vcfOut.markdown).toContain("jane@example.com");
	});

	it("extracts markdown, code, and plain text outputs from ipynb without base64 images", async () => {
		const nb = JSON.stringify({
			metadata: { kernelspec: { language: "python" } },
			cells: [
				{ cell_type: "markdown", source: ["# Analysis\n", "Quarterly numbers"] },
				{
					cell_type: "code",
					source: ["print(2 + 2)\n"],
					outputs: [
						{ output_type: "stream", text: ["4\n"] },
						{ output_type: "display_data", data: { "image/png": "AAAA_HUGE_BASE64", "text/plain": "<Figure>" } },
					],
				},
			],
		});
		const parser = new IpynbParser();
		const out = await parser.parse({ virtualPath: "/nb/eval.ipynb", bytes: Buffer.from(nb, "utf8") });
		expect(out.markdown).toContain("# Analysis");
		expect(out.markdown).toContain("print(2 + 2)");
		expect(out.markdown).toContain("4");
		expect(out.markdown).not.toContain("AAAA_HUGE_BASE64");
		expect(out.metadata).toEqual({ parser: "ipynb", format: "ipynb", cellCount: 2 });
	});

	it("registers all new standard extensions in the default registry", () => {
		const registry = createDefaultParserRegistry();
		expect(registry.getForVirtualPath("/a/cal.ics")?.name).toBe("ics");
		expect(registry.getForVirtualPath("/a/notebook.ipynb")?.name).toBe("ipynb");
		for (const ext of [".json", ".jsonl", ".yaml", ".yml", ".xml", ".log", ".vcf"]) {
			expect(registry.getForVirtualPath(`/a/file${ext}`)?.name, ext).toBe("structured-text");
		}
	});
});
