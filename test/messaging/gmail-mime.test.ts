import { describe, expect, it } from "vitest";
import { buildRawMessage } from "../../src/messaging/gmail/mime.ts";

function decode(raw: string): { headers: Record<string, string>; body: string; text: string } {
	const text = Buffer.from(raw, "base64url").toString("utf8");
	const [head = "", ...rest] = text.split("\r\n\r\n");
	const headers: Record<string, string> = {};
	for (const line of head.split("\r\n")) {
		const at = line.indexOf(":");
		headers[line.slice(0, at).toLowerCase()] = line.slice(at + 1).trim();
	}
	return { headers, body: rest.join("\r\n\r\n"), text };
}

describe("gmail raw message", () => {
	it("is a plain UTF-8 mail with CRLF line ends and the recipients on one To line", () => {
		const { headers, body, text } = decode(
			buildRawMessage({ to: ["a@x.com", "b@y.org"], subject: "Q3 numbers", text: "Hi\n두 번째 줄" }),
		);
		expect(headers.to).toBe("a@x.com, b@y.org");
		expect(headers.subject).toBe("Q3 numbers");
		expect(headers["mime-version"]).toBe("1.0");
		expect(headers["content-type"]).toMatch(/^text\/plain; charset="?UTF-8"?$/i);
		expect(headers["content-transfer-encoding"]).toBe("base64");
		expect(text).not.toMatch(/[^\r]\n/);
		expect(Buffer.from(body.replace(/\r\n/g, ""), "base64").toString("utf8")).toBe("Hi\r\n두 번째 줄");
	});

	it("encodes a non-ASCII subject as an RFC 2047 word that reads back unchanged", () => {
		const { headers } = decode(buildRawMessage({ to: ["a@x.com"], subject: "3분기 숫자", text: "x" }));
		const word = /^=\?UTF-8\?B\?([A-Za-z0-9+/=]+)\?=$/.exec(headers.subject ?? "");
		expect(word).not.toBeNull();
		expect(Buffer.from(word?.[1] as string, "base64").toString("utf8")).toBe("3분기 숫자");
	});

	it("wraps the body at 76 characters", () => {
		const { body } = decode(buildRawMessage({ to: ["a@x.com"], subject: "s", text: "word ".repeat(400) }));
		for (const line of body.split("\r\n")) expect(line.length).toBeLessThanOrEqual(76);
	});

	it("refuses anything that would add a header: a line break in the subject or an address", () => {
		expect(() => buildRawMessage({ to: ["a@x.com"], subject: "hi\r\nBcc: evil@x.com", text: "x" })).toThrow(
			/one line/i,
		);
		expect(() => buildRawMessage({ to: ["a@x.com\r\nBcc: e@x.com"], subject: "s", text: "x" })).toThrow(/address/i);
	});

	it("never adds a From, Bcc or Cc of its own: Gmail sets From to the logged-in account", () => {
		const { headers } = decode(buildRawMessage({ to: ["a@x.com"], subject: "s", text: "x" }));
		expect(Object.keys(headers)).not.toContain("from");
		expect(Object.keys(headers)).not.toContain("bcc");
		expect(Object.keys(headers)).not.toContain("cc");
	});
});
