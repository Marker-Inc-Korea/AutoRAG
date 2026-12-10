import { randomUUID } from "node:crypto";
import { describe, expect, it, vi } from "vitest";
import { normalizeGoogleDocUrl, readGoogleDoc } from "../../src/agent/google-docs-reader.ts";

const ID = "test_document-AB12";
const LINK = `https://docs.google.com/document/d/${ID}/edit`;
const TOKEN = randomUUID();
const paragraph = (...runs: string[]) => ({
	paragraph: { elements: runs.map((content) => ({ textRun: { content } })) },
});
const document = (text: string) => ({
	documentId: ID,
	title: "Fixture document",
	body: { content: [paragraph(text)] },
});

describe("Google Docs edit links", () => {
	it.each([
		LINK,
		`${LINK}/?usp=sharing#heading=h.synthetic`,
		`https://DOCS.GOOGLE.COM/document/u/3/d/${ID}/edit?tab=t.0`,
	])("resolves an edit link to the same canonical address", (url) => {
		expect(normalizeGoogleDocUrl(url)).toBe(LINK);
	});

	it.each([
		LINK.replace("https:", "http:"),
		LINK.replace("docs.google.com", "docs.google.com.example.invalid"),
		LINK.replace("docs.google.com", "docs.google.com@other.invalid"),
		LINK.replace("docs.google.com", "user@docs.google.com"),
		LINK.replace("docs.google.com", "@docs.google.com"),
		LINK.replace("docs.google.com", "docs.google.com:9999"),
		LINK.replace("docs.google.com", "docs.google.com."),
		LINK.replace(ID, "a%2Fb"),
		LINK.replace("/edit", "/copy"),
		LINK.replace("/edit", "/../edit"),
		LINK.replace("/edit", "/preview"),
		`https://docs.google.com/url?continue=${encodeURIComponent(LINK)}`,
		`https://docs.google.com\\document/d/${ID}/edit`,
	])("rejects a location outside the edit-link contract", async (url) => {
		const fetchImpl = vi.fn<typeof fetch>();
		expect(await readGoogleDoc(url, { accessToken: TOKEN, fetchImpl })).toEqual({ ok: false, reason: "invalid-url" });
		expect(fetchImpl).not.toHaveBeenCalled();
	});
});

describe("readGoogleDoc", () => {
	it("uses the fixed API, discards supplied redirect parameters and preserves tab, paragraph and cell order", async () => {
		const fetchImpl = vi.fn<typeof fetch>().mockResolvedValue(
			Response.json({
				documentId: ID,
				title: "Approval rules",
				body: { content: [paragraph("Duplicate top-level body\n")] },
				tabs: [
					{
						documentTab: {
							body: {
								content: [
									paragraph("Ap", "proval\n"),
									{
										table: {
											tableRows: [
												{
													tableCells: [
														{ content: [paragraph("Amount")] },
														{ content: [paragraph("Approver\n")] },
													],
												},
												{
													tableCells: [
														{ content: [paragraph("400000\n")] },
														{ content: [paragraph("운영팀장\n")] },
													],
												},
											],
										},
									},
									paragraph("End of first tab\n"),
								],
							},
						},
						childTabs: [{ documentTab: { body: { content: [paragraph("Child tab\n")] } } }],
					},
					{ documentTab: { body: { content: [paragraph("Second tab\n")] } } },
				],
			}),
		);
		const result = await readGoogleDoc(`${LINK}?continue=https://other.invalid#heading=h.1`, {
			accessToken: TOKEN,
			fetchImpl,
		});
		expect(result).toEqual({
			ok: true,
			url: LINK,
			title: "Approval rules",
			text: "Approval\nAmount\nApprover\n400000\n운영팀장\nEnd of first tab\nChild tab\nSecond tab\n",
		});
		expect(fetchImpl).toHaveBeenCalledTimes(1);
		const [input, init] = fetchImpl.mock.calls[0]!;
		const address = new URL(String(input));
		expect(address.origin).toBe("https://docs.googleapis.com");
		expect(address.pathname).toBe(`/v1/documents/${ID}`);
		expect(Object.fromEntries(address.searchParams)).toEqual({
			includeTabsContent: "true",
			suggestionsViewMode: "PREVIEW_WITHOUT_SUGGESTIONS",
		});
		expect(init).toMatchObject({
			method: "GET",
			credentials: "omit",
			redirect: "error",
			signal: expect.any(AbortSignal),
		});
		expect(new Headers(init?.headers).get("authorization")).toBe(`Bearer ${TOKEN}`);
	});

	it("reads the top-level body and decodes a UTF-8 sequence split across stream chunks", async () => {
		const bytes = new TextEncoder().encode(JSON.stringify(document("한\n")));
		const split = bytes.indexOf(0xed) + 1;
		expect(split).toBeGreaterThan(1);
		const body = new ReadableStream<Uint8Array>({
			start(controller) {
				controller.enqueue(bytes.subarray(0, split));
				controller.enqueue(bytes.subarray(split));
				controller.close();
			},
		});
		const fetchImpl = vi.fn<typeof fetch>().mockResolvedValue(new Response(body));
		expect(await readGoogleDoc(LINK, { accessToken: TOKEN, fetchImpl })).toEqual({
			ok: true,
			url: LINK,
			title: "Fixture document",
			text: "한\n",
		});
	});

	it.each([
		[401, "unauthorized"],
		[403, "forbidden"],
		[404, "not-found"],
		[429, "rate-limited"],
		[503, "unavailable"],
	] as const)("classifies status %d without including its body", async (status, reason) => {
		const fetchImpl = vi.fn<typeof fetch>().mockResolvedValue(new Response("fixture-error-body", { status }));
		expect(await readGoogleDoc(LINK, { accessToken: TOKEN, fetchImpl })).toEqual({ ok: false, url: LINK, reason });
	});

	it("does not treat a link as authorization and does not follow redirects", async () => {
		const fetchImpl = vi.fn<typeof fetch>().mockResolvedValue(Response.redirect("https://other.invalid"));
		expect(await readGoogleDoc(LINK, { accessToken: "", fetchImpl })).toEqual({
			ok: false,
			url: LINK,
			reason: "unauthorized",
		});
		expect(fetchImpl).not.toHaveBeenCalled();
		expect(await readGoogleDoc(LINK, { accessToken: TOKEN, fetchImpl })).toEqual({
			ok: false,
			url: LINK,
			reason: "unavailable",
		});
		expect(fetchImpl).toHaveBeenCalledTimes(1);
	});

	it("rejects bad JSON or a different document identity", async () => {
		const fetchImpl = vi
			.fn<typeof fetch>()
			.mockResolvedValueOnce(new Response("{"))
			.mockResolvedValueOnce(Response.json({ ...document("x"), documentId: "different" }));
		for (let index = 0; index < 2; index++) {
			expect(await readGoogleDoc(LINK, { accessToken: TOKEN, fetchImpl })).toEqual({
				ok: false,
				url: LINK,
				reason: "invalid-response",
			});
		}
	});

	it("bounds the header, streamed body bytes and extracted text independently", async () => {
		const cancel = vi.fn();
		const stream = new ReadableStream<Uint8Array>({
			start(controller) {
				controller.enqueue(new Uint8Array(1024 * 1024));
				controller.enqueue(new Uint8Array(1024 * 1024 + 1));
			},
			cancel,
		});
		const fetchImpl = vi
			.fn<typeof fetch>()
			.mockResolvedValueOnce(new Response("short", { headers: { "content-length": "2097153" } }))
			.mockResolvedValueOnce(new Response(stream, { headers: { "content-length": "10" } }))
			.mockResolvedValueOnce(Response.json(document("한".repeat(90_000))));
		for (let index = 0; index < 3; index++) {
			expect(await readGoogleDoc(LINK, { accessToken: TOKEN, fetchImpl })).toEqual({
				ok: false,
				url: LINK,
				reason: "too-large",
			});
		}
		expect(cancel).toHaveBeenCalledOnce();
	});

	it("stops a pending read when the caller cancels", async () => {
		const controller = new AbortController();
		const cancel = vi.fn();
		let reading!: () => void;
		const started = new Promise<void>((resolve) => {
			reading = resolve;
		});
		const stream = new ReadableStream<Uint8Array>({ pull: reading, cancel }, { highWaterMark: 0 });
		const fetchImpl = vi.fn<typeof fetch>().mockResolvedValue(new Response(stream));
		const pending = readGoogleDoc(LINK, { accessToken: TOKEN, signal: controller.signal, fetchImpl });
		await started;
		controller.abort(new Error("private caller reason"));
		expect(await pending).toEqual({ ok: false, url: LINK, reason: "aborted" });
		expect(fetchImpl.mock.calls[0]?.[1]?.signal?.aborted).toBe(true);
		expect(cancel).toHaveBeenCalledOnce();
		expect(await readGoogleDoc(LINK, { accessToken: TOKEN, signal: controller.signal, fetchImpl })).toEqual({
			ok: false,
			url: LINK,
			reason: "aborted",
		});
		expect(fetchImpl).toHaveBeenCalledTimes(1);
	});

	it("enforces a deadline even if the injected fetch ignores cancellation", async () => {
		const fetchImpl = vi.fn<typeof fetch>(() => new Promise<Response>(() => {}));
		expect(await readGoogleDoc(LINK, { accessToken: TOKEN, fetchImpl, timeoutMs: 5 })).toEqual({
			ok: false,
			url: LINK,
			reason: "timeout",
		});
		expect(fetchImpl.mock.calls[0]?.[1]?.signal?.aborted).toBe(true);
	});
});
