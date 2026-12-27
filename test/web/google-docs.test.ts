import { describe, expect, it, vi } from "vitest";
import { normalizeGoogleDocUrl, readGoogleDoc } from "../../src/web/fetch/google-docs.ts";
import { renderUrl } from "../../src/web/fetch/render.ts";

const ID = "test_document-AB12";
const LINK = `https://docs.google.com/document/d/${ID}/edit`;
const EXPORT = "https://doc-0g-84-docstext.googleusercontent.com/export/test";
const plainText = (text: string) => new Response(text, { headers: { "content-type": "text/plain; charset=utf-8" } });

describe("Google Docs links", () => {
	it.each([
		LINK,
		`${LINK}/?usp=sharing#heading=h.synthetic`,
		`https://DOCS.GOOGLE.COM/document/u/3/d/${ID}/edit?tab=t.0`,
		`https://docs.google.com/document/d/${ID}/view?usp=sharing`,
		`https://docs.google.com/document/d/${ID}/preview`,
		`https://docs.google.com/document/d/${ID}`,
		`https://docs.google.com/document/u/1/d/${ID}/`,
	])("resolves supported Google Docs links to the same canonical address", (url) => {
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
		LINK.replace("/edit", "/export"),
		`https://docs.google.com/url?continue=${encodeURIComponent(LINK)}`,
		`https://docs.google.com\\document/d/${ID}/edit`,
	])("rejects a location outside the Google Docs link contract", async (url) => {
		const fetchImpl = vi.fn<typeof fetch>();
		expect(await readGoogleDoc(url, { fetchImpl })).toEqual({ ok: false, reason: "invalid-url" });
		expect(fetchImpl).not.toHaveBeenCalled();
	});
});

describe("readGoogleDoc", () => {
	it("reads public text through a bounded export URL and follows only a Docs export redirect", async () => {
		const fetchImpl = vi
			.fn<typeof fetch>()
			.mockResolvedValueOnce(Response.redirect(EXPORT, 307))
			.mockResolvedValueOnce(plainText("Approval limits\n400,000 KRW\n운영팀장\n"));
		const result = await readGoogleDoc(`${LINK}?continue=https://other.invalid#heading=h.1`, { fetchImpl });
		expect(result).toEqual({ ok: true, url: LINK, text: "Approval limits\n400,000 KRW\n운영팀장\n" });
		expect(fetchImpl.mock.calls.map(([input]) => String(input))).toEqual([
			`https://docs.google.com/document/d/${ID}/export?format=txt`,
			EXPORT,
		]);
		for (const [, init] of fetchImpl.mock.calls) {
			expect(init).toMatchObject({ method: "GET", credentials: "omit", redirect: "manual" });
			expect(new Headers(init?.headers).has("authorization")).toBe(false);
			expect(new Headers(init?.headers).has("cookie")).toBe(false);
		}
	});

	it("decodes UTF-8 across streamed text boundaries", async () => {
		const bytes = new TextEncoder().encode("한\n");
		const body = new ReadableStream<Uint8Array>({
			start(controller) {
				controller.enqueue(bytes.subarray(0, 1));
				controller.enqueue(bytes.subarray(1));
				controller.close();
			},
		});
		const fetchImpl = vi
			.fn<typeof fetch>()
			.mockResolvedValue(new Response(body, { headers: { "content-type": "text/plain" } }));
		expect(await readGoogleDoc(LINK, { fetchImpl })).toEqual({ ok: true, url: LINK, text: "한\n" });
	});

	it.each([
		[401, "unauthorized"],
		[403, "forbidden"],
		[404, "not-found"],
		[429, "rate-limited"],
		[503, "unavailable"],
	] as const)("classifies status %d without including its body", async (status, reason) => {
		const fetchImpl = vi.fn<typeof fetch>().mockResolvedValue(new Response("fixture-error-body", { status }));
		expect(await readGoogleDoc(LINK, { fetchImpl })).toEqual({ ok: false, url: LINK, reason });
	});

	it.each([
		["https://accounts.google.com/ServiceLogin", "forbidden"],
		["https://other.invalid", "unavailable"],
		["https://doc-0g-84-docstext.googleusercontent.com.other.invalid/export/doc", "unavailable"],
		["https://doc-0g-84-docstext.googleusercontent.com/another-endpoint", "unavailable"],
	] as const)("never opens a login or unrelated redirect", async (location, reason) => {
		const fetchImpl = vi.fn<typeof fetch>().mockResolvedValue(Response.redirect(location));
		expect(await readGoogleDoc(LINK, { fetchImpl })).toEqual({ ok: false, url: LINK, reason });
		expect(fetchImpl).toHaveBeenCalledTimes(1);
	});

	it("rejects HTML and redirect chains", async () => {
		const fetchImpl = vi
			.fn<typeof fetch>()
			.mockResolvedValueOnce(new Response("<html>sign in</html>", { headers: { "content-type": "text/html" } }))
			.mockResolvedValueOnce(Response.redirect(EXPORT))
			.mockResolvedValueOnce(Response.redirect(EXPORT));
		expect(await readGoogleDoc(LINK, { fetchImpl })).toMatchObject({ ok: false, reason: "invalid-response" });
		expect(await readGoogleDoc(LINK, { fetchImpl })).toMatchObject({ ok: false, reason: "unavailable" });
		expect(fetchImpl).toHaveBeenCalledTimes(3);
	});

	it("bounds the header and streamed bytes", async () => {
		const cancel = vi.fn();
		const stream = new ReadableStream<Uint8Array>({
			start(controller) {
				controller.enqueue(new Uint8Array(256 * 1024 + 1));
			},
			cancel,
		});
		const fetchImpl = vi
			.fn<typeof fetch>()
			.mockResolvedValueOnce(
				new Response("short", { headers: { "content-type": "text/plain", "content-length": "262145" } }),
			)
			.mockResolvedValueOnce(
				new Response(stream, { headers: { "content-type": "text/plain", "content-length": "10" } }),
			);
		for (let index = 0; index < 2; index++) {
			expect(await readGoogleDoc(LINK, { fetchImpl })).toMatchObject({ ok: false, reason: "too-large" });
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
		const fetchImpl = vi
			.fn<typeof fetch>()
			.mockResolvedValue(new Response(stream, { headers: { "content-type": "text/plain" } }));
		const pending = readGoogleDoc(LINK, { signal: controller.signal, fetchImpl });
		await started;
		controller.abort(new Error("private caller reason"));
		expect(await pending).toEqual({ ok: false, url: LINK, reason: "aborted" });
		expect(fetchImpl.mock.calls[0]?.[1]?.signal?.aborted).toBe(true);
		expect(cancel).toHaveBeenCalledOnce();
		expect(await readGoogleDoc(LINK, { signal: controller.signal, fetchImpl })).toEqual({
			ok: false,
			url: LINK,
			reason: "aborted",
		});
		expect(fetchImpl).toHaveBeenCalledTimes(1);
	});

	it("enforces a deadline even if the injected fetch ignores cancellation", async () => {
		const fetchImpl = vi.fn<typeof fetch>(() => new Promise<Response>(() => {}));
		expect(await readGoogleDoc(LINK, { fetchImpl, timeoutMs: 5 })).toEqual({
			ok: false,
			url: LINK,
			reason: "timeout",
		});
		expect(fetchImpl.mock.calls[0]?.[1]?.signal?.aborted).toBe(true);
	});
});

describe("renderUrl Google Docs integration", () => {
	it("exports public Google Docs links through the text export endpoint without scraping HTML", async () => {
		const fetchImpl = vi.fn<typeof fetch>(async () => plainText("Budget policy\nDirector approves.\n"));
		const rendered = await renderUrl(`https://docs.google.com/document/d/${ID}/view?usp=sharing`, {
			fetch: fetchImpl,
		});
		expect(rendered).toMatchObject({
			finalUrl: LINK,
			contentType: "text/plain",
			method: "google-docs",
			content: "Budget policy\nDirector approves.",
			truncated: false,
		});
		expect(fetchImpl).toHaveBeenCalledTimes(1);
		expect(String(fetchImpl.mock.calls[0]?.[0])).toBe(`https://docs.google.com/document/d/${ID}/export?format=txt`);
	});

	it("returns a failed render result instead of scraping a sign-in page for private Google Docs", async () => {
		const fetchImpl = vi.fn<typeof fetch>(async () => Response.redirect("https://accounts.google.com/ServiceLogin"));
		const rendered = await renderUrl(LINK, { fetch: fetchImpl });
		expect(rendered).toMatchObject({
			finalUrl: LINK,
			method: "failed",
			content: "",
		});
		expect(rendered.notes.join(" ")).toContain("forbidden");
		expect(fetchImpl).toHaveBeenCalledTimes(1);
	});
});
