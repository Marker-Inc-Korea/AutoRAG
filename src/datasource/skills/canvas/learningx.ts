import { existsSync } from "node:fs";
import type { BrowserContext, HTTPResponse, Page } from "puppeteer-core";
import { defaultCandidates } from "../../../web/search/browser-loader.ts";
import type { CanvasClient } from "./client.ts";

export interface LibraryFile {
	id: number | string;
	title: string;
	url: string;
	channel: "weekly-learning" | "board";
	parentUrl?: string;
	load: () => Promise<Uint8Array>;
}

interface Tab {
	id: string;
	label: string;
	hidden?: boolean;
}
interface WeeklyItem {
	module_item_id: number;
	title: string;
	published?: boolean;
	content_data?: {
		published?: boolean;
		opened?: boolean;
		item_content_data?: { file_name?: string; content_type?: string; view_url?: string };
	};
}
interface Board {
	id: number;
	title: string;
	slug?: string;
}
interface PostList {
	items: { id: number; title: string; attachment_count: number }[];
	pagination: { current_page: number; last_page: number };
}
interface Post {
	id: number;
	post_url?: string;
	attachments?: { canvas_file_id: number; filename: string; filesize?: number; url: string }[];
}

function matches(response: HTTPResponse, origin: string, path: string) {
	const u = new URL(response.url());
	return response.request().method() === "GET" && response.ok() && u.origin === origin && u.pathname === path;
}

async function readAfter<T>(page: Page, origin: string, path: string, navigate: () => Promise<unknown>): Promise<T> {
	const [response] = await Promise.all([
		page.waitForResponse((r) => matches(r, origin, path), { timeout: 30000 }),
		navigate(),
	]);
	return (await response.json()) as T;
}

async function clickText(page: Page, text: string) {
	const encoded = JSON.stringify(text);
	const selector = `[...document.querySelectorAll("body *")].${/^\d+$/.test(text) ? "findLast" : "find"}(e=>e.children.length===0 && e.getClientRects().length && e.textContent.trim()===${encoded})`;
	const handle = await page.waitForFunction(selector, { timeout: 6000 });
	try {
		await handle.evaluate((element) => (element as { click(): void }).click());
	} finally {
		await handle.dispose();
	}
}

async function readViewer(context: BrowserContext, viewer: URL): Promise<Uint8Array> {
	const page = await context.newPage();
	try {
		await guard(page, viewer.origin);
		const [response] = await Promise.all([
			page.waitForResponse(
				(r) =>
					r.ok() &&
					new URL(r.url()).origin === viewer.origin &&
					/application\/pdf/i.test(r.headers()["content-type"] ?? ""),
				{ timeout: 18000 },
			),
			page.goto(viewer.href, { waitUntil: "domcontentloaded", timeout: 18000 }),
		]);
		if (Number(response.headers()["content-length"] ?? 0) > 32 * 1024 * 1024) throw new Error("PDF exceeds 32 MiB");
		const bytes = await response.buffer();
		if (bytes.length > 32 * 1024 * 1024 || !bytes.subarray(0, 1024).includes("%PDF-"))
			throw new Error("Invalid or oversized viewer PDF");
		return bytes;
	} finally {
		await page.close();
	}
}

async function guard(page: Page, origin: string, launchPath?: string) {
	await page.setRequestInterception(true);
	page.on("request", (r) => {
		const u = new URL(r.url());
		const sso =
			launchPath &&
			r.isNavigationRequest() &&
			r.method() === "POST" &&
			u.origin === origin &&
			u.pathname === launchPath &&
			/(?:^|&)(?:lti_message_type|id_token)=/.test(r.postData() ?? "");
		const navigationAllowed = !r.isNavigationRequest() || u.origin === origin || u.protocol === "about:";
		const safe = navigationAllowed && (["GET", "HEAD", "OPTIONS"].includes(r.method()) || sso);
		void (safe ? r.continue() : r.abort()).catch(() => {});
	});
}

interface LibraryScan {
	client: CanvasClient;
	course: string;
	page: Page;
	open: () => Promise<unknown>;
	visit: (file: LibraryFile) => Promise<void>;
	warn: (message: string) => void;
}

async function scanWeekly({ client, course, page, open, visit, warn }: LibraryScan) {
	const modules = await readAfter<{ module_items?: WeeklyItem[]; published?: boolean }[]>(
		page,
		client.origin,
		`/learningx/api/v1/courses/${course}/modules`,
		open,
	);
	for (const mod of modules) {
		if (mod.published === false) continue;
		for (const item of mod.module_items ?? []) {
			const info = item.content_data?.item_content_data;
			if (
				item.published === false ||
				item.content_data?.published === false ||
				item.content_data?.opened === false ||
				!info?.view_url ||
				!Number.isSafeInteger(item.module_item_id)
			)
				continue;
			if (!/\.pdf$/i.test(info.file_name ?? "") && !/document|pdf/i.test(info.content_type ?? "")) continue;
			if (!URL.canParse(info.view_url)) continue;
			const viewer = new URL(info.view_url);
			if (
				(viewer.protocol !== "https:" && viewer.origin !== client.origin) ||
				viewer.username ||
				viewer.password ||
				!/^\/em\/[\w-]+\/?$/.test(viewer.pathname)
			)
				continue;
			const institution = new URL(client.origin).hostname.match(/(?:^|\.)([\w-]+\.(?:ac\.kr|edu(?:\.au)?))$/i)?.[1];
			if (
				viewer.origin !== client.origin &&
				(!institution || viewer.port || !viewer.hostname.endsWith(`.${institution}`))
			) {
				warn("Weekly document uses an unrecognized viewer host");
				continue;
			}
			const title = /\.pdf$/i.test(info.file_name ?? "") ? (info.file_name as string) : `${item.title}.pdf`;
			await visit({
				id: `module-${item.module_item_id}`,
				title,
				channel: "weekly-learning",
				url: `${client.origin}/courses/${course}/modules/items/${item.module_item_id}`,
				load: async () => {
					const isolated = await page.browser().createBrowserContext();
					try {
						return await readViewer(isolated, viewer);
					} finally {
						await isolated.close();
					}
				},
			});
		}
	}
}

async function scanBoards({ client, course, page, open, visit, warn }: LibraryScan, tool: string) {
	const apiPath = `/learningx/api/v1/learningx_board/courses/${course}/boards`;
	const boards = await readAfter<Board[]>(page, client.origin, apiPath, open);
	const resourceBoards = boards.filter(
		(b) => b.slug === "resource" || /강의\s*자료|수업\s*자료|lecture materials|course materials/i.test(b.title),
	);
	for (const board of resourceBoards) {
		const postsPath = `${apiPath}/${board.id}/posts`;
		let list = await readAfter<PostList>(page, client.origin, postsPath, () => clickText(page, board.title));
		const firstPage = list;
		const boardUrl = page.url();
		const seen = new Set<number>();
		for (let n = 1; ; n++) {
			if (list.pagination.current_page !== n) throw new Error("Unexpected board page");
			for (const summary of list.items) {
				if (!summary.attachment_count || seen.has(summary.id)) continue;
				seen.add(summary.id);
				try {
					const detail = await readAfter<Post>(page, client.origin, `${postsPath}/${summary.id}`, () =>
						clickText(page, summary.title),
					);
					if (detail.id !== summary.id) throw new Error("Unexpected post");
					let parentUrl = page.url().split(/[?#]/)[0];
					if (detail.post_url) {
						const link = new URL(detail.post_url, client.origin);
						const target = link.searchParams.get("target");
						if (
							link.origin === client.origin &&
							link.pathname === `/learningx/redirect/courses/${course}/external_tools/${tool}` &&
							link.searchParams.get("post_id") === String(detail.id) &&
							target &&
							/^[\w-]+$/.test(target)
						) {
							const canonical = new URL(link.pathname, client.origin);
							canonical.searchParams.set("post_id", String(detail.id));
							canonical.searchParams.set("target", target);
							parentUrl = canonical.href;
						}
					}
					for (const a of detail.attachments ?? []) {
						if (!/\.(pdf|pptx)$/i.test(a.filename) || !Number.isSafeInteger(a.canvas_file_id)) continue;
						const download = new URL(a.url, client.origin);
						if (
							download.origin !== client.origin ||
							!new RegExp(`^/files/${a.canvas_file_id}/download/?$`).test(download.pathname)
						)
							continue;
						await visit({
							id: a.canvas_file_id,
							title: a.filename,
							channel: "board",
							url: `${client.origin}/courses/${course}/files/${a.canvas_file_id}`,
							parentUrl,
							load: () =>
								client.download({
									id: a.canvas_file_id,
									display_name: a.filename,
									url: download.href,
									size: a.filesize,
								}),
						});
					}
				} catch {
					warn(`Board attachment in post ${summary.id} could not be fully read`);
				}
				if (page.url() !== boardUrl) {
					await page.goBack({ waitUntil: "domcontentloaded" });
				}
				const titles = (p: PostList) => p.items.map((x) => x.title.trim());
				const visible = (items: string[]) =>
					`[...document.querySelectorAll("body *")].some(e=>!e.children.length && e.getClientRects().length && ${JSON.stringify(items)}.includes(e.textContent.trim()))`;
				await page.waitForFunction(visible([...titles(list), ...titles(firstPage)]), { timeout: 8000 });
				if (n > 1 && !(await page.evaluate(visible(titles(list))))) {
					await readAfter<PostList>(page, client.origin, postsPath, () => clickText(page, String(n)));
				}
			}
			if (n >= list.pagination.last_page) break;
			list = await readAfter<PostList>(page, client.origin, postsPath, () => clickText(page, String(n + 1)));
		}
		if (board !== resourceBoards.at(-1)) await open();
	}
}

export async function withLearningX(
	client: CanvasClient,
	course: string,
	visit: (file: LibraryFile) => Promise<void>,
	warn: (message: string) => void,
	signal?: AbortSignal,
) {
	const base = `/api/v1/courses/${course}`;
	const tabs: Tab[] = [];
	for await (const tab of client.list<Tab>(`${base}/tabs`))
		if (!tab.hidden && /^context_external_tool_\d+$/.test(tab.id)) tabs.push(tab);
	const boardTab = tabs.find((t) => /^(?:게시판|boards?)$/i.test(t.label.trim()));
	const weeklyTab = tabs.find((t) => /^(?:주차\s*학습|weekly learning)$/i.test(t.label.trim()));
	if (!boardTab && !weeklyTab) return;
	const executablePath = defaultCandidates(process.env).find((p) => existsSync(p));
	if (!executablePath) throw new Error("LearningX requires a locally installed Chromium browser");
	const { launch } = await import("puppeteer-core");
	const browser = await launch({ executablePath, headless: true, pipe: true });
	const stop = () => {
		void browser.close().catch(() => {});
	};
	signal?.addEventListener("abort", stop, { once: true });
	try {
		for (const tab of [weeklyTab, boardTab]) {
			if (!tab) continue;
			signal?.throwIfAborted();
			const isWeekly = tab === weeklyTab;
			const channel = isWeekly ? "weekly-learning" : "board";
			const context = await browser.createBrowserContext();
			try {
				const page = await context.newPage();
				const ltiPath = isWeekly ? "/learningx/lti/modulebuilder" : "/learningx/lti/learningx_board/boards";
				await guard(page, client.origin, ltiPath);
				const tool = tab.id.slice("context_external_tool_".length);
				const launchInfo = await client.get<{ url: string }>(
					`${base}/external_tools/sessionless_launch?id=${tool}&launch_type=course_navigation`,
				);
				const launchUrl = new URL(launchInfo.url);
				if (
					launchUrl.origin !== client.origin ||
					launchUrl.pathname !== `/courses/${course}/external_tools/sessionless_launch`
				)
					throw new Error("Unexpected launch destination");
				const open = () => page.goto(launchUrl.href, { waitUntil: "domcontentloaded" });
				const scan = { client, course, page, open, visit, warn };
				if (isWeekly) await scanWeekly(scan);
				else await scanBoards(scan, tool);
			} catch {
				warn(`${channel} library could not be fully read`);
			} finally {
				await context.close();
			}
		}
	} finally {
		signal?.removeEventListener("abort", stop);
		await browser.close();
	}
}
