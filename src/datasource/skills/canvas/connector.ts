import { createDefaultParserRegistry } from "../../../parser/defaults.ts";
import { IsolatedParseRunner } from "../../../parser/isolated.ts";
import type { ConnectorDocument, ConnectorFetchResult, DatasourceConnector } from "../../connector.ts";
import { plainHtml } from "./assignments.ts";
import {
	CanvasClient,
	type CanvasConfig,
	type CanvasCourse,
	type CanvasFile,
	CanvasHttpError,
	errorText,
} from "./client.ts";

import { type LibraryFile, withLearningX } from "./learningx.ts";

interface Notice {
	id: number;
	title: string;
	message?: string;
	posted_at?: string;
	attachments?: CanvasFile[];
}
interface ModuleItem {
	type: string;
	content_id?: number;
	page_url?: string;
	published?: boolean;
}
export interface Evidence {
	kind: string;
	title: string;
	url: string;
	text: string;
	date?: string;
	parentUrl?: string;
	parentTitle?: string;
	page?: number;
}
const policyWords =
	/출석|결석|중간|기말|성적|평가|attendance|absen|midterm|final exam|grading|(?:과제|기타|참여|assignments?|homework|projects?|프로젝트|final|participation|other).{0,15}%/i;

function attachedIds(html: string, origin: string) {
	const ids = [];
	for (const match of html.matchAll(/(?:href|src|data-api-endpoint)\s*=\s*["']([^"']+)["']/gi)) {
		try {
			const u = new URL(match[1] ?? "", origin);
			const id = u.pathname.match(/\/files\/(\d+)(?:\/|$)/)?.[1];
			if (id && u.origin === origin) ids.push(Number(id));
		} catch {}
	}
	return ids;
}

async function courseDocuments(
	client: CanvasClient,
	id: string,
	docs: ConnectorDocument[],
	warnings: string[],
	runner: IsolatedParseRunner,
	signal?: AbortSignal,
) {
	const base = `/api/v1/courses/${id}`;
	const link = `${client.origin}/courses/${id}`;
	const course = await client.get<CanvasCourse>(`${base}?include[]=syllabus_body`);
	const evidence: Evidence[] = [];
	const files = new Map<number, CanvasFile | undefined>();
	const attachments = new Map<number | string, Evidence[]>();
	const issues: string[] = [];
	const record = (entry: Evidence, html: string, attached: CanvasFile[] = []) => {
		const lines = plainHtml(html)
			.split("\n")
			.filter((line) => policyWords.test(line));
		if (lines.length) evidence.push({ ...entry, text: lines.join("\n") });
		for (const f of attached) files.set(f.id, f);
		for (const fid of new Set([...attached.map((f) => f.id), ...attachedIds(html, client.origin)])) {
			if (!files.has(fid)) files.set(fid, undefined);
			attachments.set(fid, [...(attachments.get(fid) ?? []), entry]);
		}
	};
	record(
		{ kind: "syllabus", title: "Syllabus", url: `${link}/assignments/syllabus`, text: "" },
		course.syllabus_body ?? "",
	);
	const attempt = async (label: string, read: () => Promise<void>) => {
		try {
			await read();
		} catch (error) {
			issues.push(`${label} ${errorText(error)}`);
		}
	};
	await attempt("announcements", async () => {
		for await (const n of client.list<Notice>(`${base}/discussion_topics?only_announcements=true`)) {
			record(
				{
					kind: "announcement",
					title: n.title,
					url: `${link}/discussion_topics/${n.id}`,
					text: "",
					...(n.posted_at ? { date: n.posted_at } : {}),
				},
				n.message ?? "",
				n.attachments,
			);
		}
	});
	if (course.apply_assignment_group_weights)
		await attempt("assignment groups", async () => {
			for await (const group of client.list<{ name: string; group_weight: number }>(`${base}/assignment_groups`)) {
				evidence.push({
					kind: "group",
					title: "Canvas assignment groups",
					url: `${link}/assignments`,
					text: `${group.name} ${group.group_weight}%`,
				});
			}
		});
	await attempt("files", async () => {
		for await (const file of client.list<CanvasFile>(`${base}/files`)) files.set(file.id, file);
	});
	const pages = new Set<string>();
	await attempt("modules", async () => {
		for await (const mod of client.list<{ id: number; published?: boolean }>(`${base}/modules`)) {
			if (mod.published === false) continue;
			await attempt(`module ${mod.id}`, async () => {
				for await (const item of client.list<ModuleItem>(`${base}/modules/${mod.id}/items`)) {
					if (item.published === false) continue;
					if (item.type === "Page" && item.page_url && ![".", ".."].includes(item.page_url))
						pages.add(item.page_url);
					if (item.type === "File" && item.content_id && !files.has(item.content_id))
						files.set(item.content_id, undefined);
				}
			});
		}
	});
	for (const page of pages) {
		const path = `/pages/${encodeURIComponent(page)}`;
		await attempt("module page", async () => {
			const info = await client.get<{ title: string; body?: string; published?: boolean }>(base + path);
			if (info.published !== false)
				record({ kind: "page", title: info.title, url: link + path, text: "" }, info.body ?? "");
		});
	}
	const parsers = createDefaultParserRegistry();
	const indexed = new Set<string | number>();
	const parseFile = async (
		fid: string | number,
		title: string,
		url: string,
		load: () => Promise<Uint8Array>,
		external?: LibraryFile,
	) => {
		if (indexed.has(fid)) return;
		const parser = parsers.getForVirtualPath(title);
		const lecture = /\.(pdf|pptx)$/i.test(title);
		const policyAttachment =
			attachments.has(fid) && /\.(?:docx|hwp|hwpx|hml|hwpml|xlsx?|ods|csv|txt|md)$/i.test(title);
		if ((!lecture && !policyAttachment) || !parser) {
			if (attachments.has(fid)) issues.push(`${url} unsupported attachment ${title}`);
			return;
		}
		const output = await runner.parse(parser.name, { virtualPath: title, bytes: await load() }, signal);
		if (!output.markdown.trim() || output.diagnostics?.some((d) => d.code === "pdf-extract-thin")) {
			issues.push(`${url} ${title} text unavailable or sparse`);
		}
		const lines = output.markdown.split("\n");
		const parts = output.pages?.spans.length
			? output.pages.spans.map((s) => ({
					page: s.page,
					body: lines.slice(s.lineStart - 1, s.lineEnd).join("\n"),
				}))
			: [{ page: null, body: output.markdown }];
		for (const part of parts) {
			if (!part.body.trim()) continue;
			if (lecture)
				docs.push({
					docId: [id, "file", fid, part.page ?? 0].join("-"),
					hierarchy: ["courses", id, "files", String(fid)],
					title,
					content: part.body,
					metadata: {
						kind: "file",
						courseId: id,
						course: course.name,
						fileId: fid,
						...(external ? { channel: external.channel, parentUrl: external.parentUrl } : {}),
						title,
						url,
						page: part.page,
						origin: client.origin,
					},
				});
			const lines = part.body.split("\n");
			const gradingPage =
				lines.some((line) => /평가\s*(?:방식|기준|요소)|grading|evaluation\s+ratio/i.test(line)) ||
				(lines.some((line) => /중간|midterm/i.test(line)) && lines.some((line) => /기말|final/i.test(line)));
			const excerpts = lines
				.filter((line) => policyWords.test(line) || (gradingPage && /\d\s*%/.test(line)))
				.join("\n");
			if (excerpts) {
				const parents = attachments.get(fid) ?? [];
				for (const parent of parents.length ? parents : [undefined])
					evidence.push({
						kind: parent ? `${parent.kind}-attachment` : "attachment",
						title,
						url,
						text: excerpts,
						...(part.page ? { page: part.page } : {}),
						...(external?.parentUrl ? { parentUrl: external.parentUrl } : {}),
						...(parent ? { parentUrl: parent.url, parentTitle: parent.title, date: parent.date } : {}),
					});
			}
		}
		indexed.add(fid);
	};
	for (const [fid, listed] of files) {
		const url = `${link}/files/${fid}`;
		await attempt(url, async () => {
			const f = listed?.url ? listed : await client.get<CanvasFile>(`${base}/files/${fid}`);
			if (!f.locked_for_user && !f.hidden_for_user)
				await parseFile(fid, f.display_name, url, () => client.download(f));
		});
	}
	await attempt("LearningX", () =>
		withLearningX(
			client,
			id,
			async (file) => {
				await attempt(file.url, () => parseFile(file.id, file.title, file.url, file.load, file));
			},
			(msg) => issues.push(msg),
			signal,
		),
	);
	docs.push({
		docId: `${id}-policy`,
		hierarchy: ["courses", id, "policy"],
		title: course.name,
		content: "Canvas course policy",
		metadata: {
			kind: "policy",
			courseId: id,
			course: course.name,
			origin: client.origin,
			evidence,
			issues,
			refreshedAt: new Date().toISOString(),
		},
	});
	warnings.push(...issues.map((i) => `course ${id} ${i}`));
}

export class CanvasConnector implements DatasourceConnector {
	readonly config: CanvasConfig;
	constructor(config: CanvasConfig) {
		this.config = config;
	}
	async fetch(signal?: AbortSignal): Promise<ConnectorFetchResult> {
		const runner = new IsolatedParseRunner({ parserOptions: {}, maxHeapMb: 512 });
		const documents: ConnectorDocument[] = [];
		const warnings: string[] = [];
		try {
			const client = new CanvasClient(this.config, signal);
			let successes = 0;
			let lastFailure: unknown;
			const ids = await client.courseIds();
			for (const id of ids) {
				try {
					await courseDocuments(client, id, documents, warnings, runner, signal);
					successes++;
				} catch (error) {
					lastFailure = error;
					const problem = `course ${id} ${errorText(error)}`;
					warnings.push(problem);
					documents.push({
						docId: `${id}-policy`,
						content: problem,
						metadata: {
							kind: "policy",
							courseId: id,
							course: id,
							origin: client.origin,
							issues: [problem],
							evidence: [],
							refreshedAt: new Date().toISOString(),
						},
					});
				}
			}
			if (ids.length && successes === 0) {
				const status = lastFailure instanceof CanvasHttpError ? lastFailure.status : undefined;
				return {
					ok: false,
					reason:
						status === 401
							? "auth"
							: status === 403
								? "permission"
								: status === 429
									? "rate-limited"
									: "unavailable",
					message: warnings.join("; "),
				};
			}
			return { ok: true, documents, warnings };
		} catch (error) {
			return { ok: false, reason: "not-configured", message: errorText(error) };
		} finally {
			await runner.close();
		}
	}
}
