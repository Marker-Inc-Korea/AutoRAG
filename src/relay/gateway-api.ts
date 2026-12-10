import { open, realpath } from "node:fs/promises";
import { isAbsolute, relative, resolve } from "node:path";
import { z } from "zod";
import type { AutoRAGLite } from "../core.ts";
import { searchFileNames } from "../filesystem/name-search.ts";
import { withoutSlipboxLines } from "../retrieval/chunk-location.ts";

export type GatewayLite = Pick<AutoRAGLite, "config" | "getRefreshStatus" | "searchSelected">;

export interface ApiResult {
	readonly status: number;
	readonly body: unknown;
}

const DEFAULT_READ_CHARS = 20_000;
const MAX_READ_CHARS = 200_000;

const searchBody = z.object({
	query: z.string().min(1),
	topK: z.number().int().min(1).max(100).optional(),
	scope: z.string().optional(),
});
const filesBody = z.object({
	query: z.string().min(1),
	root: z.string().optional(),
	limit: z.number().int().min(1).max(1000).optional(),
});
const readBody = z.object({
	path: z.string().min(1),
	maxChars: z.number().int().min(1).max(MAX_READ_CHARS).optional(),
});

const fail = (status: number, error: string, message?: string): ApiResult => ({
	status,
	body: { ok: false, error, ...(message === undefined ? {} : { message }) },
});

async function containedRealPath(lite: GatewayLite, requested: string): Promise<string | undefined> {
	const roots = await Promise.all(lite.config.searchPaths.map((root) => realpath(root).catch(() => undefined)));
	const candidates = isAbsolute(requested)
		? [requested]
		: lite.config.searchPaths.map((root) => resolve(root, requested));
	for (const candidate of candidates) {
		const real = await realpath(candidate).catch(() => undefined);
		if (real === undefined) continue;
		const inside = roots.some((root) => {
			if (root === undefined) return false;
			const rel = relative(root, real);
			return rel === "" || (!rel.startsWith("..") && !isAbsolute(rel));
		});
		if (inside) return real;
	}
	return undefined;
}

async function readText(path: string, maxChars: number): Promise<{ text: string; truncated: boolean }> {
	const handle = await open(path, "r");
	try {
		const buffer = Buffer.alloc(maxChars * 4 + 4);
		const { bytesRead } = await handle.read(buffer, 0, buffer.length, 0);
		const text = buffer.subarray(0, bytesRead).toString("utf8");
		return { text: text.slice(0, maxChars), truncated: text.length > maxChars || bytesRead === buffer.length };
	} finally {
		await handle.close();
	}
}

export async function handleApi(lite: GatewayLite, route: string, input: unknown): Promise<ApiResult> {
	if (route === "/api/status") return { status: 200, body: { ok: true, ...(await lite.getRefreshStatus()) } };
	if (route === "/api/search") {
		const parsed = searchBody.safeParse(input);
		if (!parsed.success) return fail(400, "invalid_request", parsed.error.message);
		const { query, topK, scope } = parsed.data;
		const retrieved = await lite.searchSelected(
			query,
			{},
			{ ...(topK === undefined ? {} : { topK }), ...(scope === undefined ? {} : { scope }) },
		);
		const results = retrieved.results.map((result) => ({
			...result,
			metadata: withoutSlipboxLines(result.metadata),
		}));
		return { status: 200, body: { ok: true, query, ...retrieved, results } };
	}
	if (route === "/api/files") {
		const parsed = filesBody.safeParse(input);
		if (!parsed.success) return fail(400, "invalid_request", parsed.error.message);
		const { query, root, limit } = parsed.data;
		const found = await searchFileNames(
			lite.config.searchPaths,
			{ query, ...(root === undefined ? {} : { root }), ...(limit === undefined ? {} : { maxResults: limit }) },
			lite.config.excludePaths,
		);
		return { status: 200, body: found };
	}
	if (route === "/api/read") {
		const parsed = readBody.safeParse(input);
		if (!parsed.success) return fail(400, "invalid_request", parsed.error.message);
		const real = await containedRealPath(lite, parsed.data.path);
		if (real === undefined) return fail(403, "path_out_of_scope", "The path is not inside a configured search root.");
		const { text, truncated } = await readText(real, parsed.data.maxChars ?? DEFAULT_READ_CHARS);
		return { status: 200, body: { ok: true, path: real, text, truncated } };
	}
	return fail(404, "not_found");
}
