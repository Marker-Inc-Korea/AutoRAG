import { readFileSync } from "node:fs";

function readRequest() {
	const raw = readFileSync(0, "utf8").trim();
	if (raw.length === 0) return { op: "healthcheck", config: {} };
	return JSON.parse(raw);
}

function writeResponse(payload) {
	process.stdout.write(`${JSON.stringify(payload)}\n`);
}

function parseBaseUrl(raw) {
	if (typeof raw !== "string" || raw.trim().length === 0) return null;
	try {
		const parsed = new URL(raw.trim());
		if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
		return parsed.toString().replace(/\/+$/u, "");
	} catch {
		return null;
	}
}

function normalizeServerPath(raw) {
	if (typeof raw !== "string") return "";
	const trimmed = raw.trim().replace(/^\/+|\/+$/gu, "");
	if (trimmed.length === 0) return "";
	const segments = trimmed.split("/");
	if (segments.some((s) => s === "." || s === ".." || s.length === 0)) return null;
	return segments.join("/");
}

function resolveToken() {
	return (process.env.AUTORAG_EXT_SECRET_JUPYTER_TOKEN || process.env.JUPYTER_TOKEN || "").trim();
}

function statusToReason(status) {
	if (status === 401 || status === 403) return "auth";
	if (status === 429) return "rate-limited";
	if (status >= 500) return "unavailable";
	return "api-error";
}

function joinLines(value) {
	if (typeof value === "string") return value;
	if (Array.isArray(value)) return value.filter((item) => typeof item === "string").join("");
	return "";
}

function extractOutputText(outputs) {
	if (!Array.isArray(outputs)) return "";
	const chunks = [];
	for (const out of outputs) {
		if (!out || typeof out !== "object") continue;
		if (out.output_type === "stream") {
			const text = joinLines(out.text).trim();
			if (text) chunks.push(text);
		} else if (out.output_type === "execute_result" || out.output_type === "display_data") {
			const plain = joinLines(out.data?.["text/plain"]).trim();
			if (plain) chunks.push(plain);
		} else if (out.output_type === "error") {
			const ename = typeof out.ename === "string" ? out.ename : "Error";
			const evalue = typeof out.evalue === "string" ? out.evalue : "";
			chunks.push(`${ename}: ${evalue}`.trim());
		}
	}
	return chunks.join("\n").slice(0, 4000);
}

async function fetchContents(baseUrl, token, path, content) {
	const encodedPath = path
		.split("/")
		.filter((s) => s.length > 0)
		.map((s) => encodeURIComponent(s))
		.join("/");
	const url = `${baseUrl}/api/contents${encodedPath ? `/${encodedPath}` : ""}?content=${content ? "1" : "0"}`;
	const headers = { Accept: "application/json" };
	if (token.length > 0) headers.Authorization = `token ${token}`;
	const res = await fetch(url, { headers });
	if (!res.ok) {
		const tokenNote = token.length === 0 ? " (no token sent: JUPYTER_TOKEN is unset)" : "";
		return {
			ok: false,
			status: res.status,
			reason: statusToReason(res.status),
			message: `Jupyter Contents API ${res.status} for "${path || "/"}"${tokenNote}`,
		};
	}
	const model = await res.json();
	return { ok: true, model };
}

async function handleHealthcheck(config) {
	const baseUrl = parseBaseUrl(config.baseUrl);
	if (baseUrl === null) {
		writeResponse({ ok: false, reason: "not-configured", message: "config.baseUrl must be an http(s) URL" });
		return;
	}
	const root = normalizeServerPath(config.root ?? "");
	if (root === null) {
		writeResponse({ ok: false, reason: "not-configured", message: "config.root must not contain '.' or '..' segments" });
		return;
	}
	const res = await fetchContents(baseUrl, resolveToken(), root, false);
	if (!res.ok) {
		writeResponse({ ok: false, reason: res.reason, message: res.message });
		return;
	}
	writeResponse({ ok: true, message: `Connected to Jupyter Server at ${baseUrl}/${root}` });
}

async function handleFetch(config) {
	const baseUrl = parseBaseUrl(config.baseUrl);
	if (baseUrl === null) {
		writeResponse({ ok: false, reason: "not-configured", message: "config.baseUrl must be an http(s) URL" });
		return;
	}
	const root = normalizeServerPath(config.root ?? "");
	if (root === null) {
		writeResponse({ ok: false, reason: "not-configured", message: "config.root must not contain '.' or '..' segments" });
		return;
	}
	const token = resolveToken();
	const maxNotebooks = typeof config.maxNotebooks === "number" && config.maxNotebooks > 0 ? config.maxNotebooks : 500;
	const maxDepth = typeof config.maxDepth === "number" && config.maxDepth > 0 ? config.maxDepth : 8;

	const rootListing = await fetchContents(baseUrl, token, root, true);
	if (!rootListing.ok) {
		writeResponse({
			ok: false,
			reason: rootListing.status === 404 ? "not-configured" : rootListing.reason,
			message: rootListing.message,
		});
		return;
	}
	if (rootListing.model?.type !== "directory") {
		writeResponse({ ok: false, reason: "not-configured", message: `Root "${root}" is not a directory` });
		return;
	}

	const warnings = [];
	const notebookPaths = [];
	const queue = [{ model: rootListing.model, depth: 0 }];

	while (queue.length > 0 && notebookPaths.length < maxNotebooks) {
		const { model, depth } = queue.shift();
		const entries = Array.isArray(model.content) ? [...model.content].sort((a, b) => String(a.path ?? "").localeCompare(String(b.path ?? ""))) : [];
		for (const entry of entries) {
			const entryPath = typeof entry.path === "string" ? entry.path : "";
			if (!entryPath) continue;
			if (entry.type === "notebook") {
				if (notebookPaths.length < maxNotebooks) notebookPaths.push(entryPath);
				continue;
			}
			if (entry.type !== "directory") continue;
			if (depth + 1 > maxDepth) {
				warnings.push(`Skipped ${entryPath}: deeper than maxDepth ${maxDepth}`);
				continue;
			}
			const sub = await fetchContents(baseUrl, token, entryPath, true);
			if (!sub.ok) {
				if (sub.reason === "auth") {
					writeResponse({ ok: false, reason: "auth", message: sub.message });
					return;
				}
				warnings.push(sub.message);
				continue;
			}
			queue.push({ model: sub.model, depth: depth + 1 });
		}
	}

	const documents = [];
	for (const nbPath of notebookPaths) {
		const nb = await fetchContents(baseUrl, token, nbPath, true);
		if (!nb.ok) {
			if (nb.reason === "auth") {
				writeResponse({ ok: false, reason: "auth", message: nb.message });
				return;
			}
			warnings.push(nb.message);
			continue;
		}
		const cells = Array.isArray(nb.model?.content?.cells) ? nb.model.content.cells : [];
		const modifiedMs = typeof nb.model?.last_modified === "string" ? Date.parse(nb.model.last_modified) : NaN;
		for (let idx = 0; idx < cells.length; idx += 1) {
			const cell = cells[idx];
			const source = joinLines(cell?.source).trim();
			const outputs = extractOutputText(cell?.outputs);
			if (!source && !outputs) continue;
			const cellNum = idx + 1;
			const cellType = typeof cell?.cell_type === "string" ? cell.cell_type : "code";
			const body = [
				`# ${nbPath} (cell ${cellNum}, ${cellType})`,
				source,
				outputs ? `Output:\n${outputs}` : "",
			]
				.filter((s) => s.length > 0)
				.join("\n\n");
			documents.push({
				docId: `${nbPath}#cell-${cellNum}`,
				hierarchy: ["contents", ...nbPath.split("/"), "cells", String(cellNum)],
				title: `${nbPath} — Cell ${cellNum}`,
				content: body,
				...(Number.isFinite(modifiedMs) ? { publishedAt: modifiedMs } : {}),
				metadata: {
					notebookPath: nbPath,
					cellIndex: cellNum,
					cellType,
					url: `${baseUrl}/notebooks/${nbPath.split("/").map(encodeURIComponent).join("/")}`,
				},
			});
		}
	}

	writeResponse({
		ok: true,
		changed: true,
		documents,
		...(warnings.length > 0 ? { warnings } : {}),
	});
}

async function handlePreview(config, params) {
	const baseUrl = parseBaseUrl(config.baseUrl);
	const source = typeof params?.source === "string" ? params.source : "";
	if (baseUrl === null || source.length === 0) {
		writeResponse({ ok: true, preview: null });
		return;
	}
	writeResponse({
		ok: true,
		preview: {
			kind: "web",
			title: `Jupyter Notebook (${source})`,
			url: baseUrl,
			domain: new URL(baseUrl).hostname,
			excerpt: `Jupyter notebook cell reference: ${source}`,
		},
	});
}

try {
	const req = readRequest();
	const config = req.config && typeof req.config === "object" ? req.config : {};
	if (req.op === "healthcheck") await handleHealthcheck(config);
	else if (req.op === "fetch") await handleFetch(config);
	else if (req.op === "preview") await handlePreview(config, req.params);
	else writeResponse({ ok: false, reason: "invalid-data", message: `Unsupported op: ${String(req.op)}` });
} catch (error) {
	writeResponse({ ok: false, reason: "api-error", message: error instanceof Error ? error.message : String(error) });
}
