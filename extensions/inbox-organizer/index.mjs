import { existsSync, mkdirSync, readFileSync, renameSync, statSync, writeFileSync } from "node:fs";
import { basename, dirname, extname, join } from "node:path";

const IMAGE_EXTS = new Set([".png", ".jpg", ".jpeg", ".webp", ".heic", ".gif"]);
const DOC_EXTS = new Set([".pdf", ".md", ".txt", ".docx", ".pptx", ".xlsx", ".hwp", ".hwpx"]);

function readPayload() {
	const raw = readFileSync(0, "utf8").trim();
	if (raw.length === 0) return { op: "action", paths: [], files: [], config: {} };
	return JSON.parse(raw);
}

function categoryFor(filePath) {
	const ext = extname(filePath).toLowerCase();
	if (IMAGE_EXTS.has(ext)) return "Images";
	if (DOC_EXTS.has(ext)) return "Documents";
	return "Other";
}

function uniqueDestPath(dir, name) {
	const ext = extname(name);
	const stem = name.slice(0, name.length - ext.length);
	let candidate = join(dir, name);
	for (let i = 2; existsSync(candidate); i += 1) {
		candidate = join(dir, `${stem}-${i}${ext}`);
	}
	return candidate;
}

function runWatch(payload) {
	const files = Array.isArray(payload.files) ? payload.files : [];
	const prefix =
		typeof payload.config?.folderPrefix === "string" && payload.config.folderPrefix.trim().length > 0
			? payload.config.folderPrefix.trim()
			: "Organized";
	const moved = [];
	for (const filePath of files) {
		if (typeof filePath !== "string" || !existsSync(filePath)) continue;
		const st = statSync(filePath);
		if (!st.isFile()) continue;
		const parent = dirname(filePath);
		if (parent.includes(`/${prefix}/`) || parent.endsWith(`/${prefix}`)) continue;
		const dt = new Date(st.mtimeMs);
		const month = `${dt.getFullYear()}-${String(dt.getMonth() + 1).padStart(2, "0")}`;
		const targetDir = join(parent, prefix, month, categoryFor(filePath));
		mkdirSync(targetDir, { recursive: true });
		const dest = uniqueDestPath(targetDir, basename(filePath));
		renameSync(filePath, dest);
		moved.push(`${filePath} -> ${dest}`);
	}
	process.stdout.write(moved.length > 0 ? `${moved.join("\n")}\n` : "No files moved.\n");
}

function summarizeFile(filePath) {
	const st = statSync(filePath);
	const name = basename(filePath);
	if (st.isDirectory()) return `- [folder] ${name}`;
	let words = 0;
	let headings = [];
	if (st.size <= 512 * 1024) {
		try {
			const text = readFileSync(filePath, "utf8");
			if (!text.includes("\0")) {
				words = text.trim().length === 0 ? 0 : text.trim().split(/\s+/u).length;
				headings = text
					.split(/\r?\n/u)
					.filter((line) => /^#{1,3}\s+/u.test(line))
					.slice(0, 5)
					.map((line) => line.replace(/^#+\s+/u, "").trim());
			}
		} catch {}
	}
	const headingSuffix = headings.length > 0 ? ` | headings: ${headings.join(", ")}` : "";
	return `- ${name} (${st.size} bytes, ${words} words${headingSuffix})`;
}

function runAction(payload) {
	const paths = Array.isArray(payload.paths) ? payload.paths.filter((p) => typeof p === "string") : [];
	const dryRun = payload.dryRun === true || process.env.AUTORAG_EXT_DRY_RUN === "1";
	const lines = ["# Document Outline & Inventory", ""];
	for (const p of paths) {
		if (!existsSync(p)) continue;
		lines.push(summarizeFile(p));
	}
	const report = `${lines.join("\n")}\n`;
	if (!dryRun && paths.length > 0) {
		const first = paths[0];
		const targetDir = existsSync(first) && statSync(first).isDirectory() ? first : dirname(first);
		const outPath = join(targetDir, "inventory-outline.md");
		writeFileSync(outPath, report, "utf8");
		process.stdout.write(`${report}\nSaved report -> ${outPath}\n`);
		return;
	}
	process.stdout.write(report);
}

const payload = readPayload();
if (payload.op === "watch") runWatch(payload);
else runAction(payload);
