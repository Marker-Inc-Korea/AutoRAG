import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { basename, extname, isAbsolute, join, normalize, relative, resolve } from "node:path";

const args = process.argv.slice(2);
const sourceDir = resolve(args[0] ?? "examples/extensions");
const outDir = resolve(args[1] ?? "dist/extensions-registry");
const baseUrl = args[2] ?? "";

const MAX_README_BYTES = 32 * 1024;
const ALLOWED_IMAGE_EXTS = new Set([".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"]);

mkdirSync(join(outDir, "packages"), { recursive: true });
mkdirSync(join(outDir, "assets"), { recursive: true });

function safeRelativeInside(extDir, relPath) {
	const trimmed = String(relPath ?? "").trim();
	if (!trimmed || isAbsolute(trimmed)) return null;
	const norm = normalize(trimmed);
	if (norm === ".." || norm.startsWith("../") || norm.startsWith("..\\")) return null;
	const full = resolve(extDir, norm);
	const rel = relative(extDir, full);
	if (rel.startsWith("..") || isAbsolute(rel)) return null;
	return full;
}

function publishAsset(extId, extDir, ref, fallbackName) {
	const trimmed = String(ref ?? "").trim();
	if (!trimmed) return undefined;
	if (/^https:\/\//iu.test(trimmed)) return trimmed;
	const full = safeRelativeInside(extDir, trimmed);
	if (!full || !existsSync(full) || !statSync(full).isFile()) return undefined;
	const ext = extname(full).toLowerCase();
	if (!ALLOWED_IMAGE_EXTS.has(ext)) return undefined;
	const destDir = join(outDir, "assets", extId);
	mkdirSync(destDir, { recursive: true });
	const fileName = basename(full) || `${fallbackName}${ext}`;
	copyFileSync(full, join(destDir, fileName));
	const relUrl = `./assets/${extId}/${fileName}`;
	return baseUrl ? `${baseUrl.replace(/\/+$/u, "")}/assets/${extId}/${fileName}` : relUrl;
}

function loadReadme(extDir, manifest) {
	const candidate = manifest.readme ? safeRelativeInside(extDir, manifest.readme) : join(extDir, "README.md");
	if (!candidate || !existsSync(candidate) || !statSync(candidate).isFile()) return undefined;
	const content = readFileSync(candidate, "utf8").trim();
	if (!content) return undefined;
	return content.length > MAX_README_BYTES ? content.slice(0, MAX_README_BYTES) : content;
}

const extensions = [];
for (const entry of readdirSync(sourceDir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
	if (!entry.isDirectory()) continue;
	const extDir = join(sourceDir, entry.name);
	const manifestPath = join(extDir, "extension.json");
	if (!existsSync(manifestPath)) continue;
	const manifest = JSON.parse(readFileSync(manifestPath, "utf8"));
	const archiveName = `${manifest.id}-${manifest.version}.tar.gz`;
	const archivePath = join(outDir, "packages", archiveName);
	execFileSync("tar", ["-czf", archivePath, "-C", extDir, "."]);
	const sha256 = createHash("sha256").update(readFileSync(archivePath)).digest("hex");
	const tarballUrl = baseUrl ? `${baseUrl.replace(/\/+$/u, "")}/packages/${archiveName}` : `./packages/${archiveName}`;
	const trustTier = manifest.author === "AutoRAG Official" ? "official" : "verified";
	const publishedAt = new Date().toISOString();

	const iconUrl = publishAsset(manifest.id, extDir, manifest.icon, "icon");
	const screenshots = [];
	if (Array.isArray(manifest.screenshots)) {
		for (const [idx, shot] of manifest.screenshots.slice(0, 8).entries()) {
			const src = typeof shot === "string" ? shot : shot?.src;
			const caption = typeof shot === "object" && shot !== null && typeof shot.caption === "string" ? shot.caption.trim() : undefined;
			const url = publishAsset(manifest.id, extDir, src, `screenshot-${idx + 1}`);
			if (url) screenshots.push({ url, ...(caption ? { caption } : {}) });
		}
	}
	const readme = loadReadme(extDir, manifest);

	extensions.push({
		id: manifest.id,
		version: manifest.version,
		kind: manifest.kind,
		title: manifest.title,
		description: manifest.description,
		author: manifest.author,
		license: manifest.license,
		...(iconUrl ? { iconUrl } : {}),
		...(screenshots.length > 0 ? { screenshots } : {}),
		...(readme ? { readme } : {}),
		trustTier,
		categories: manifest.categories ?? [],
		tags: manifest.tags ?? [],
		...(manifest.homepage ? { homepage: manifest.homepage } : {}),
		...(manifest.repository ? { repository: manifest.repository } : {}),
		...(manifest.minAutoragVersion ? { minAutoragVersion: manifest.minAutoragVersion } : {}),
		...(manifest.maxAutoragVersion ? { maxAutoragVersion: manifest.maxAutoragVersion } : {}),
		...(manifest.platforms ? { platforms: manifest.platforms } : {}),
		permissions: manifest.permissions,
		...(manifest.configSchema ? { configSchema: manifest.configSchema } : {}),
		...(manifest.datasource?.capabilities ? { capabilities: manifest.datasource.capabilities } : {}),
		tarballUrl,
		sha256,
		publishedAt,
		versions: [
			{
				version: manifest.version,
				...(manifest.minAutoragVersion ? { minAutoragVersion: manifest.minAutoragVersion } : {}),
				...(manifest.maxAutoragVersion ? { maxAutoragVersion: manifest.maxAutoragVersion } : {}),
				...(manifest.platforms ? { platforms: manifest.platforms } : {}),
				tarballUrl,
				sha256,
				publishedAt,
				permissions: manifest.permissions,
			},
		],
	});
}

const registry = {
	schemaVersion: 1,
	generatedAt: new Date().toISOString(),
	extensions,
};

writeFileSync(join(outDir, "registry.json"), `${JSON.stringify(registry, null, 2)}\n`, "utf8");
console.log(`Built extension registry (${extensions.length} extensions) -> ${join(outDir, "registry.json")}`);
