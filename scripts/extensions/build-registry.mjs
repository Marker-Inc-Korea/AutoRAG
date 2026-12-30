import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { basename, extname, isAbsolute, join, normalize, relative, resolve } from "node:path";

const rawArgs = process.argv.slice(2);
const flat = rawArgs.includes("--flat");
const positional = rawArgs.filter((arg) => arg !== "--flat");
const sourceDir = resolve(positional[0] ?? "extensions");
const outDir = resolve(positional[1] ?? "dist/extensions-registry");
const baseUrl = (positional[2] ?? "").replace(/\/+$/u, "");

const MAX_README_BYTES = 32 * 1024;
const MAX_INLINE_ICON_BYTES = 32 * 1024;
const IMAGE_MIME_BY_EXT = {
	".png": "image/png",
	".jpg": "image/jpeg",
	".jpeg": "image/jpeg",
	".webp": "image/webp",
	".gif": "image/gif",
	".svg": "image/svg+xml",
};

mkdirSync(outDir, { recursive: true });
if (!flat) {
	mkdirSync(join(outDir, "packages"), { recursive: true });
	mkdirSync(join(outDir, "assets"), { recursive: true });
}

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

function publishAsset(extId, extDir, ref, fallbackName, inlineSmallFlat = false) {
	const trimmed = String(ref ?? "").trim();
	if (!trimmed) return undefined;
	if (/^https:\/\//iu.test(trimmed)) return trimmed;
	const full = safeRelativeInside(extDir, trimmed);
	if (!full || !existsSync(full) || !statSync(full).isFile()) return undefined;
	const ext = extname(full).toLowerCase();
	const mime = IMAGE_MIME_BY_EXT[ext];
	if (!mime) return undefined;
	const fileName = basename(full) || `${fallbackName}${ext}`;
	if (flat) {
		const flatName = `${extId}-${fileName}`;
		copyFileSync(full, join(outDir, flatName));
		if (inlineSmallFlat) {
			const size = statSync(full).size;
			if (size > 0 && size <= MAX_INLINE_ICON_BYTES) {
				return `data:${mime};base64,${readFileSync(full).toString("base64")}`;
			}
		}
		return baseUrl ? `${baseUrl}/${flatName}` : `./${flatName}`;
	}
	const destDir = join(outDir, "assets", extId);
	mkdirSync(destDir, { recursive: true });
	copyFileSync(full, join(destDir, fileName));
	return baseUrl ? `${baseUrl}/assets/${extId}/${fileName}` : `./assets/${extId}/${fileName}`;
}

function loadReadme(extDir, manifest) {
	const candidate = manifest.readme ? safeRelativeInside(extDir, manifest.readme) : join(extDir, "README.md");
	if (!candidate || !existsSync(candidate) || !statSync(candidate).isFile()) return undefined;
	const content = readFileSync(candidate, "utf8").trim();
	if (!content) return undefined;
	return content.length > MAX_README_BYTES ? content.slice(0, MAX_README_BYTES) : content;
}

function loadRevoked(rootDir) {
	const revokedPath = join(rootDir, "revoked.json");
	if (!existsSync(revokedPath)) return [];
	const parsed = JSON.parse(readFileSync(revokedPath, "utf8"));
	const list = Array.isArray(parsed) ? parsed : Array.isArray(parsed?.revoked) ? parsed.revoked : [];
	return list.filter(
		(entry) =>
			entry &&
			typeof entry === "object" &&
			typeof entry.id === "string" &&
			entry.id.trim().length > 0 &&
			typeof entry.reason === "string" &&
			entry.reason.trim().length > 0 &&
			(entry.versions === "*" || (Array.isArray(entry.versions) && entry.versions.length > 0)),
	);
}

const extensions = [];
for (const entry of readdirSync(sourceDir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
	if (!entry.isDirectory()) continue;
	const extDir = join(sourceDir, entry.name);
	const manifestPath = join(extDir, "extension.json");
	if (!existsSync(manifestPath)) continue;
	const manifest = JSON.parse(readFileSync(manifestPath, "utf8"));
	const archiveName = `${manifest.id}-${manifest.version}.tar.gz`;
	const archivePath = flat ? join(outDir, archiveName) : join(outDir, "packages", archiveName);
	execFileSync("tar", ["-czf", archivePath, "-C", extDir, "."]);
	const sha256 = createHash("sha256").update(readFileSync(archivePath)).digest("hex");
	const tarballUrl = flat
		? baseUrl
			? `${baseUrl}/${archiveName}`
			: `./${archiveName}`
		: baseUrl
			? `${baseUrl}/packages/${archiveName}`
			: `./packages/${archiveName}`;
	const trustTier = manifest.author === "AutoRAG Official" ? "official" : "verified";
	const publishedAt = new Date().toISOString();

	const iconUrl = publishAsset(manifest.id, extDir, manifest.icon, "icon", true);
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

const revoked = loadRevoked(sourceDir);
const registry = {
	schemaVersion: 1,
	generatedAt: new Date().toISOString(),
	extensions,
	...(revoked.length > 0 ? { revoked } : { revoked: [] }),
};

writeFileSync(join(outDir, "registry.json"), `${JSON.stringify(registry, null, 2)}\n`, "utf8");
console.log(`Built extension registry (${extensions.length} extensions, ${revoked.length} revoked) -> ${join(outDir, "registry.json")}`);
