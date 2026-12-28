import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const args = process.argv.slice(2);
const sourceDir = resolve(args[0] ?? "examples/extensions");
const outDir = resolve(args[1] ?? "dist/extensions-registry");
const baseUrl = args[2] ?? "";

mkdirSync(join(outDir, "packages"), { recursive: true });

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
	extensions.push({
		id: manifest.id,
		version: manifest.version,
		kind: manifest.kind,
		title: manifest.title,
		description: manifest.description,
		author: manifest.author,
		license: manifest.license,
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
