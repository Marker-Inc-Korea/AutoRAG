import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { chmodSync, copyFileSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const SHA256_HEX_PATTERN = /^[a-f0-9]{64}$/u;
const RELEASE_API_BASE = "https://api.github.com/repos/NomaDamas/MinSync/releases/tags";

export function targetTripleForArch(arch) {
	switch (arch) {
		case "amd64":
		case "x64":
			return "x86_64-unknown-linux-gnu";
		case "arm64":
		case "aarch64":
			return "aarch64-unknown-linux-gnu";
		default:
			throw new Error(`Unsupported Linux architecture for MinSync: ${arch}`);
	}
}

function parseSha256Digest(digest) {
	if (typeof digest !== "string" || !digest.startsWith("sha256:")) return undefined;
	const hex = digest.slice("sha256:".length).toLowerCase();
	return SHA256_HEX_PATTERN.test(hex) ? hex : undefined;
}

export function selectLinuxReleaseAsset(release, arch, overrideSha256 = "") {
	const target = targetTripleForArch(arch);
	const assets = Array.isArray(release?.assets) ? release.assets : [];
	const match = assets.find(
		(asset) =>
			typeof asset?.name === "string" &&
			typeof asset?.browser_download_url === "string" &&
			asset.name.includes(target) &&
			asset.name.endsWith(".tar.gz"),
	);
	if (match === undefined) {
		throw new Error(`No MinSync ${release?.tag_name ?? "release"} asset found for ${target}`);
	}
	const trimmedOverride = overrideSha256.trim().toLowerCase();
	const sha256 =
		trimmedOverride.length > 0
			? SHA256_HEX_PATTERN.test(trimmedOverride)
				? trimmedOverride
				: undefined
			: parseSha256Digest(match.digest);
	if (sha256 === undefined) {
		throw new Error(`MinSync asset ${match.name} is missing a valid sha256 digest`);
	}
	return {
		name: match.name,
		downloadUrl: match.browser_download_url,
		sha256,
	};
}

export async function installMinSyncRelease({
	version,
	arch,
	destination = "/usr/local/bin/minsync",
	overrideSha256 = "",
	token = "",
	fetchImpl = fetch,
}) {
	const cleanVersion = (version ?? "").trim().replace(/^v/u, "");
	if (cleanVersion.length === 0) {
		throw new Error(
			'MINSYNC_VERSION build arg is required (run via "make qa-image" or pass --build-arg MINSYNC_VERSION=<version>)',
		);
	}
	const headers = {
		Accept: "application/vnd.github+json",
		"User-Agent": "AutoRAG-QA-Docker",
		...(token.trim().length > 0 ? { Authorization: `Bearer ${token.trim()}` } : {}),
	};
	const releaseUrl = `${RELEASE_API_BASE}/v${cleanVersion}`;
	const metaResponse = await fetchImpl(releaseUrl, { headers });
	if (!metaResponse.ok) {
		throw new Error(`Failed to fetch MinSync release metadata (${metaResponse.status}): ${releaseUrl}`);
	}
	const release = await metaResponse.json();
	const asset = selectLinuxReleaseAsset(release, arch, overrideSha256);

	const downloadResponse = await fetchImpl(asset.downloadUrl, {
		headers: { "User-Agent": "AutoRAG-QA-Docker" },
	});
	if (!downloadResponse.ok) {
		throw new Error(`Failed to download MinSync asset (${downloadResponse.status}): ${asset.downloadUrl}`);
	}
	const archiveBytes = Buffer.from(await downloadResponse.arrayBuffer());
	const actualSha256 = createHash("sha256").update(archiveBytes).digest("hex");
	if (actualSha256 !== asset.sha256) {
		throw new Error(`MinSync asset sha256 mismatch: expected ${asset.sha256}, got ${actualSha256}`);
	}

	const workDir = mkdtempSync(join(tmpdir(), "autorag-minsync-"));
	try {
		const archivePath = join(workDir, asset.name);
		writeFileSync(archivePath, archiveBytes);
		const extract = spawnSync("tar", ["-xzf", archivePath, "-C", workDir, "minsync"], { encoding: "utf8" });
		if (extract.error !== undefined) throw extract.error;
		if (extract.status !== 0) {
			throw new Error(`Failed to extract minsync from ${asset.name}: ${extract.stderr ?? ""}`);
		}
		copyFileSync(join(workDir, "minsync"), destination);
		chmodSync(destination, 0o755);
	} finally {
		rmSync(workDir, { recursive: true, force: true });
	}
	return { version: cleanVersion, asset: asset.name, destination, sha256: actualSha256 };
}

const isDirectRun =
	process.argv[1] !== undefined && fileURLToPath(import.meta.url) === resolve(process.argv[1]);
if (isDirectRun) {
	installMinSyncRelease({
		version: process.env.MINSYNC_VERSION ?? "",
		arch: process.env.TARGETARCH?.trim() || process.arch,
		overrideSha256: process.env.MINSYNC_SHA256 ?? "",
		token: process.env.GITHUB_TOKEN ?? "",
	})
		.then((installed) => {
			console.log(`Installed minsync ${installed.version} (${installed.asset}) to ${dirname(installed.destination)}`);
		})
		.catch((error) => {
			console.error(error instanceof Error ? error.message : String(error));
			process.exitCode = 1;
		});
}
