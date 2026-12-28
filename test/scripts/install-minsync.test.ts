import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
	installMinSyncRelease,
	selectLinuxReleaseAsset,
	targetTripleForArch,
} from "../../scripts/ci/install-minsync.mjs";

function makeMinSyncTarball(workDir: string, body: string): { readonly bytes: Buffer; readonly sha256: string } {
	const binPath = join(workDir, "minsync");
	const archivePath = join(workDir, "minsync.tar.gz");
	writeFileSync(binPath, body, { mode: 0o755 });
	const tar = spawnSync("tar", ["-czf", archivePath, "-C", workDir, "minsync"], { encoding: "utf8" });
	if (tar.status !== 0) throw new Error(tar.stderr || "tar failed");
	const bytes = readFileSync(archivePath);
	const sha256 = createHash("sha256").update(bytes).digest("hex");
	return { bytes, sha256 };
}

describe("install-minsync", () => {
	it("maps supported Linux architectures to Rust target triples", () => {
		expect(targetTripleForArch("amd64")).toBe("x86_64-unknown-linux-gnu");
		expect(targetTripleForArch("x64")).toBe("x86_64-unknown-linux-gnu");
		expect(targetTripleForArch("arm64")).toBe("aarch64-unknown-linux-gnu");
		expect(targetTripleForArch("aarch64")).toBe("aarch64-unknown-linux-gnu");
		expect(() => targetTripleForArch("riscv64")).toThrow("Unsupported Linux architecture");
	});

	it("selects the matching Linux asset and validates its sha256 digest", () => {
		const amd64Hash = "a".repeat(64);
		const arm64Hash = "b".repeat(64);
		const release = {
			tag_name: "v0.8.3",
			assets: [
				{
					name: "minsync-v0.8.3-x86_64-unknown-linux-gnu.tar.gz",
					browser_download_url: "https://example.test/amd64.tar.gz",
					digest: `sha256:${amd64Hash}`,
				},
				{
					name: "minsync-v0.8.3-aarch64-unknown-linux-gnu.tar.gz",
					browser_download_url: "https://example.test/arm64.tar.gz",
					digest: `sha256:${arm64Hash}`,
				},
			],
		};
		expect(selectLinuxReleaseAsset(release, "amd64")).toEqual({
			name: "minsync-v0.8.3-x86_64-unknown-linux-gnu.tar.gz",
			downloadUrl: "https://example.test/amd64.tar.gz",
			sha256: amd64Hash,
		});
		expect(selectLinuxReleaseAsset(release, "arm64")).toEqual({
			name: "minsync-v0.8.3-aarch64-unknown-linux-gnu.tar.gz",
			downloadUrl: "https://example.test/arm64.tar.gz",
			sha256: arm64Hash,
		});
		expect(() =>
			selectLinuxReleaseAsset(
				{
					tag_name: "v0.8.3",
					assets: [
						{
							name: "minsync-v0.8.3-x86_64-unknown-linux-gnu.tar.gz",
							browser_download_url: "https://example.test/amd64.tar.gz",
						},
					],
				},
				"amd64",
			),
		).toThrow("missing a valid sha256 digest");
	});

	it("downloads, verifies sha256, and installs the binary from the release tag", async () => {
		const temp = mkdtempSync(join(tmpdir(), "autorag-install-minsync-test-"));
		try {
			const tarball = makeMinSyncTarball(temp, "#!/bin/sh\necho minsync 0.8.3\n");
			const destination = join(temp, "installed-minsync");
			const requestedUrls: string[] = [];
			const fetchImpl: typeof fetch = async (input) => {
				const url = String(input);
				requestedUrls.push(url);
				if (url.endsWith("/tags/v0.8.3")) {
					return new Response(
						JSON.stringify({
							tag_name: "v0.8.3",
							assets: [
								{
									name: "minsync-v0.8.3-x86_64-unknown-linux-gnu.tar.gz",
									browser_download_url:
										"https://downloads.example/minsync-v0.8.3-x86_64-unknown-linux-gnu.tar.gz",
									digest: `sha256:${tarball.sha256}`,
								},
							],
						}),
						{ status: 200, headers: { "content-type": "application/json" } },
					);
				}
				return new Response(new Uint8Array(tarball.bytes), { status: 200 });
			};

			const result = await installMinSyncRelease({
				version: "0.8.3",
				arch: "amd64",
				destination,
				fetchImpl,
			});

			expect(result).toEqual({
				version: "0.8.3",
				asset: "minsync-v0.8.3-x86_64-unknown-linux-gnu.tar.gz",
				destination,
				sha256: tarball.sha256,
			});
			expect(requestedUrls).toEqual([
				"https://api.github.com/repos/NomaDamas/MinSync/releases/tags/v0.8.3",
				"https://downloads.example/minsync-v0.8.3-x86_64-unknown-linux-gnu.tar.gz",
			]);
			expect(readFileSync(destination, "utf8")).toContain("minsync 0.8.3");
			if (process.platform !== "win32") expect(statSync(destination).mode & 0o111).not.toBe(0);
		} finally {
			rmSync(temp, { recursive: true, force: true });
		}
	});

	it("rejects empty versions and sha256 mismatches without writing destination", async () => {
		const temp = mkdtempSync(join(tmpdir(), "autorag-install-minsync-bad-"));
		try {
			const destination = join(temp, "installed-minsync");
			await expect(installMinSyncRelease({ version: "   ", arch: "amd64", destination })).rejects.toThrow(
				"MINSYNC_VERSION build arg is required",
			);

			const tarball = makeMinSyncTarball(temp, "binary-content");
			const fetchImpl: typeof fetch = async (input) => {
				const url = String(input);
				if (url.endsWith("/tags/v0.8.3")) {
					return new Response(
						JSON.stringify({
							tag_name: "v0.8.3",
							assets: [
								{
									name: "minsync-v0.8.3-x86_64-unknown-linux-gnu.tar.gz",
									browser_download_url: "https://downloads.example/minsync.tar.gz",
									digest: `sha256:${"f".repeat(64)}`,
								},
							],
						}),
						{ status: 200 },
					);
				}
				return new Response(new Uint8Array(tarball.bytes), { status: 200 });
			};
			await expect(
				installMinSyncRelease({ version: "0.8.3", arch: "amd64", destination, fetchImpl }),
			).rejects.toThrow("sha256 mismatch");
			expect(existsSync(destination)).toBe(false);
		} finally {
			rmSync(temp, { recursive: true, force: true });
		}
	});
});
