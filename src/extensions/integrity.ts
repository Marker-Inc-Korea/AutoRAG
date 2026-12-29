import { createHash } from "node:crypto";
import { lstatSync, readdirSync, readFileSync } from "node:fs";
import { join, relative, sep } from "node:path";

const IGNORED_NAMES = new Set([".DS_Store", "Thumbs.db", ".git"]);

export function sha256Buffer(data: Buffer | Uint8Array | string): string {
	return createHash("sha256").update(data).digest("hex");
}

export function sha256File(filePath: string): string {
	return sha256Buffer(readFileSync(filePath));
}

export function normalizeSha256(raw: string): string {
	return raw
		.trim()
		.replace(/^sha256:/iu, "")
		.toLowerCase();
}

export function verifyBufferSha256(data: Buffer | Uint8Array, expected: string): boolean {
	const normalized = normalizeSha256(expected);
	if (!/^[a-f0-9]{64}$/u.test(normalized)) return false;
	return sha256Buffer(data) === normalized;
}

function walkFilesDeterministic(root: string, current: string, out: string[]): void {
	const entries = readdirSync(current, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
	for (const entry of entries) {
		if (IGNORED_NAMES.has(entry.name)) continue;
		const fullPath = join(current, entry.name);
		const stat = lstatSync(fullPath);
		if (stat.isSymbolicLink()) continue;
		if (stat.isDirectory()) {
			walkFilesDeterministic(root, fullPath, out);
		} else if (stat.isFile()) {
			out.push(fullPath);
		}
	}
}

export function computeDirectoryIntegrity(dirPath: string): string {
	const files: string[] = [];
	walkFilesDeterministic(dirPath, dirPath, files);
	const hash = createHash("sha256");
	for (const file of files) {
		const relPosix = relative(dirPath, file).split(sep).join("/");
		const content = readFileSync(file);
		hash.update(`file:${relPosix}:${content.byteLength}\n`);
		hash.update(content);
		hash.update("\n");
	}
	return `sha256:${hash.digest("hex")}`;
}

export function verifyDirectoryIntegrity(dirPath: string, expected: string): boolean {
	const normalizedExpected = expected.trim().toLowerCase();
	const actual = computeDirectoryIntegrity(dirPath).toLowerCase();
	if (normalizedExpected.startsWith("sha256:")) {
		return actual === normalizedExpected;
	}
	return actual === `sha256:${normalizedExpected}`;
}
