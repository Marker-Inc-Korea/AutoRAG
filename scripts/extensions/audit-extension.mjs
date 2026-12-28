import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { extname, isAbsolute, join, normalize, relative, resolve } from "node:path";

const EXTENSION_ID_PATTERN = /^[a-z0-9][a-z0-9-]{1,63}$/u;
const MAX_FILE_BYTES = 512 * 1024;
const MAX_TOTAL_BYTES = 2 * 1024 * 1024;
const MAX_LINE_LENGTH = 2_000;
const BINARY_EXTS = new Set([".exe", ".dll", ".so", ".dylib", ".node", ".wasm", ".bin", ".o", ".a", ".pyc"]);
const CODE_EXTS = new Set([".js", ".mjs", ".cjs", ".ts", ".mts", ".cts", ".py", ".sh"]);
const IGNORED_NAMES = new Set([".DS_Store", "Thumbs.db", ".git"]);

const NETWORK_PATTERNS = [
	/\bfetch\s*\(/u,
	/\bnode:(?:http|https|http2|net|tls|dgram)\b/u,
	/from\s+["'](?:http|https|http2|net|tls|dgram|undici|axios|node-fetch|got)["']/u,
	/require\s*\(\s*["'](?:http|https|http2|net|tls|dgram|undici|axios|node-fetch|got)["']\s*\)/u,
	/\bnew\s+WebSocket\s*\(/u,
	/\b(?:urllib|requests|httpx|aiohttp|socket)\b/u,
];

const FS_IMPORT_PATTERNS = [
	/\bnode:fs(?:\/promises)?\b/u,
	/from\s+["']fs(?:\/promises)?["']/u,
	/require\s*\(\s*["']fs(?:\/promises)?["']\s*\)/u,
];

const FORBIDDEN_PATTERNS = [
	{ label: "dynamic eval", pattern: /\beval\s*\(/u },
	{ label: "Function constructor", pattern: /\bnew\s+Function\s*\(/u },
	{ label: "SSH directory access", pattern: /[~/$]\.?ssh\b|\/\.ssh\b/u },
	{ label: "AWS credentials path", pattern: /\/\.aws\b/u },
	{ label: "macOS keychain file path", pattern: /login\.keychain|keychain-db/iu },
];

function isExecutableBinary(buf) {
	if (buf.length < 4) return false;
	if (buf[0] === 0x7f && buf[1] === 0x45 && buf[2] === 0x4c && buf[3] === 0x46) return true;
	if (buf[0] === 0x4d && buf[1] === 0x5a) return true;
	const magic = buf.readUInt32BE(0);
	return magic === 0xfeedface || magic === 0xfeedfacf || magic === 0xcafebabe || magic === 0xcffaedfe || magic === 0xcefaedfe;
}

function collectFiles(root) {
	const files = [];
	const walk = (dir) => {
		for (const entry of readdirSync(dir, { withFileTypes: true })) {
			if (IGNORED_NAMES.has(entry.name)) continue;
			const full = join(dir, entry.name);
			if (entry.isSymbolicLink()) {
				files.push({ full, rel: relative(root, full), isSymlink: true, size: 0 });
				continue;
			}
			if (entry.isDirectory()) {
				walk(full);
			} else if (entry.isFile()) {
				const st = statSync(full);
				files.push({ full, rel: relative(root, full), isSymlink: false, size: st.size });
			}
		}
	};
	walk(root);
	return files;
}

function isSafeRelativeRef(extDir, ref) {
	const trimmed = String(ref ?? "").trim();
	if (trimmed.length === 0) return false;
	if (/^https:\/\//iu.test(trimmed)) return true;
	if (isAbsolute(trimmed)) return false;
	const norm = normalize(trimmed);
	if (norm === ".." || norm.startsWith("../") || norm.startsWith("..\\")) return false;
	const full = resolve(extDir, norm);
	const rel = relative(extDir, full);
	return !rel.startsWith("..") && !isAbsolute(rel);
}

function usesNonStdinFs(source) {
	const hasFs = FS_IMPORT_PATTERNS.some((re) => re.test(source));
	if (!hasFs) return false;
	const withoutStdinRead = source
		.replace(/import\s*\{\s*readFileSync\s*\}\s*from\s*["'](?:node:)?fs["']\s*;?/gu, "")
		.replace(/\breadFileSync\s*\(\s*0\b/gu, "");
	return /\b(?:readFileSync|writeFileSync|appendFileSync|readdirSync|mkdirSync|rmSync|unlinkSync|copyFileSync|renameSync|openSync|createReadStream|createWriteStream|readFile|writeFile|readdir|mkdir|rm|unlink)\s*\(/u.test(
		withoutStdinRead,
	);
}

function auditExtensionDir(extDir) {
	const errors = [];
	const manifestPath = join(extDir, "extension.json");
	if (!existsSync(manifestPath)) {
		return [`Missing extension.json in ${extDir}`];
	}

	let manifest;
	try {
		manifest = JSON.parse(readFileSync(manifestPath, "utf8"));
	} catch (error) {
		return [`Invalid JSON in extension.json: ${error instanceof Error ? error.message : String(error)}`];
	}

	if (typeof manifest.id !== "string" || !EXTENSION_ID_PATTERN.test(manifest.id)) {
		errors.push(`Invalid manifest.id: ${String(manifest.id)}`);
	}
	if (typeof manifest.version !== "string" || !/^\d+\.\d+\.\d+/u.test(manifest.version)) {
		errors.push(`Invalid manifest.version: ${String(manifest.version)}`);
	}
	if (!manifest.permissions || typeof manifest.permissions !== "object") {
		errors.push("Missing manifest.permissions");
	}
	if (manifest.icon !== undefined && !isSafeRelativeRef(extDir, manifest.icon)) {
		errors.push(`Unsafe manifest.icon path: ${String(manifest.icon)}`);
	}
	if (manifest.readme !== undefined && !isSafeRelativeRef(extDir, manifest.readme)) {
		errors.push(`Unsafe manifest.readme path: ${String(manifest.readme)}`);
	}
	if (Array.isArray(manifest.screenshots)) {
		for (const shot of manifest.screenshots) {
			const src = typeof shot === "string" ? shot : shot?.src;
			if (!isSafeRelativeRef(extDir, src)) {
				errors.push(`Unsafe screenshot src: ${String(src)}`);
			}
		}
	}

	const networkNone = manifest.permissions?.network === "none";
	const fsNone = manifest.permissions?.filesystem === "none";
	const files = collectFiles(extDir);
	let totalBytes = 0;

	for (const file of files) {
		if (file.isSymlink) {
			errors.push(`Symlinks are not allowed in extensions: ${file.rel}`);
			continue;
		}
		totalBytes += file.size;
		if (file.size > MAX_FILE_BYTES) {
			errors.push(`File exceeds 512 KB limit (${file.size} bytes): ${file.rel}`);
		}
		const ext = extname(file.rel).toLowerCase();
		if (BINARY_EXTS.has(ext)) {
			errors.push(`Compiled binary files are not allowed: ${file.rel}`);
			continue;
		}
		if (file.rel.toLowerCase().endsWith(".min.js") || file.rel.toLowerCase().endsWith(".min.mjs")) {
			errors.push(`Minified JavaScript is not allowed (submit readable source): ${file.rel}`);
			continue;
		}
		const buf = readFileSync(file.full);
		if (isExecutableBinary(buf)) {
			errors.push(`Executable binary detected: ${file.rel}`);
			continue;
		}
		if (!CODE_EXTS.has(ext)) continue;

		const source = buf.toString("utf8");
		const lines = source.split(/\r?\n/u);
		const longLineIdx = lines.findIndex((line) => line.length > MAX_LINE_LENGTH);
		if (longLineIdx >= 0) {
			errors.push(`Obfuscated or minified code detected (line ${longLineIdx + 1} > ${MAX_LINE_LENGTH} chars): ${file.rel}`);
		}
		for (const rule of FORBIDDEN_PATTERNS) {
			if (rule.pattern.test(source)) {
				errors.push(`Forbidden pattern (${rule.label}) in ${file.rel}`);
			}
		}
		if (networkNone && NETWORK_PATTERNS.some((re) => re.test(source))) {
			errors.push(`Network call found in ${file.rel} while permissions.network is "none"`);
		}
		if (fsNone && usesNonStdinFs(source)) {
			errors.push(`Filesystem access found in ${file.rel} while permissions.filesystem is "none"`);
		}
	}

	if (totalBytes > MAX_TOTAL_BYTES) {
		errors.push(`Total extension size exceeds 2 MB limit (${totalBytes} bytes)`);
	}

	return errors;
}

const rawTargets = process.argv.slice(2);
let targets = [];
if (rawTargets.length === 0) {
	const root = resolve("extensions");
	if (existsSync(root)) {
		targets = readdirSync(root, { withFileTypes: true })
			.filter((d) => d.isDirectory() && existsSync(join(root, d.name, "extension.json")))
			.map((d) => join(root, d.name))
			.sort();
	}
} else {
	targets = rawTargets.map((t) => resolve(t));
}

if (targets.length === 0) {
	console.error("No extension directories found to audit.");
	process.exit(1);
}

let failed = 0;
for (const dir of targets) {
	const errors = auditExtensionDir(dir);
	if (errors.length === 0) {
		console.log(`PASS ${dir}`);
	} else {
		failed += 1;
		console.error(`FAIL ${dir}`);
		for (const err of errors) console.error(`  - ${err}`);
	}
}

if (failed > 0) process.exit(1);
console.log(`Audited ${targets.length} extension(s) cleanly.`);
