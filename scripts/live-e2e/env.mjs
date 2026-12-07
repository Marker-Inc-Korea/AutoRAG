import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";

export { tryLock } from "./lock.mjs";

const __dirname = fileURLToPath(new URL(".", import.meta.url));
const REPO_ROOT = resolve(__dirname, "..", "..");
const E2E_DIR = join(REPO_ROOT, ".autorag-e2e");

export const RUNNER_SCHEMA_VERSION = 1;


function gitHead() {
	const envSha = process.env.AUTORAG_LIVE_E2E_GIT_SHA;
	if (typeof envSha === "string" && envSha.length > 0) {
		return {
			sha: envSha,
			dirty: process.env.AUTORAG_LIVE_E2E_GIT_DIRTY === "true",
		};
	}
	const shaRun = spawnSync("git", ["rev-parse", "HEAD"], {
		encoding: "utf-8",
		cwd: REPO_ROOT,
	});
	if (shaRun.error !== undefined || shaRun.status !== 0) return { sha: "unknown", dirty: false };
	const sha = (shaRun.stdout ?? "").trim();
	if (sha.length === 0) return { sha: "unknown", dirty: false };
	const porcelainRun = spawnSync("git", ["status", "--porcelain"], {
		encoding: "utf-8",
		cwd: REPO_ROOT,
	});
	const dirty =
		porcelainRun.status === 0 ? ((porcelainRun.stdout ?? "").trim().length > 0) : true;
	return { sha, dirty };
}

function computeCorpusDigest(root) {
	const manifestPath = join(root, "corpus", "MANIFEST.json");
	if (!existsSync(manifestPath)) {
		return "no-manifest";
	}
	const raw = readFileSync(manifestPath, "utf-8");
	const manifest = JSON.parse(raw);

	const h = createHash("sha256");
	h.update(String(manifest.version ?? 0));
	if (Array.isArray(manifest.entries)) {
		for (const entry of manifest.entries) {
			h.update(entry.sha256 ?? "");
		}
	}
	return h.digest("hex");
}

export function buildEnv(root) {
	const rootReal = resolve(root);

	const autoragHome = join(E2E_DIR, "home");
	const autoragConfig = join(E2E_DIR, "config");
	const autoragWorkspace = join(E2E_DIR, "workspace");
	const autoragSearchPaths = join(rootReal, "corpus");
	const autoragMemory = join(E2E_DIR, "memory");

	const { sha: gitCommitSha, dirty: gitDirty } = gitHead();

	const fingerprint = {
		runnerSchemaVersion: RUNNER_SCHEMA_VERSION,
		corpusVersion: corpusVersion(rootReal),
		corpusDigest: computeCorpusDigest(rootReal),
		gitCommitSha,
		gitDirty,
		embeddingModel: "Qwen/Qwen3-Embedding-0.6B",
		embeddingDimension: 1024,
		embeddingService: "minsync:qwen3-embedding-0.6b",
		parserConfig: "default",
		minSyncConfig: "default",
	};

	return {
		root: rootReal,
		AUTORAG_HOME: autoragHome,
		AUTORAG_CONFIG: autoragConfig,
		AUTORAG_WORKSPACE: autoragWorkspace,
		AUTORAG_SEARCH_PATHS: autoragSearchPaths,
		AUTORAG_MEMORY_PATH: autoragMemory,
		globalHomeFallback: false,
		runnerSchemaVersion: RUNNER_SCHEMA_VERSION,
		fingerprint,
	};
}

function corpusVersion(root) {
	const manifestPath = join(root, "corpus", "MANIFEST.json");
	if (!existsSync(manifestPath)) {
		return 0;
	}
	const raw = readFileSync(manifestPath, "utf-8");
	const parsed = JSON.parse(raw);
	return parsed.version ?? 0;
}

const FINGERPRINT_DIR = join(E2E_DIR, "fingerprint");
const FINGERPRINT_STATE = join(FINGERPRINT_DIR, "state.json");

export function writeFingerprint(fp) {
	mkdirSync(FINGERPRINT_DIR, { recursive: true });
	writeFileSync(FINGERPRINT_STATE, JSON.stringify(fp, null, 2), "utf-8");
}

export function loadFingerprint() {
	if (!existsSync(FINGERPRINT_STATE)) {
		return null;
	}
	const raw = readFileSync(FINGERPRINT_STATE, "utf-8");
	if (raw.trim().length === 0) {
		throw new Error("live-e2e-fingerprint-mismatch: fingerprint/state.json is empty");
	}
	const parsed = JSON.parse(raw);
	if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
		throw new Error("live-e2e-fingerprint-mismatch: fingerprint/state.json is not a valid fingerprint object");
	}
	return parsed;
}


export function removeE2eState() {
	if (existsSync(E2E_DIR)) {
		try {
			rmSync(E2E_DIR, { recursive: true, force: true });
		} catch (e) {
			// On macOS APFS, rmSync may throw ENOTEMPTY if a subdirectory
			// was just created/deleted by a concurrent process.  Retry once.
			try {
				rmSync(E2E_DIR, { recursive: true, force: true });
			} catch {}
		}
	}
}