import {
	copyFileSync,
	cpSync,
	existsSync,
	lstatSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	rmSync,
	statSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, relative, resolve, sep } from "node:path";
import { sha256File, verifyDirectoryIntegrity } from "./integrity.ts";
import { loadInstalledExtensionEntries } from "./loader.ts";
import { runExtensionSubprocess } from "./sandbox.ts";
import { createExtensionSecretManager, type ExtensionSecretManager } from "./secrets.ts";
import {
	type ActionAutomationSpec,
	EXTENSION_PROTOCOL_VERSION,
	type ExtensionManifest,
	type InstalledExtensionRecord,
} from "./types.ts";

export interface InstalledActionExtensionEntry {
	readonly extensionId: string;
	readonly extensionTitle: string;
	readonly extensionVersion: string;
	readonly qualifiedId: string;
	readonly action: ActionAutomationSpec;
	readonly manifest: ExtensionManifest;
	readonly record: InstalledExtensionRecord;
}

export function qualifiedExtensionActionId(extensionId: string, actionId: string): string {
	return `ext:${extensionId}:${actionId}`;
}

export function parseQualifiedExtensionActionId(
	qualifiedId: string,
): { readonly extensionId: string; readonly actionId: string } | null {
	if (!qualifiedId.startsWith("ext:")) return null;
	const rest = qualifiedId.slice(4);
	const colon = rest.indexOf(":");
	if (colon <= 0 || colon === rest.length - 1) return null;
	return { extensionId: rest.slice(0, colon), actionId: rest.slice(colon + 1) };
}

export function listInstalledExtensionActions(
	options: { readonly env?: NodeJS.ProcessEnv; readonly home?: string } = {},
): readonly InstalledActionExtensionEntry[] {
	const entries = loadInstalledExtensionEntries(options);
	const out: InstalledActionExtensionEntry[] = [];
	for (const entry of entries) {
		if (entry.status !== "ready" || entry.manifest?.automations?.actions === undefined) continue;
		for (const action of entry.manifest.automations.actions) {
			out.push({
				extensionId: entry.manifest.id,
				extensionTitle: entry.manifest.title,
				extensionVersion: entry.manifest.version,
				qualifiedId: qualifiedExtensionActionId(entry.manifest.id, action.id),
				action,
				manifest: entry.manifest,
				record: entry.record,
			});
		}
	}
	return out;
}

function interpolateConfig(text: string, config: Readonly<Record<string, unknown>>): string {
	return text.replace(/\{\{config\.([A-Za-z0-9_.-]+)\}\}/gu, (_match, key: string) => {
		const value = config[key];
		if (value === undefined || value === null) return "";
		return Array.isArray(value) ? value.join(", ") : String(value);
	});
}

export function resolveExtensionActionPrompt(entry: InstalledActionExtensionEntry): string {
	const agent = entry.action.agent;
	if (agent === undefined) return "";
	const parts: string[] = [];
	if (agent.skillFile !== undefined) {
		const skillPath = join(entry.record.installPath, agent.skillFile);
		if (existsSync(skillPath)) {
			parts.push(readFileSync(skillPath, "utf8").trim());
		}
	}
	if (agent.prompt !== undefined) {
		parts.push(agent.prompt.trim());
	}
	return interpolateConfig(parts.join("\n\n").trim(), entry.record.config);
}

export interface RunExtensionActionOptions {
	readonly extensionId: string;
	readonly actionId: string;
	readonly paths: readonly string[];
	readonly dryRun?: boolean;
	readonly env?: NodeJS.ProcessEnv;
	readonly home?: string;
	readonly secrets?: ExtensionSecretManager;
	readonly signal?: AbortSignal;
	readonly timeoutMs?: number;
	readonly requireOsSandbox?: boolean;
}

export interface RunExtensionActionResult {
	readonly ok: boolean;
	readonly mode: "script" | "agent";
	readonly extensionId: string;
	readonly actionId: string;
	readonly exitCode: number | null;
	readonly timedOut: boolean;
	readonly durationMs: number;
	readonly output: string;
	readonly stderr: string;
	readonly resolvedPrompt?: string;
	readonly error?: string;
}

function writableDirsForTargets(paths: readonly string[]): string[] {
	const dirs = new Set<string>();
	for (const p of paths) {
		const abs = resolve(p);
		try {
			if (existsSync(abs) && statSync(abs).isDirectory()) {
				dirs.add(abs);
			} else {
				dirs.add(dirname(abs));
			}
		} catch {
			dirs.add(dirname(abs));
		}
	}
	return [...dirs];
}

export async function runExtensionAction(options: RunExtensionActionOptions): Promise<RunExtensionActionResult> {
	const startedAt = Date.now();
	const actions = listInstalledExtensionActions({ env: options.env, home: options.home });
	const found = actions.find(
		(item) => item.extensionId === options.extensionId && item.action.id === options.actionId,
	);
	if (found === undefined) {
		return {
			ok: false,
			mode: "script",
			extensionId: options.extensionId,
			actionId: options.actionId,
			exitCode: null,
			timedOut: false,
			durationMs: Date.now() - startedAt,
			output: "",
			stderr: "",
			error: `Action "${options.actionId}" not found in enabled extension "${options.extensionId}"`,
		};
	}

	if (found.record.source.type !== "local" && found.record.integrity.length > 0) {
		if (!verifyDirectoryIntegrity(found.record.installPath, found.record.integrity)) {
			return {
				ok: false,
				mode: found.action.mode,
				extensionId: found.extensionId,
				actionId: found.action.id,
				exitCode: null,
				timedOut: false,
				durationMs: Date.now() - startedAt,
				output: "",
				stderr: "",
				error: `Extension "${found.extensionId}" failed integrity check`,
			};
		}
	}

	if (found.action.mode === "agent") {
		const resolvedPrompt = resolveExtensionActionPrompt(found);
		return {
			ok: true,
			mode: "agent",
			extensionId: found.extensionId,
			actionId: found.action.id,
			exitCode: 0,
			timedOut: false,
			durationMs: Date.now() - startedAt,
			output: resolvedPrompt,
			stderr: "",
			resolvedPrompt,
		};
	}

	if (found.action.command === undefined) {
		return {
			ok: false,
			mode: "script",
			extensionId: found.extensionId,
			actionId: found.action.id,
			exitCode: null,
			timedOut: false,
			durationMs: Date.now() - startedAt,
			output: "",
			stderr: "",
			error: `Action "${found.action.id}" has no command configured`,
		};
	}

	const secretManager = options.secrets ?? createExtensionSecretManager();
	const { env: secretEnv } = await secretManager.resolveEnv(
		found.manifest.id,
		found.manifest.permissions.secrets,
		options.env,
	);
	const resolvedTargets = options.paths.map((p) => resolve(p));
	const effectivePermissions =
		options.dryRun === true
			? { ...found.record.approvedPermissions, filesystem: "read-only" as const }
			: found.record.approvedPermissions;
	const writablePaths =
		effectivePermissions.filesystem === "scoped-write" ? writableDirsForTargets(resolvedTargets) : [];

	const payload = {
		protocolVersion: EXTENSION_PROTOCOL_VERSION,
		op: "action",
		extensionId: found.manifest.id,
		actionId: found.action.id,
		dryRun: options.dryRun === true,
		config: found.record.config,
		paths: resolvedTargets,
	};

	const run = await runExtensionSubprocess({
		extensionDir: found.record.installPath,
		command: [...found.action.command, ...resolvedTargets],
		permissions: effectivePermissions,
		writablePaths,
		stdin: `${JSON.stringify(payload)}\n`,
		extraEnv: {
			AUTORAG_EXT_ID: found.manifest.id,
			AUTORAG_EXT_OP: "action",
			AUTORAG_EXT_ACTION_ID: found.action.id,
			AUTORAG_EXT_DRY_RUN: options.dryRun === true ? "1" : "0",
			AUTORAG_EXT_CONFIG: JSON.stringify(found.record.config),
			AUTORAG_EXT_PATHS: JSON.stringify(resolvedTargets),
		},
		secretEnv,
		baseEnv: options.env,
		timeoutMs: options.timeoutMs ?? 120_000,
		signal: options.signal,
		requireOsSandbox: options.requireOsSandbox,
	});

	const ok = run.spawnError === undefined && !run.timedOut && run.exitCode === 0;
	return {
		ok,
		mode: "script",
		extensionId: found.extensionId,
		actionId: found.action.id,
		exitCode: run.exitCode,
		timedOut: run.timedOut,
		durationMs: Date.now() - startedAt,
		output: run.stdout,
		stderr: run.stderr,
		...(run.spawnError !== undefined
			? { error: run.spawnError }
			: !ok
				? {
						error: run.timedOut
							? "Timed out"
							: run.stderr.trim() || run.stdout.trim() || `Exited with code ${run.exitCode}`,
					}
				: {}),
	};
}

export interface ActionSandboxFileSnapshot {
	readonly path: string;
	readonly kind: "file" | "folder";
	readonly size?: number;
	readonly contentPreview?: string;
}

export interface ActionSandboxDiff {
	readonly created: readonly ActionSandboxFileSnapshot[];
	readonly modified: readonly ActionSandboxFileSnapshot[];
	readonly deleted: readonly string[];
	readonly unchanged: readonly string[];
}

export interface VerifyExtensionActionResult extends RunExtensionActionResult {
	readonly targetPaths: readonly string[];
	readonly diff: ActionSandboxDiff;
}

interface SnapshotEntry {
	readonly kind: "file" | "folder";
	readonly size?: number;
	readonly hash?: string;
	readonly preview?: string;
}

function captureSnapshot(root: string): Map<string, SnapshotEntry> {
	const map = new Map<string, SnapshotEntry>();
	const walk = (dir: string): void => {
		for (const entry of readdirSync(dir, { withFileTypes: true })) {
			const full = join(dir, entry.name);
			const rel = relative(root, full).split(sep).join("/");
			const st = lstatSync(full);
			if (st.isSymbolicLink()) continue;
			if (st.isDirectory()) {
				map.set(rel, { kind: "folder" });
				walk(full);
			} else if (st.isFile()) {
				let preview: string | undefined;
				if (st.size <= 32 * 1024) {
					try {
						const buf = readFileSync(full);
						if (!buf.includes(0)) preview = buf.toString("utf8").slice(0, 500);
					} catch {}
				}
				map.set(rel, { kind: "file", size: st.size, hash: sha256File(full), preview });
			}
		}
	};
	walk(root);
	return map;
}

export async function verifyExtensionActionInSandbox(
	options: Omit<RunExtensionActionOptions, "dryRun">,
): Promise<VerifyExtensionActionResult> {
	const sandboxRoot = mkdtempSync(join(tmpdir(), "autorag-ext-action-verify-"));
	const workDir = join(sandboxRoot, "work");
	mkdirSync(workDir, { recursive: true });
	try {
		const sandboxTargets: string[] = [];
		for (const rawPath of options.paths) {
			const abs = resolve(rawPath);
			const dest = join(workDir, basename(abs));
			if (existsSync(abs)) {
				const st = statSync(abs);
				if (st.isDirectory()) cpSync(abs, dest, { recursive: true });
				else copyFileSync(abs, dest);
			}
			sandboxTargets.push(dest);
		}
		const before = captureSnapshot(workDir);
		const run = await runExtensionAction({
			...options,
			paths: sandboxTargets,
			dryRun: false,
		});
		const after = captureSnapshot(workDir);

		const created: ActionSandboxFileSnapshot[] = [];
		const modified: ActionSandboxFileSnapshot[] = [];
		const deleted: string[] = [];
		const unchanged: string[] = [];

		for (const [path, entry] of after.entries()) {
			const prev = before.get(path);
			if (prev === undefined) {
				created.push({
					path,
					kind: entry.kind,
					...(entry.size !== undefined ? { size: entry.size } : {}),
					...(entry.preview !== undefined ? { contentPreview: entry.preview } : {}),
				});
			} else if (prev.kind !== entry.kind || prev.hash !== entry.hash) {
				modified.push({
					path,
					kind: entry.kind,
					...(entry.size !== undefined ? { size: entry.size } : {}),
					...(entry.preview !== undefined ? { contentPreview: entry.preview } : {}),
				});
			} else {
				unchanged.push(path);
			}
		}
		for (const path of before.keys()) {
			if (!after.has(path)) deleted.push(path);
		}

		return {
			...run,
			targetPaths: sandboxTargets,
			diff: { created, modified, deleted, unchanged },
		};
	} finally {
		rmSync(sandboxRoot, { recursive: true, force: true });
	}
}
