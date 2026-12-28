import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import {
	type Automation,
	automationsConfigPath,
	deleteAutomation,
	loadAutomations,
	saveAutomation,
} from "../automation/config.ts";
import { autoragCliCommand } from "../automation/run.ts";
import { verifyDirectoryIntegrity } from "./integrity.ts";
import { loadInstalledExtensionEntries } from "./loader.ts";
import { runExtensionSubprocess } from "./sandbox.ts";
import { createExtensionSecretManager, type ExtensionSecretManager } from "./secrets.ts";
import { mutateInstalledLockfile } from "./store.ts";
import {
	EXTENSION_PROTOCOL_VERSION,
	type ExtensionManifest,
	type InstalledExtensionRecord,
	type MaterializedWatchBinding,
	type WatchAutomationTemplate,
} from "./types.ts";

export interface InstalledWatchTemplateEntry {
	readonly extensionId: string;
	readonly extensionTitle: string;
	readonly extensionVersion: string;
	readonly template: WatchAutomationTemplate;
	readonly activeBindings: readonly MaterializedWatchBinding[];
}

export function listInstalledWatchTemplates(
	options: { readonly env?: NodeJS.ProcessEnv; readonly home?: string } = {},
): readonly InstalledWatchTemplateEntry[] {
	const entries = loadInstalledExtensionEntries(options);
	const out: InstalledWatchTemplateEntry[] = [];
	for (const entry of entries) {
		if (entry.status !== "ready" || entry.manifest?.automations?.watch === undefined) continue;
		const bindings = entry.record.materializedAutomations ?? [];
		for (const template of entry.manifest.automations.watch) {
			out.push({
				extensionId: entry.manifest.id,
				extensionTitle: entry.manifest.title,
				extensionVersion: entry.manifest.version,
				template,
				activeBindings: bindings.filter((b) => b.templateId === template.id),
			});
		}
	}
	return out;
}

function interpolateTemplateText(text: string, config: Readonly<Record<string, unknown>>): string {
	return text.replace(/\{\{config\.([A-Za-z0-9_.-]+)\}\}/gu, (_match, key: string) => {
		const value = config[key];
		if (value === undefined || value === null) return "";
		return Array.isArray(value) ? value.join(", ") : String(value);
	});
}

function resolveAgentTaskText(
	manifest: ExtensionManifest,
	installPath: string,
	template: WatchAutomationTemplate,
	config: Readonly<Record<string, unknown>>,
): string {
	const parts: string[] = [];
	if (template.agent?.skillFile !== undefined) {
		const skillPath = join(installPath, template.agent.skillFile);
		if (existsSync(skillPath)) {
			parts.push(readFileSync(skillPath, "utf8").trim());
		}
	}
	if (template.agent?.task !== undefined) {
		parts.push(template.agent.task.trim());
	}
	const combined = parts.join("\n\n").trim();
	const rendered = interpolateTemplateText(combined, config);
	return rendered.length > 0 ? rendered : `Execute automation "${manifest.title}: ${template.title}"`;
}

export function buildMaterializedAutomationId(
	extensionId: string,
	templateId: string,
	existingIds: ReadonlySet<string>,
): string {
	const base = `ext-${extensionId}-${templateId}`.replace(/[^A-Za-z0-9._-]/gu, "-").slice(0, 56);
	if (!existingIds.has(base)) return base;
	for (let i = 2; ; i += 1) {
		const candidate = `${base}-${i}`.slice(0, 64);
		if (!existingIds.has(candidate)) return candidate;
	}
}

export interface ActivateWatchOptions {
	readonly extensionId: string;
	readonly templateId: string;
	readonly paths: readonly string[];
	readonly configOverrides?: Readonly<Record<string, unknown>>;
	readonly env?: NodeJS.ProcessEnv;
	readonly home?: string;
	readonly selfCommand?: readonly string[];
}

export interface ActivateWatchResult {
	readonly automation: Automation;
	readonly binding: MaterializedWatchBinding;
}

export function activateWatchExtension(options: ActivateWatchOptions): ActivateWatchResult {
	if (options.paths.length === 0) {
		throw new Error("At least one watch path is required to activate a watch extension template");
	}
	const env = options.env ?? process.env;
	const entries = loadInstalledExtensionEntries({ env, home: options.home });
	const entry = entries.find((e) => e.record.id === options.extensionId);
	if (entry === undefined) {
		throw new Error(`Extension "${options.extensionId}" is not installed`);
	}
	if (entry.status !== "ready" || entry.manifest === undefined) {
		throw new Error(entry.error ?? `Extension "${options.extensionId}" is not ready (${entry.status})`);
	}
	const template = entry.manifest.automations?.watch?.find((w) => w.id === options.templateId);
	if (template === undefined) {
		throw new Error(`Watch template "${options.templateId}" not found in extension "${options.extensionId}"`);
	}

	const configPath =
		options.home !== undefined ? join(resolve(options.home), "automations.json") : automationsConfigPath(env);
	const existing = loadAutomations(configPath, env);
	const existingIds = new Set(existing.map((a) => a.id));
	const automationId = buildMaterializedAutomationId(entry.manifest.id, template.id, existingIds);
	const mergedConfig = { ...entry.record.config, ...(options.configOverrides ?? {}) };

	const ruleBody: Record<string, unknown> = {
		enabled: true,
		paths: [...options.paths],
		events: [...template.events],
		include: [...template.include],
		...(template.exclude !== undefined && template.exclude.length > 0 ? { exclude: [...template.exclude] } : {}),
		...(template.debounceMs !== undefined ? { debounceMs: template.debounceMs } : {}),
		...(template.timeoutMs !== undefined ? { timeoutMs: template.timeoutMs } : {}),
	};

	if (template.mode === "script") {
		const cli = options.selfCommand ?? autoragCliCommand();
		ruleBody.run = [...cli, "ext", "exec-watch", entry.manifest.id, template.id];
		ruleBody.appendFiles = template.appendFiles !== false;
	} else {
		const task = resolveAgentTaskText(entry.manifest, entry.record.installPath, template, mergedConfig);
		ruleBody.agent = {
			profile: template.agent?.profile ?? "file-organizer",
			task,
			...(template.agent?.retrieval !== undefined ? { retrieval: template.agent.retrieval } : {}),
		};
	}

	const automation = saveAutomation(configPath, automationId, ruleBody, env);
	const binding: MaterializedWatchBinding = {
		templateId: template.id,
		automationId: automation.id,
		paths: [...automation.paths],
		activatedAt: new Date().toISOString(),
	};

	mutateInstalledLockfile(
		(current) => {
			const rec = current.extensions[options.extensionId];
			if (rec === undefined) return current;
			const nextBindings = [...(rec.materializedAutomations ?? []), binding];
			return {
				...current,
				extensions: {
					...current.extensions,
					[options.extensionId]: {
						...rec,
						config: mergedConfig,
						materializedAutomations: nextBindings,
						updatedAt: new Date().toISOString(),
					},
				},
			};
		},
		{ env, home: options.home },
	);

	return { automation, binding };
}

export function deactivateWatchExtension(options: {
	readonly extensionId: string;
	readonly automationId: string;
	readonly env?: NodeJS.ProcessEnv;
	readonly home?: string;
}): void {
	const env = options.env ?? process.env;
	const configPath =
		options.home !== undefined ? join(resolve(options.home), "automations.json") : automationsConfigPath(env);
	try {
		deleteAutomation(configPath, options.automationId);
	} catch {}
	mutateInstalledLockfile(
		(current) => {
			const rec = current.extensions[options.extensionId];
			if (rec === undefined) return current;
			const remaining = (rec.materializedAutomations ?? []).filter((b) => b.automationId !== options.automationId);
			return {
				...current,
				extensions: {
					...current.extensions,
					[options.extensionId]: {
						...rec,
						materializedAutomations: remaining,
						updatedAt: new Date().toISOString(),
					},
				},
			};
		},
		{ env, home: options.home },
	);
}

export function syncMaterializedAutomationsEnabled(
	record: InstalledExtensionRecord,
	enabled: boolean,
	options: { readonly env?: NodeJS.ProcessEnv; readonly home?: string } = {},
): void {
	const bindings = record.materializedAutomations ?? [];
	if (bindings.length === 0) return;
	const env = options.env ?? process.env;
	const configPath =
		options.home !== undefined ? join(resolve(options.home), "automations.json") : automationsConfigPath(env);
	let existing: Automation[];
	try {
		existing = loadAutomations(configPath, env);
	} catch {
		return;
	}
	for (const binding of bindings) {
		const rule = existing.find((a) => a.id === binding.automationId);
		if (rule === undefined) continue;
		const { id: _id, ...rest } = rule;
		saveAutomation(configPath, binding.automationId, { ...rest, enabled }, env);
	}
}

export function removeAllMaterializedAutomations(
	record: InstalledExtensionRecord,
	options: { readonly env?: NodeJS.ProcessEnv; readonly home?: string } = {},
): void {
	const bindings = record.materializedAutomations ?? [];
	if (bindings.length === 0) return;
	const env = options.env ?? process.env;
	const configPath =
		options.home !== undefined ? join(resolve(options.home), "automations.json") : automationsConfigPath(env);
	for (const binding of bindings) {
		try {
			deleteAutomation(configPath, binding.automationId);
		} catch {}
	}
}

export async function executeWatchExtension(options: {
	readonly extensionId: string;
	readonly templateId: string;
	readonly files: readonly string[];
	readonly env?: NodeJS.ProcessEnv;
	readonly home?: string;
	readonly secrets?: ExtensionSecretManager;
	readonly requireOsSandbox?: boolean;
}): Promise<{ readonly exitCode: number; readonly stdout: string; readonly stderr: string }> {
	const env = options.env ?? process.env;
	const entries = loadInstalledExtensionEntries({ env, home: options.home });
	const entry = entries.find((e) => e.record.id === options.extensionId);
	if (entry === undefined || entry.status !== "ready" || entry.manifest === undefined) {
		return {
			exitCode: 1,
			stdout: "",
			stderr: entry?.error ?? `Extension "${options.extensionId}" is not available`,
		};
	}
	if (entry.record.source.type !== "local" && entry.record.integrity.length > 0) {
		if (!verifyDirectoryIntegrity(entry.record.installPath, entry.record.integrity)) {
			return {
				exitCode: 1,
				stdout: "",
				stderr: `Extension "${options.extensionId}" failed integrity check`,
			};
		}
	}
	const template = entry.manifest.automations?.watch?.find((w) => w.id === options.templateId);
	if (template === undefined || template.mode !== "script" || template.command === undefined) {
		return {
			exitCode: 1,
			stdout: "",
			stderr: `Script watch template "${options.templateId}" not found in extension "${options.extensionId}"`,
		};
	}

	const secretManager = options.secrets ?? createExtensionSecretManager();
	const { env: secretEnv } = await secretManager.resolveEnv(
		entry.manifest.id,
		entry.manifest.permissions.secrets,
		env,
	);
	const boundPaths = (entry.record.materializedAutomations ?? [])
		.filter((b) => b.templateId === template.id)
		.flatMap((b) => b.paths);

	const payload = {
		protocolVersion: EXTENSION_PROTOCOL_VERSION,
		op: "watch",
		extensionId: entry.manifest.id,
		templateId: template.id,
		config: entry.record.config,
		files: options.files,
	};

	const result = await runExtensionSubprocess({
		extensionDir: entry.record.installPath,
		command: [...template.command, ...(template.appendFiles !== false ? options.files : [])],
		permissions: entry.record.approvedPermissions,
		writablePaths: boundPaths,
		stdin: `${JSON.stringify(payload)}\n`,
		extraEnv: {
			AUTORAG_EXT_ID: entry.manifest.id,
			AUTORAG_EXT_OP: "watch",
			AUTORAG_EXT_TEMPLATE_ID: template.id,
			AUTORAG_EXT_CONFIG: JSON.stringify(entry.record.config),
			AUTORAG_EXT_FILES: JSON.stringify(options.files),
		},
		secretEnv,
		baseEnv: env,
		timeoutMs: template.timeoutMs ?? 600_000,
		requireOsSandbox: options.requireOsSandbox,
	});

	return {
		exitCode: result.spawnError !== undefined ? 1 : (result.exitCode ?? 1),
		stdout: result.stdout,
		stderr: result.spawnError ?? result.stderr,
	};
}
