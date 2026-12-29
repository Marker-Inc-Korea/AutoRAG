import { existsSync } from "node:fs";
import type { SearchDocumentDiagnostic } from "../agent/search-documents.ts";
import { readPackageVersion } from "../cli/version.ts";
import type {
	DatasourceEmbeddingOptions,
	DatasourceSkillConfig,
	DatasourcesConfig,
} from "../datasource/skills/factory.ts";
import type { DatasourceSkill } from "../datasource/types.ts";
import { checkExtensionCompatibility } from "./compat.ts";
import { ExtensionDatasourceSkill } from "./datasource-skill.ts";
import { verifyDirectoryIntegrity } from "./integrity.ts";
import { loadExtensionManifest } from "./schema.ts";
import type { ExtensionSecretManager } from "./secrets.ts";
import { listInstalledExtensions } from "./store.ts";
import type { CompatibilityStatus, ExtensionHostInfo, ExtensionManifest, InstalledExtensionRecord } from "./types.ts";

export type LoadedExtensionStatus = "ready" | "disabled" | "incompatible" | "tampered" | "invalid";

export interface LoadedExtensionEntry {
	readonly record: InstalledExtensionRecord;
	readonly status: LoadedExtensionStatus;
	readonly manifest?: ExtensionManifest;
	readonly compatibility?: CompatibilityStatus;
	readonly error?: string;
}

export interface LoadExtensionsOptions {
	readonly env?: NodeJS.ProcessEnv;
	readonly home?: string;
	readonly host?: ExtensionHostInfo;
}

export function defaultExtensionHostInfo(): ExtensionHostInfo {
	return {
		autoragVersion: readPackageVersion(),
		platform: process.platform,
	};
}

export function loadInstalledExtensionEntries(options: LoadExtensionsOptions = {}): readonly LoadedExtensionEntry[] {
	const host = options.host ?? defaultExtensionHostInfo();
	const records = listInstalledExtensions({ env: options.env, home: options.home });
	const out: LoadedExtensionEntry[] = [];

	for (const record of records) {
		if (!existsSync(record.installPath)) {
			out.push({
				record,
				status: "invalid",
				error: `Extension directory is missing: ${record.installPath}`,
			});
			continue;
		}
		if (record.source.type !== "local" && record.integrity.length > 0) {
			if (!verifyDirectoryIntegrity(record.installPath, record.integrity)) {
				out.push({
					record,
					status: "tampered",
					error: `Integrity check failed for extension "${record.id}". Reinstall or verify files at ${record.installPath}.`,
				});
				continue;
			}
		}
		let manifest: ExtensionManifest;
		try {
			manifest = loadExtensionManifest(record.installPath);
		} catch (error) {
			out.push({
				record,
				status: "invalid",
				error: error instanceof Error ? error.message : String(error),
			});
			continue;
		}
		const compatibility = checkExtensionCompatibility(manifest, host);
		if (!compatibility.compatible) {
			out.push({
				record,
				manifest,
				compatibility,
				status: "incompatible",
				error: compatibility.message,
			});
			continue;
		}
		if (!record.enabled) {
			out.push({
				record,
				manifest,
				compatibility,
				status: "disabled",
			});
			continue;
		}
		out.push({
			record,
			manifest,
			compatibility,
			status: "ready",
		});
	}

	return out;
}

export interface BuildExtensionDatasourcesOptions extends LoadExtensionsOptions {
	readonly workspaceRoot?: string;
	readonly datasourcesConfig?: DatasourcesConfig;
	readonly embedding?: DatasourceEmbeddingOptions;
	readonly existingSkillNames?: ReadonlySet<string>;
	readonly secrets?: ExtensionSecretManager;
	readonly requireOsSandbox?: boolean;
}

export interface BuildExtensionDatasourcesResult {
	readonly skills: readonly DatasourceSkill[];
	readonly loadedIds: readonly string[];
	readonly diagnostics: readonly SearchDocumentDiagnostic[];
}

export function buildExtensionDatasourceSkills(
	options: BuildExtensionDatasourcesOptions = {},
): BuildExtensionDatasourcesResult {
	const entries = loadInstalledExtensionEntries(options);
	const skills: DatasourceSkill[] = [];
	const loadedIds: string[] = [];
	const diagnostics: SearchDocumentDiagnostic[] = [];
	const existing = options.existingSkillNames ?? new Set<string>();

	for (const entry of entries) {
		const isDatasourceKind =
			entry.record.kind === "datasource" ||
			(entry.record.kind === "bundle" && (entry.manifest === undefined || entry.manifest.datasource !== undefined));
		if (!isDatasourceKind) continue;

		if (entry.status === "disabled") continue;
		if (entry.status !== "ready" || entry.manifest === undefined || entry.manifest.datasource === undefined) {
			diagnostics.push({
				code: "extension-datasource-skipped",
				severity: entry.status === "tampered" ? "error" : "warning",
				message: entry.error ?? `Extension "${entry.record.id}" could not be loaded (${entry.status})`,
				source: `extension:${entry.record.id}`,
			});
			continue;
		}

		const id = entry.manifest.id;
		if (existing.has(id)) continue;

		const rawOverride = options.datasourcesConfig?.[id];
		if (rawOverride === false) continue;
		const override: DatasourceSkillConfig =
			rawOverride !== undefined && rawOverride !== true && typeof rawOverride === "object" ? rawOverride : {};
		if (override.enabled === false) continue;

		const skill = new ExtensionDatasourceSkill({
			record: entry.record,
			manifest: entry.manifest,
			workspaceRoot: options.workspaceRoot,
			...(override.instanceId !== undefined ? { instanceId: override.instanceId } : {}),
			...(override.pollingIntervalMs !== undefined ? { pollingIntervalMs: override.pollingIntervalMs } : {}),
			...(override.tags !== undefined ? { tags: override.tags } : {}),
			...(typeof override.description === "string" && override.description.trim().length > 0
				? { description: override.description.trim() }
				: {}),
			...(options.embedding?.embedder !== undefined ? { semantic: { embedder: options.embedding.embedder } } : {}),
			secrets: options.secrets,
			env: options.env,
			requireOsSandbox: options.requireOsSandbox,
		});
		skills.push(skill);
		loadedIds.push(id);
	}

	return { skills, loadedIds, diagnostics };
}
