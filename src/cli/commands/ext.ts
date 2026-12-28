import { existsSync, statSync } from "node:fs";
import { resolve } from "node:path";
import {
	activateWatchExtension,
	configureExtension,
	deactivateWatchExtension,
	defaultExtensionHostInfo,
	EXTENSION_API_VERSION,
	EXTENSION_PROTOCOL_VERSION,
	EXTENSION_SCHEMA_VERSION,
	type ExtensionKind,
	type ExtensionPermissions,
	executeWatchExtension,
	fetchRegistryIndex,
	getInstalledExtension,
	healthcheckExtension,
	installExtensionFromLocal,
	installExtensionFromRegistry,
	installExtensionFromUrl,
	listInstalledExtensionActions,
	listInstalledWatchTemplates,
	loadExtensionManifest,
	loadInstalledExtensionEntries,
	type RegistryExtensionEntry,
	removeExtension,
	runExtensionAction,
	scaffoldExtension,
	searchRegistryExtensions,
	selectCompatibleRegistryVersion,
	setExtensionEnabled,
	setExtensionSecretValue,
	updateInstalledExtension,
	verifyExtensionActionInSandbox,
} from "../../extensions/index.ts";
import { renderError } from "../output.ts";
import type { CommandContext } from "./types.ts";

function formatPermissionsSummary(permissions: ExtensionPermissions): string {
	const net = permissions.network === "none" ? "none (offline)" : permissions.network.join(", ");
	const secrets = permissions.secrets.length === 0 ? "none" : permissions.secrets.join(", ");
	return `filesystem=${permissions.filesystem}, network=${net}, secrets=${secrets}`;
}

function parseKeyValuePairs(items: readonly string[]): Record<string, unknown> {
	const out: Record<string, unknown> = {};
	for (const item of items) {
		const eq = item.indexOf("=");
		if (eq <= 0) {
			throw new Error(`Expected key=value format (got "${item}")`);
		}
		const key = item.slice(0, eq).trim();
		const rawValue = item.slice(eq + 1);
		if (rawValue === "true") out[key] = true;
		else if (rawValue === "false") out[key] = false;
		else if (/^-?\d+(?:\.\d+)?$/u.test(rawValue)) out[key] = Number(rawValue);
		else if (rawValue.startsWith("[") || rawValue.startsWith("{")) {
			try {
				out[key] = JSON.parse(rawValue);
			} catch {
				out[key] = rawValue;
			}
		} else {
			out[key] = rawValue;
		}
	}
	return out;
}

function flagString(ctx: CommandContext, key: string): string | undefined {
	const value = ctx.flags[key];
	return typeof value === "string" && value.trim().length > 0 ? value.trim() : undefined;
}

function parseKindFlag(ctx: CommandContext): ExtensionKind | undefined {
	const raw = flagString(ctx, "kind");
	if (raw === undefined) return undefined;
	if (raw === "datasource" || raw === "automation" || raw === "bundle") return raw;
	throw new Error(`Invalid --kind "${raw}" (expected datasource|automation|bundle)`);
}

function isUrlSpec(spec: string): boolean {
	return /^https?:\/\//iu.test(spec) || spec.startsWith("file://");
}

function isLocalPathSpec(spec: string, cwd: string): boolean {
	if (spec.startsWith(".") || spec.startsWith("/") || spec.startsWith("~/")) return true;
	const abs = resolve(cwd, spec);
	return existsSync(abs) && statSync(abs).isDirectory();
}

export async function runExt(ctx: CommandContext): Promise<number> {
	const sub = ctx.positionals[0];
	const registryUrl = flagString(ctx, "registry");

	try {
		if (sub === "capabilities") {
			const host = defaultExtensionHostInfo();
			const payload = {
				ok: true,
				apiVersion: EXTENSION_API_VERSION,
				schemaVersion: EXTENSION_SCHEMA_VERSION,
				protocolVersion: EXTENSION_PROTOCOL_VERSION,
				autoragVersion: host.autoragVersion,
				platform: host.platform,
			};
			ctx.stdout(
				ctx.json
					? JSON.stringify(payload)
					: `apiVersion=${payload.apiVersion} protocol=${payload.protocolVersion} autorag=${payload.autoragVersion}`,
			);
			return 0;
		}

		if (sub === "search") {
			const query = ctx.positionals.slice(1).join(" ").trim() || flagString(ctx, "query");
			const kind = parseKindFlag(ctx);
			const results = await searchRegistryExtensions({
				...(registryUrl !== undefined ? { registryUrl } : {}),
				...(query !== undefined ? { query } : {}),
				...(kind !== undefined ? { kind } : {}),
			});
			if (ctx.json) {
				ctx.stdout(JSON.stringify({ ok: true, apiVersion: EXTENSION_API_VERSION, results }));
				return 0;
			}
			if (results.length === 0) {
				ctx.stdout("No matching extensions found.");
				return 0;
			}
			for (const item of results) {
				const badge =
					item.installed !== undefined ? (item.updateAvailable ? " [update available]" : " [installed]") : "";
				ctx.stdout(
					`${item.entry.id}@${item.resolvedRelease.version} [${item.entry.kind}] (${item.entry.trustTier})${badge} — ${item.entry.title}`,
				);
				ctx.stdout(`  ${item.entry.description}`);
				ctx.stdout(`  permissions: ${formatPermissionsSummary(item.resolvedRelease.permissions)}`);
			}
			return 0;
		}

		if (sub === "info") {
			const id = ctx.positionals[1];
			if (id === undefined) {
				ctx.stderr("Usage: autorag ext info <id>");
				return 2;
			}
			const installed = getInstalledExtension(id);
			const manifest = installed !== undefined ? loadExtensionManifest(installed.installPath) : undefined;
			let registryEntry: RegistryExtensionEntry | undefined;
			try {
				const index = await fetchRegistryIndex({ ...(registryUrl !== undefined ? { registryUrl } : {}) });
				registryEntry = index.extensions.find((e) => e.id === id);
			} catch {}
			if (manifest === undefined && registryEntry === undefined) {
				throw new Error(`Extension "${id}" not found locally or in registry`);
			}
			const host = defaultExtensionHostInfo();
			const release = registryEntry !== undefined ? selectCompatibleRegistryVersion(registryEntry, host) : undefined;
			if (ctx.json) {
				ctx.stdout(
					JSON.stringify({
						ok: true,
						apiVersion: EXTENSION_API_VERSION,
						id,
						...(installed !== undefined ? { installed } : {}),
						...(manifest !== undefined ? { manifest } : {}),
						...(registryEntry !== undefined ? { registry: registryEntry, resolvedRelease: release } : {}),
					}),
				);
				return 0;
			}
			const title = manifest?.title ?? registryEntry!.title;
			const desc = manifest?.description ?? registryEntry!.description;
			const perms = manifest?.permissions ?? release!.permissions;
			ctx.stdout(`${id} — ${title}`);
			ctx.stdout(`Description: ${desc}`);
			ctx.stdout(`Kind: ${manifest?.kind ?? registryEntry!.kind}`);
			ctx.stdout(`Version: ${manifest?.version ?? release!.version}`);
			ctx.stdout(`Author: ${manifest?.author ?? registryEntry!.author}`);
			ctx.stdout(`Permissions: ${formatPermissionsSummary(perms)}`);
			if (installed !== undefined) {
				ctx.stdout(`Installed: ${installed.installPath} (enabled=${installed.enabled})`);
			}
			return 0;
		}

		if (sub === "install") {
			const target = ctx.positionals[1];
			if (target === undefined) {
				ctx.stderr("Usage: autorag ext install <id|path|url> [--local] [--yes] [--registry <url>]");
				return 2;
			}
			const isLocal = ctx.flags.local === true || (!isUrlSpec(target) && isLocalPathSpec(target, ctx.cwd));
			const isUrl = !isLocal && isUrlSpec(target);

			let previewPermissions: ExtensionPermissions | undefined;
			let previewTitle = target;
			if (isLocal) {
				const abs = resolve(ctx.cwd, target);
				const manifest = loadExtensionManifest(abs);
				previewPermissions = manifest.permissions;
				previewTitle = `${manifest.id}@${manifest.version} (${manifest.title})`;
			} else if (!isUrl) {
				const index = await fetchRegistryIndex({ ...(registryUrl !== undefined ? { registryUrl } : {}) });
				const entry = index.extensions.find((e) => e.id === target);
				if (entry === undefined) throw new Error(`Extension "${target}" not found in registry`);
				const release = selectCompatibleRegistryVersion(entry, defaultExtensionHostInfo());
				if (!release.compatibility.compatible) throw new Error(release.compatibility.message);
				previewPermissions = release.permissions;
				previewTitle = `${entry.id}@${release.version} (${entry.title})`;
			}

			if (ctx.flags.yes !== true) {
				if (ctx.json) {
					throw new Error("Non-interactive JSON install requires --yes to confirm declared permissions");
				}
				ctx.stdout(`Extension: ${previewTitle}`);
				if (previewPermissions !== undefined) {
					ctx.stdout(`Declared permissions: ${formatPermissionsSummary(previewPermissions)}`);
				}
				if (ctx.promptYesNo === undefined) {
					throw new Error("Non-interactive install requires --yes to confirm declared permissions");
				}
				const approved = await ctx.promptYesNo("Install this extension with the declared permissions?");
				if (!approved) {
					ctx.stdout("Installation cancelled.");
					return 1;
				}
			}

			const sha256 = flagString(ctx, "sha256");
			const result = isLocal
				? await installExtensionFromLocal(resolve(ctx.cwd, target), { copy: ctx.flags.copy === true })
				: isUrl
					? await installExtensionFromUrl(target, { ...(sha256 !== undefined ? { expectedSha256: sha256 } : {}) })
					: await installExtensionFromRegistry(target, { ...(registryUrl !== undefined ? { registryUrl } : {}) });

			if (ctx.json) {
				ctx.stdout(
					JSON.stringify({
						ok: true,
						apiVersion: EXTENSION_API_VERSION,
						action: "install",
						record: result.record,
						manifest: result.manifest,
					}),
				);
				return 0;
			}
			ctx.stdout(
				`Installed ${result.manifest.id}@${result.manifest.version} (${result.manifest.kind}) -> ${result.record.installPath}`,
			);
			ctx.stdout(`Permissions: ${formatPermissionsSummary(result.manifest.permissions)}`);
			return 0;
		}

		if (sub === "list") {
			const entries = loadInstalledExtensionEntries();
			if (ctx.json) {
				ctx.stdout(
					JSON.stringify({
						ok: true,
						apiVersion: EXTENSION_API_VERSION,
						extensions: entries,
						watchTemplates: listInstalledWatchTemplates(),
						actions: listInstalledExtensionActions().map((a) => ({
							extensionId: a.extensionId,
							qualifiedId: a.qualifiedId,
							action: a.action,
						})),
					}),
				);
				return 0;
			}
			if (entries.length === 0) {
				ctx.stdout("No extensions installed.");
				return 0;
			}
			for (const entry of entries) {
				const statusLabel = entry.status === "ready" ? "enabled" : entry.status;
				ctx.stdout(
					`${entry.record.id}@${entry.record.version} [${entry.record.kind}] (${statusLabel}) — ${entry.manifest?.title ?? entry.record.id}`,
				);
				if (entry.error !== undefined) ctx.stdout(`  warning: ${entry.error}`);
			}
			return 0;
		}

		if (sub === "enable" || sub === "disable") {
			const id = ctx.positionals[1];
			if (id === undefined) {
				ctx.stderr(`Usage: autorag ext ${sub} <id>`);
				return 2;
			}
			const record = setExtensionEnabled(id, sub === "enable");
			if (ctx.json) {
				ctx.stdout(JSON.stringify({ ok: true, apiVersion: EXTENSION_API_VERSION, action: sub, record }));
				return 0;
			}
			ctx.stdout(`${sub === "enable" ? "Enabled" : "Disabled"} extension ${record.id}`);
			return 0;
		}

		if (sub === "configure") {
			const id = ctx.positionals[1];
			if (id === undefined) {
				ctx.stderr("Usage: autorag ext configure <id> [--set key=value ...] [--secret key=value ...]");
				return 2;
			}
			const setItems = ctx.repeatedFlags?.set ?? (flagString(ctx, "set") ? [flagString(ctx, "set")!] : []);
			const secretItems =
				ctx.repeatedFlags?.secret ?? (flagString(ctx, "secret") ? [flagString(ctx, "secret")!] : []);
			let record = getInstalledExtension(id);
			if (record === undefined) throw new Error(`Extension "${id}" is not installed`);
			if (setItems.length > 0) {
				record = configureExtension(id, parseKeyValuePairs(setItems));
			}
			for (const pair of secretItems) {
				const eq = pair.indexOf("=");
				if (eq <= 0) throw new Error(`Expected --secret KEY=VALUE (got "${pair}")`);
				const key = pair.slice(0, eq).trim();
				const value = pair.slice(eq + 1);
				record = await setExtensionSecretValue(id, key, value.length === 0 ? null : value);
			}
			if (ctx.json) {
				ctx.stdout(JSON.stringify({ ok: true, apiVersion: EXTENSION_API_VERSION, action: "configure", record }));
				return 0;
			}
			ctx.stdout(
				`Configured ${record.id}: config=${JSON.stringify(record.config)} secrets=[${record.secretKeys.join(", ")}]`,
			);
			return 0;
		}

		if (sub === "health") {
			const id = ctx.positionals[1];
			if (id === undefined) {
				ctx.stderr("Usage: autorag ext health <id>");
				return 2;
			}
			const result = await healthcheckExtension(id);
			if (ctx.json) {
				ctx.stdout(JSON.stringify({ apiVersion: EXTENSION_API_VERSION, id, ...result }));
			} else {
				ctx.stdout(`${id}: ${result.ok ? "ok" : `failed (${result.reason ?? "error"})`} — ${result.message}`);
			}
			return result.ok ? 0 : 1;
		}

		if (sub === "activate") {
			const id = ctx.positionals[1];
			const templateId = flagString(ctx, "template");
			const rawPaths = flagString(ctx, "paths");
			if (id === undefined || templateId === undefined || rawPaths === undefined) {
				ctx.stderr("Usage: autorag ext activate <id> --template <template-id> --paths <dir1,dir2>");
				return 2;
			}
			const paths = rawPaths
				.split(",")
				.map((p) => p.trim())
				.filter((p) => p.length > 0);
			const result = activateWatchExtension({ extensionId: id, templateId, paths });
			if (ctx.json) {
				ctx.stdout(JSON.stringify({ ok: true, apiVersion: EXTENSION_API_VERSION, ...result }));
				return 0;
			}
			ctx.stdout(`Activated watch template ${id}/${templateId} as automation "${result.automation.id}"`);
			return 0;
		}

		if (sub === "deactivate") {
			const id = ctx.positionals[1];
			const automationId = ctx.positionals[2] ?? flagString(ctx, "automation");
			if (id === undefined || automationId === undefined) {
				ctx.stderr("Usage: autorag ext deactivate <id> <automation-id>");
				return 2;
			}
			deactivateWatchExtension({ extensionId: id, automationId });
			if (ctx.json) {
				ctx.stdout(JSON.stringify({ ok: true, apiVersion: EXTENSION_API_VERSION, extensionId: id, automationId }));
				return 0;
			}
			ctx.stdout(`Deactivated automation "${automationId}" for extension ${id}`);
			return 0;
		}

		if (sub === "exec-watch") {
			const id = ctx.positionals[1];
			const templateId = ctx.positionals[2];
			const files = ctx.positionals.slice(3);
			if (id === undefined || templateId === undefined) {
				ctx.stderr("Usage: autorag ext exec-watch <id> <template-id> [files...]");
				return 2;
			}
			const res = await executeWatchExtension({ extensionId: id, templateId, files });
			if (res.stdout.length > 0) process.stdout.write(res.stdout);
			if (res.stderr.length > 0) process.stderr.write(res.stderr);
			return res.exitCode;
		}

		if (sub === "run-action") {
			const id = ctx.positionals[1];
			const actionId = ctx.positionals[2];
			const paths = ctx.positionals.slice(3);
			if (id === undefined || actionId === undefined || paths.length === 0) {
				ctx.stderr("Usage: autorag ext run-action <id> <action-id> <path...> [--dry-run] [--verify]");
				return 2;
			}
			const result =
				ctx.flags.verify === true
					? await verifyExtensionActionInSandbox({ extensionId: id, actionId, paths })
					: await runExtensionAction({
							extensionId: id,
							actionId,
							paths,
							dryRun: ctx.flags["dry-run"] === true,
						});
			if (ctx.json) {
				ctx.stdout(JSON.stringify({ apiVersion: EXTENSION_API_VERSION, ...result }));
			} else if (result.ok) {
				if (result.output.trim().length > 0) ctx.stdout(result.output.trimEnd());
			} else {
				ctx.stderr(result.error ?? result.stderr ?? "Action failed");
			}
			return result.ok ? 0 : 1;
		}

		if (sub === "update") {
			const targetId = ctx.positionals[1];
			const ids = targetId !== undefined ? [targetId] : loadInstalledExtensionEntries().map((e) => e.record.id);
			const results = [];
			for (const id of ids) {
				const res = await updateInstalledExtension(id, { ...(registryUrl !== undefined ? { registryUrl } : {}) });
				results.push({ id, ...res });
			}
			if (ctx.json) {
				ctx.stdout(JSON.stringify({ ok: true, apiVersion: EXTENSION_API_VERSION, results }));
				return 0;
			}
			if (results.length === 0) {
				ctx.stdout("No extensions installed.");
				return 0;
			}
			for (const r of results) {
				ctx.stdout(
					r.updated
						? `Updated ${r.id}: ${r.previousVersion} -> ${r.version}`
						: `${r.id}@${r.version} is already up to date`,
				);
			}
			return 0;
		}

		if (sub === "remove") {
			const id = ctx.positionals[1];
			if (id === undefined) {
				ctx.stderr("Usage: autorag ext remove <id>");
				return 2;
			}
			const removed = await removeExtension(id);
			if (!removed) throw new Error(`Extension "${id}" is not installed`);
			if (ctx.json) {
				ctx.stdout(JSON.stringify({ ok: true, apiVersion: EXTENSION_API_VERSION, action: "remove", id }));
				return 0;
			}
			ctx.stdout(`Removed extension ${id}`);
			return 0;
		}

		if (sub === "create") {
			const name = ctx.positionals[1];
			const kind = parseKindFlag(ctx) ?? "datasource";
			if (name === undefined) {
				ctx.stderr("Usage: autorag ext create <name> --kind datasource|automation|bundle [--output <dir>]");
				return 2;
			}
			const outputDir = flagString(ctx, "output");
			const created = scaffoldExtension({
				name,
				kind,
				...(outputDir !== undefined
					? { outputDir: resolve(ctx.cwd, outputDir) }
					: { outputDir: resolve(ctx.cwd, name) }),
			});
			if (ctx.json) {
				ctx.stdout(JSON.stringify({ ok: true, apiVersion: EXTENSION_API_VERSION, ...created }));
				return 0;
			}
			ctx.stdout(`Created ${kind} extension "${created.id}" in ${created.dir}`);
			for (const file of created.files) ctx.stdout(`  - ${file}`);
			return 0;
		}

		ctx.stderr(
			"Usage: autorag ext <search|info|install|list|enable|disable|configure|health|activate|deactivate|run-action|update|remove|create|capabilities>",
		);
		return 2;
	} catch (error) {
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		return 1;
	}
}
