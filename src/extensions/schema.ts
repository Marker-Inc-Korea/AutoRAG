import { existsSync, readFileSync } from "node:fs";
import { isAbsolute, normalize } from "node:path";
import { parseSemver } from "./compat.ts";
import { extensionManifestPath } from "./paths.ts";
import {
	type ActionAutomationAgentSpec,
	type ActionAutomationSpec,
	type AutomationExtensionSpec,
	type ConfigSchemaProperty,
	type DatasourceChunkingSpec,
	type DatasourceExtensionCapability,
	type DatasourceExtensionSpec,
	type DatasourceFilterMatchMode,
	type DatasourceFilterSpec,
	EXTENSION_SCHEMA_VERSION,
	type ExtensionConfigSchema,
	type ExtensionKind,
	type ExtensionManifest,
	type ExtensionPermissions,
	type ExtensionPlatform,
	type ExtensionRegistryIndex,
	type ExtensionScreenshotSpec,
	type ExtensionTrustTier,
	type FilesystemPermission,
	type InstalledExtensionRecord,
	type InstalledExtensionSource,
	type InstalledExtensionsLockfile,
	LOCKFILE_SCHEMA_VERSION,
	type MaterializedWatchBinding,
	type NetworkPermission,
	REGISTRY_SCHEMA_VERSION,
	type RegistryExtensionEntry,
	type RegistryExtensionScreenshot,
	type RegistryVersionEntry,
	type RevokedExtensionEntry,
	type WatchAutomationAgentSpec,
	type WatchAutomationTemplate,
	type WatchEventType,
} from "./types.ts";

export const EXTENSION_ID_PATTERN = /^[a-z0-9][a-z0-9-]{1,63}$/u;
const SECRET_KEY_PATTERN = /^[A-Za-z][A-Za-z0-9_]{0,63}$/u;
const HOST_PATTERN =
	/^(?:\*\.)?[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*(?::\d{1,5})?$/iu;
const VALID_KINDS = new Set<ExtensionKind>(["datasource", "automation", "bundle"]);
const VALID_FILESYSTEM = new Set<FilesystemPermission>(["none", "read-only", "scoped-write"]);
const VALID_PLATFORMS = new Set<ExtensionPlatform>(["darwin", "linux", "win32"]);
const VALID_TRUST_TIERS = new Set<ExtensionTrustTier>(["official", "verified", "community"]);
const VALID_DS_CAPABILITIES = new Set<DatasourceExtensionCapability>([
	"fetch",
	"healthcheck",
	"preview",
	"grep",
	"searchFilters",
	"search",
	"options",
]);
const VALID_FILTER_MATCH_MODES = new Set<DatasourceFilterMatchMode>(["exact", "contains", "prefix"]);
const VALID_WATCH_EVENTS = new Set<WatchEventType>(["create", "update", "delete"]);
const VALID_CONFIG_TYPES = new Set(["string", "number", "integer", "boolean", "array"]);
const VALID_CONFIG_FORMATS = new Set(["path", "directory", "secret", "url", "email"]);

export class ExtensionManifestError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "ExtensionManifestError";
	}
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function requireString(obj: Record<string, unknown>, field: string, context: string): string {
	const value = obj[field];
	if (typeof value !== "string" || value.trim().length === 0) {
		throw new ExtensionManifestError(`${context}.${field} must be a non-empty string`);
	}
	return value.trim();
}

function optionalString(obj: Record<string, unknown>, field: string, context: string): string | undefined {
	const value = obj[field];
	if (value === undefined) return undefined;
	if (typeof value !== "string" || value.trim().length === 0) {
		throw new ExtensionManifestError(`${context}.${field} must be a non-empty string`);
	}
	return value.trim();
}

function optionalStringArray(obj: Record<string, unknown>, field: string, context: string): string[] | undefined {
	const value = obj[field];
	if (value === undefined) return undefined;
	if (!Array.isArray(value) || value.some((item) => typeof item !== "string" || item.trim().length === 0)) {
		throw new ExtensionManifestError(`${context}.${field} must be an array of non-empty strings`);
	}
	return value.map((item) => item.trim());
}

function assertRelativeSafePath(value: string, field: string): string {
	const trimmed = value.trim();
	if (trimmed.length === 0) {
		throw new ExtensionManifestError(`${field} must be a non-empty relative path`);
	}
	if (isAbsolute(trimmed)) {
		throw new ExtensionManifestError(`${field} must be a relative path inside the extension directory`);
	}
	const norm = normalize(trimmed);
	if (norm === ".." || norm.startsWith("../") || norm.startsWith("..\\")) {
		throw new ExtensionManifestError(`${field} must not escape the extension directory: ${value}`);
	}
	return trimmed;
}

function validateCommandArray(raw: unknown, field: string): string[] {
	if (
		!Array.isArray(raw) ||
		raw.length === 0 ||
		raw.some((item) => typeof item !== "string" || item.trim().length === 0)
	) {
		throw new ExtensionManifestError(`${field} must be a non-empty string array`);
	}
	const cmd = raw.map((item) => (item as string).trim());
	for (const token of cmd.slice(1)) {
		if (token.startsWith("./") || token.startsWith("../") || token.includes("..")) {
			assertRelativeSafePath(token, field);
		}
	}
	if (cmd[0]!.startsWith(".") || cmd[0]!.includes("/") || cmd[0]!.includes("\\")) {
		assertRelativeSafePath(cmd[0]!, `${field}[0]`);
	}
	return cmd;
}

export function parsePermissions(raw: unknown, context = "extension.permissions"): ExtensionPermissions {
	if (!isRecord(raw)) {
		throw new ExtensionManifestError(`${context} must be an object`);
	}
	const filesystem = raw.filesystem;
	if (typeof filesystem !== "string" || !VALID_FILESYSTEM.has(filesystem as FilesystemPermission)) {
		throw new ExtensionManifestError(`${context}.filesystem must be "none", "read-only", or "scoped-write"`);
	}

	let network: NetworkPermission;
	if (raw.network === "none") {
		network = "none";
	} else if (Array.isArray(raw.network)) {
		const hosts: string[] = [];
		for (const item of raw.network) {
			if (typeof item !== "string" || !HOST_PATTERN.test(item.trim())) {
				throw new ExtensionManifestError(
					`${context}.network must be "none" or an array of valid hostnames (got ${JSON.stringify(item)})`,
				);
			}
			hosts.push(item.trim().toLowerCase());
		}
		network = hosts.length === 0 ? "none" : hosts;
	} else {
		throw new ExtensionManifestError(`${context}.network must be "none" or an array of allowed hosts`);
	}

	const rawSecrets = raw.secrets ?? [];
	if (!Array.isArray(rawSecrets)) {
		throw new ExtensionManifestError(`${context}.secrets must be an array of secret key names`);
	}
	const secrets: string[] = [];
	const seenSecrets = new Set<string>();
	for (const item of rawSecrets) {
		if (typeof item !== "string" || !SECRET_KEY_PATTERN.test(item.trim())) {
			throw new ExtensionManifestError(
				`${context}.secrets entries must match ${SECRET_KEY_PATTERN} (got ${JSON.stringify(item)})`,
			);
		}
		const key = item.trim();
		if (!seenSecrets.has(key)) {
			seenSecrets.add(key);
			secrets.push(key);
		}
	}

	return {
		filesystem: filesystem as FilesystemPermission,
		network,
		secrets,
	};
}

function parseConfigSchema(raw: unknown, context: string): ExtensionConfigSchema {
	if (!isRecord(raw) || raw.type !== "object" || !isRecord(raw.properties)) {
		throw new ExtensionManifestError(
			`${context} must be a JSON Schema object with "type": "object" and "properties"`,
		);
	}
	const properties: Record<string, ConfigSchemaProperty> = {};
	for (const [key, propRaw] of Object.entries(raw.properties)) {
		if (!isRecord(propRaw) || typeof propRaw.type !== "string" || !VALID_CONFIG_TYPES.has(propRaw.type)) {
			throw new ExtensionManifestError(
				`${context}.properties.${key}.type must be string|number|integer|boolean|array`,
			);
		}
		const format =
			typeof propRaw.format === "string" && VALID_CONFIG_FORMATS.has(propRaw.format)
				? (propRaw.format as ConfigSchemaProperty["format"])
				: undefined;
		properties[key] = {
			type: propRaw.type as ConfigSchemaProperty["type"],
			...(typeof propRaw.title === "string" ? { title: propRaw.title } : {}),
			...(typeof propRaw.description === "string" ? { description: propRaw.description } : {}),
			...(propRaw.default !== undefined ? { default: propRaw.default } : {}),
			...(Array.isArray(propRaw.enum) ? { enum: propRaw.enum as (string | number)[] } : {}),
			...(format !== undefined ? { format } : {}),
			...(typeof propRaw.placeholder === "string" ? { placeholder: propRaw.placeholder } : {}),
			...(typeof propRaw.secretKey === "string" ? { secretKey: propRaw.secretKey } : {}),
			...(isRecord(propRaw.items) && typeof propRaw.items.type === "string"
				? { items: { type: propRaw.items.type as "string" | "number" | "integer" } }
				: {}),
			...(typeof propRaw.minimum === "number" ? { minimum: propRaw.minimum } : {}),
			...(typeof propRaw.maximum === "number" ? { maximum: propRaw.maximum } : {}),
			...(typeof propRaw.dynamicOptions === "boolean" ? { dynamicOptions: propRaw.dynamicOptions } : {}),
			...(Array.isArray(propRaw.dependsOn) &&
			propRaw.dependsOn.every((dep) => typeof dep === "string" && dep.trim().length > 0)
				? { dependsOn: propRaw.dependsOn.map((dep) => (dep as string).trim()) }
				: {}),
		};
	}
	const required = optionalStringArray(raw, "required", context);
	return {
		type: "object",
		properties,
		...(required !== undefined ? { required } : {}),
	};
}

function parseDatasourceSpec(raw: unknown, context: string): DatasourceExtensionSpec {
	if (!isRecord(raw)) {
		throw new ExtensionManifestError(`${context} must be an object`);
	}
	if (raw.protocol !== "stdio-json") {
		throw new ExtensionManifestError(`${context}.protocol must be "stdio-json"`);
	}
	const command = validateCommandArray(raw.command, `${context}.command`);
	const protocolVersion =
		raw.protocolVersion === undefined
			? 1
			: typeof raw.protocolVersion === "number" && Number.isInteger(raw.protocolVersion) && raw.protocolVersion >= 1
				? raw.protocolVersion
				: (() => {
						throw new ExtensionManifestError(`${context}.protocolVersion must be a positive integer`);
					})();

	let defaultPolling: DatasourceExtensionSpec["defaultPolling"];
	if (raw.defaultPolling !== undefined) {
		if (!isRecord(raw.defaultPolling)) {
			throw new ExtensionManifestError(`${context}.defaultPolling must be an object`);
		}
		const mode = raw.defaultPolling.mode;
		if (mode !== "none" && mode !== "poll" && mode !== "cron") {
			throw new ExtensionManifestError(`${context}.defaultPolling.mode must be none|poll|cron`);
		}
		defaultPolling = {
			mode,
			...(typeof raw.defaultPolling.intervalMs === "number" && raw.defaultPolling.intervalMs > 0
				? { intervalMs: raw.defaultPolling.intervalMs }
				: {}),
			...(typeof raw.defaultPolling.cronExpr === "string" ? { cronExpr: raw.defaultPolling.cronExpr } : {}),
		};
	}

	const rawCaps = optionalStringArray(raw, "capabilities", context);
	const capabilities: DatasourceExtensionCapability[] = [];
	for (const cap of rawCaps ?? ["fetch"]) {
		if (!VALID_DS_CAPABILITIES.has(cap as DatasourceExtensionCapability)) {
			throw new ExtensionManifestError(`${context}.capabilities contains unknown capability "${cap}"`);
		}
		capabilities.push(cap as DatasourceExtensionCapability);
	}
	const contentType = optionalString(raw, "contentType", context);
	const tags = optionalStringArray(raw, "tags", context);

	let chunking: DatasourceChunkingSpec | undefined;
	if (raw.chunking !== undefined) {
		if (!isRecord(raw.chunking)) {
			throw new ExtensionManifestError(`${context}.chunking must be an object`);
		}
		const mode = raw.chunking.mode;
		if (mode !== undefined && mode !== "auto" && mode !== "prechunked") {
			throw new ExtensionManifestError(`${context}.chunking.mode must be "auto" or "prechunked"`);
		}
		const maxChunkChars = raw.chunking.maxChunkChars;
		if (
			maxChunkChars !== undefined &&
			(typeof maxChunkChars !== "number" || !Number.isInteger(maxChunkChars) || maxChunkChars < 100)
		) {
			throw new ExtensionManifestError(`${context}.chunking.maxChunkChars must be an integer >= 100`);
		}
		chunking = {
			...(mode !== undefined ? { mode } : {}),
			...(maxChunkChars !== undefined ? { maxChunkChars } : {}),
		};
	}

	let filters: Record<string, DatasourceFilterSpec> | undefined;
	if (raw.filters !== undefined) {
		if (!isRecord(raw.filters)) {
			throw new ExtensionManifestError(`${context}.filters must be an object`);
		}
		filters = {};
		for (const [name, fRaw] of Object.entries(raw.filters)) {
			if (!isRecord(fRaw)) {
				throw new ExtensionManifestError(`${context}.filters.${name} must be an object`);
			}
			const match = fRaw.match;
			if (
				match !== undefined &&
				(typeof match !== "string" || !VALID_FILTER_MATCH_MODES.has(match as DatasourceFilterMatchMode))
			) {
				throw new ExtensionManifestError(`${context}.filters.${name}.match must be exact|contains|prefix`);
			}
			filters[name] = {
				...(typeof fRaw.field === "string" && fRaw.field.trim().length > 0 ? { field: fRaw.field.trim() } : {}),
				...(typeof fRaw.description === "string" && fRaw.description.trim().length > 0
					? { description: fRaw.description.trim() }
					: {}),
				...(Array.isArray(fRaw.enum) ? { enum: fRaw.enum as (string | number)[] } : {}),
				...(match !== undefined ? { match: match as DatasourceFilterMatchMode } : {}),
			};
		}
	}

	return {
		protocol: "stdio-json",
		protocolVersion,
		command,
		...(defaultPolling !== undefined ? { defaultPolling } : {}),
		capabilities,
		...(contentType !== undefined ? { contentType } : {}),
		...(tags !== undefined ? { tags } : {}),
		...(typeof raw.semantic === "boolean" ? { semantic: raw.semantic } : {}),
		...(chunking !== undefined ? { chunking } : {}),
		...(filters !== undefined ? { filters } : {}),
	};
}

function parseWatchTemplate(raw: unknown, context: string): WatchAutomationTemplate {
	if (!isRecord(raw)) throw new ExtensionManifestError(`${context} must be an object`);
	const id = requireString(raw, "id", context);
	const title = requireString(raw, "title", context);
	const description = optionalString(raw, "description", context);
	const folderHints = optionalStringArray(raw, "folderHints", context);
	const rawEvents = optionalStringArray(raw, "events", context) ?? ["create", "update"];
	for (const ev of rawEvents) {
		if (!VALID_WATCH_EVENTS.has(ev as WatchEventType)) {
			throw new ExtensionManifestError(`${context}.events contains invalid event "${ev}"`);
		}
	}
	const include = optionalStringArray(raw, "include", context) ?? ["**"];
	const exclude = optionalStringArray(raw, "exclude", context);
	const mode = raw.mode === "agent" ? "agent" : raw.mode === "script" ? "script" : undefined;
	if (mode === undefined) {
		throw new ExtensionManifestError(`${context}.mode must be "script" or "agent"`);
	}
	let command: string[] | undefined;
	let agent: WatchAutomationAgentSpec | undefined;
	if (mode === "script") {
		command = validateCommandArray(raw.command, `${context}.command`);
	} else {
		if (!isRecord(raw.agent)) {
			throw new ExtensionManifestError(`${context}.agent must be an object when mode is "agent"`);
		}
		const profile = requireString(raw.agent, "profile", `${context}.agent`);
		const task = optionalString(raw.agent, "task", `${context}.agent`);
		const skillFile =
			raw.agent.skillFile !== undefined
				? assertRelativeSafePath(
						requireString(raw.agent, "skillFile", `${context}.agent`),
						`${context}.agent.skillFile`,
					)
				: undefined;
		if (task === undefined && skillFile === undefined) {
			throw new ExtensionManifestError(`${context}.agent requires either "task" or "skillFile"`);
		}
		let retrieval: WatchAutomationAgentSpec["retrieval"];
		if (isRecord(raw.agent.retrieval)) {
			const datasources = optionalStringArray(raw.agent.retrieval, "datasources", `${context}.agent.retrieval`);
			retrieval = {
				...(typeof raw.agent.retrieval.searchAll === "boolean" ? { searchAll: raw.agent.retrieval.searchAll } : {}),
				...(typeof raw.agent.retrieval.lightfind === "boolean" ? { lightfind: raw.agent.retrieval.lightfind } : {}),
				...(datasources !== undefined ? { datasources } : {}),
			};
		}
		agent = {
			profile,
			...(task !== undefined ? { task } : {}),
			...(skillFile !== undefined ? { skillFile } : {}),
			...(retrieval !== undefined ? { retrieval } : {}),
		};
	}
	return {
		id,
		title,
		...(description !== undefined ? { description } : {}),
		...(folderHints !== undefined && folderHints.length > 0 ? { folderHints } : {}),
		events: rawEvents as WatchEventType[],
		include,
		...(exclude !== undefined ? { exclude } : {}),
		...(typeof raw.debounceMs === "number" && raw.debounceMs > 0 ? { debounceMs: Math.floor(raw.debounceMs) } : {}),
		...(typeof raw.timeoutMs === "number" && raw.timeoutMs > 0 ? { timeoutMs: Math.floor(raw.timeoutMs) } : {}),
		mode,
		...(command !== undefined ? { command } : {}),
		...(typeof raw.appendFiles === "boolean" ? { appendFiles: raw.appendFiles } : {}),
		...(agent !== undefined ? { agent } : {}),
	};
}

function parseActionSpec(raw: unknown, context: string): ActionAutomationSpec {
	if (!isRecord(raw)) throw new ExtensionManifestError(`${context} must be an object`);
	const id = requireString(raw, "id", context);
	const title = requireString(raw, "title", context);
	const description = optionalString(raw, "description", context);
	const selection =
		raw.selection === "single" || raw.selection === "multiple" || raw.selection === "any" ? raw.selection : "any";
	const targetKind =
		raw.targetKind === "file" || raw.targetKind === "folder" || raw.targetKind === "any" ? raw.targetKind : "any";
	const extensions = optionalStringArray(raw, "extensions", context)?.map((ext) =>
		ext.toLowerCase().replace(/^\.+/u, ""),
	);
	const mode = raw.mode === "agent" ? "agent" : raw.mode === "script" ? "script" : undefined;
	if (mode === undefined) {
		throw new ExtensionManifestError(`${context}.mode must be "script" or "agent"`);
	}
	let command: string[] | undefined;
	let agent: ActionAutomationAgentSpec | undefined;
	if (mode === "script") {
		command = validateCommandArray(raw.command, `${context}.command`);
	} else {
		if (!isRecord(raw.agent)) {
			throw new ExtensionManifestError(`${context}.agent must be an object when mode is "agent"`);
		}
		const agentMode = raw.agent.mode === "organize" ? "organize" : "read";
		const prompt = optionalString(raw.agent, "prompt", `${context}.agent`);
		const skillFile =
			raw.agent.skillFile !== undefined
				? assertRelativeSafePath(
						requireString(raw.agent, "skillFile", `${context}.agent`),
						`${context}.agent.skillFile`,
					)
				: undefined;
		if (prompt === undefined && skillFile === undefined) {
			throw new ExtensionManifestError(`${context}.agent requires either "prompt" or "skillFile"`);
		}
		agent = {
			mode: agentMode,
			...(prompt !== undefined ? { prompt } : {}),
			...(skillFile !== undefined ? { skillFile } : {}),
			...(typeof raw.agent.useSkills === "boolean" ? { useSkills: raw.agent.useSkills } : {}),
			...(typeof raw.agent.useMcp === "boolean" ? { useMcp: raw.agent.useMcp } : {}),
		};
	}
	return {
		id,
		title,
		...(description !== undefined ? { description } : {}),
		selection,
		targetKind,
		...(extensions !== undefined ? { extensions } : {}),
		mode,
		...(command !== undefined ? { command } : {}),
		...(agent !== undefined ? { agent } : {}),
		...(typeof raw.supportsDryRun === "boolean" ? { supportsDryRun: raw.supportsDryRun } : {}),
	};
}

function parseAutomationSpec(raw: unknown, context: string): AutomationExtensionSpec {
	if (!isRecord(raw)) throw new ExtensionManifestError(`${context} must be an object`);
	const watch = Array.isArray(raw.watch)
		? raw.watch.map((item, idx) => parseWatchTemplate(item, `${context}.watch[${idx}]`))
		: undefined;
	const actions = Array.isArray(raw.actions)
		? raw.actions.map((item, idx) => parseActionSpec(item, `${context}.actions[${idx}]`))
		: undefined;
	if ((watch === undefined || watch.length === 0) && (actions === undefined || actions.length === 0)) {
		throw new ExtensionManifestError(`${context} must define at least one watch template or action`);
	}
	return {
		...(watch !== undefined ? { watch } : {}),
		...(actions !== undefined ? { actions } : {}),
	};
}

function assertAssetRef(value: string, field: string): string {
	const trimmed = value.trim();
	if (trimmed.length === 0) {
		throw new ExtensionManifestError(`${field} must be a non-empty relative path or https URL`);
	}
	if (/^https:\/\//iu.test(trimmed)) return trimmed;
	if (/^[a-z][a-z0-9+.-]*:/iu.test(trimmed)) {
		throw new ExtensionManifestError(`${field} only allows https URLs or relative paths: ${value}`);
	}
	return assertRelativeSafePath(trimmed, field);
}

function parseManifestScreenshots(raw: unknown, context: string): ExtensionScreenshotSpec[] | undefined {
	if (raw === undefined) return undefined;
	if (!Array.isArray(raw) || raw.length > 8) {
		throw new ExtensionManifestError(`${context}.screenshots must be an array of at most 8 items`);
	}
	const out: ExtensionScreenshotSpec[] = [];
	for (const [idx, item] of raw.entries()) {
		if (typeof item === "string") {
			out.push({ src: assertAssetRef(item, `${context}.screenshots[${idx}]`) });
		} else if (isRecord(item)) {
			const src = assertAssetRef(
				requireString(item, "src", `${context}.screenshots[${idx}]`),
				`${context}.screenshots[${idx}].src`,
			);
			const caption = optionalString(item, "caption", `${context}.screenshots[${idx}]`);
			out.push({ src, ...(caption !== undefined ? { caption } : {}) });
		} else {
			throw new ExtensionManifestError(`${context}.screenshots[${idx}] must be a string or { src, caption? }`);
		}
	}
	return out;
}

const KNOWN_MANIFEST_KEYS = new Set([
	"schemaVersion",
	"id",
	"version",
	"kind",
	"title",
	"description",
	"author",
	"license",
	"icon",
	"screenshots",
	"readme",
	"minAutoragVersion",
	"maxAutoragVersion",
	"minProtocolVersion",
	"platforms",
	"homepage",
	"repository",
	"categories",
	"tags",
	"permissions",
	"configSchema",
	"datasource",
	"automations",
]);

export function parseExtensionManifest(raw: unknown): ExtensionManifest {
	if (!isRecord(raw)) {
		throw new ExtensionManifestError("extension.json must be a JSON object");
	}
	const schemaVersion = raw.schemaVersion;
	if (typeof schemaVersion !== "number" || !Number.isInteger(schemaVersion) || schemaVersion < 1) {
		throw new ExtensionManifestError(
			`extension.schemaVersion must be a positive integer (got ${JSON.stringify(schemaVersion)})`,
		);
	}
	const id = requireString(raw, "id", "extension");
	if (!EXTENSION_ID_PATTERN.test(id)) {
		throw new ExtensionManifestError(`extension.id must match ${EXTENSION_ID_PATTERN} (got ${JSON.stringify(id)})`);
	}
	const version = requireString(raw, "version", "extension");
	if (parseSemver(version) === null) {
		throw new ExtensionManifestError(`extension.version must be valid semver (got ${JSON.stringify(version)})`);
	}
	const kind = requireString(raw, "kind", "extension") as ExtensionKind;
	if (!VALID_KINDS.has(kind)) {
		throw new ExtensionManifestError(
			`extension.kind must be datasource|automation|bundle (got ${JSON.stringify(kind)})`,
		);
	}
	const title = requireString(raw, "title", "extension");
	const description = requireString(raw, "description", "extension");
	const author = requireString(raw, "author", "extension");
	const license = requireString(raw, "license", "extension");
	const rawIcon = optionalString(raw, "icon", "extension");
	const icon = rawIcon !== undefined ? assertAssetRef(rawIcon, "extension.icon") : undefined;
	const screenshots = parseManifestScreenshots(raw.screenshots, "extension");
	const rawReadme = optionalString(raw, "readme", "extension");
	const readme = rawReadme !== undefined ? assertRelativeSafePath(rawReadme, "extension.readme") : undefined;
	const minAutoragVersion = optionalString(raw, "minAutoragVersion", "extension");
	if (minAutoragVersion !== undefined && parseSemver(minAutoragVersion) === null) {
		throw new ExtensionManifestError(`extension.minAutoragVersion must be valid semver`);
	}
	const maxAutoragVersion = optionalString(raw, "maxAutoragVersion", "extension");
	if (maxAutoragVersion !== undefined && parseSemver(maxAutoragVersion) === null) {
		throw new ExtensionManifestError(`extension.maxAutoragVersion must be valid semver`);
	}
	const minProtocolVersion =
		raw.minProtocolVersion === undefined
			? undefined
			: typeof raw.minProtocolVersion === "number" &&
					Number.isInteger(raw.minProtocolVersion) &&
					raw.minProtocolVersion >= 1
				? raw.minProtocolVersion
				: (() => {
						throw new ExtensionManifestError("extension.minProtocolVersion must be a positive integer");
					})();
	const rawPlatforms = optionalStringArray(raw, "platforms", "extension");
	const platforms = rawPlatforms?.map((p) => {
		if (!VALID_PLATFORMS.has(p as ExtensionPlatform)) {
			throw new ExtensionManifestError(`extension.platforms contains invalid platform "${p}"`);
		}
		return p as ExtensionPlatform;
	});
	const homepage = optionalString(raw, "homepage", "extension");
	const repository = optionalString(raw, "repository", "extension");
	const categories = optionalStringArray(raw, "categories", "extension");
	const tags = optionalStringArray(raw, "tags", "extension");
	const permissions = parsePermissions(raw.permissions, "extension.permissions");
	const configSchema =
		raw.configSchema === undefined ? undefined : parseConfigSchema(raw.configSchema, "extension.configSchema");
	const datasource =
		raw.datasource === undefined ? undefined : parseDatasourceSpec(raw.datasource, "extension.datasource");
	const automations =
		raw.automations === undefined ? undefined : parseAutomationSpec(raw.automations, "extension.automations");

	if (kind === "datasource" && datasource === undefined) {
		throw new ExtensionManifestError('extension.datasource is required when kind is "datasource"');
	}
	if (kind === "automation" && automations === undefined) {
		throw new ExtensionManifestError('extension.automations is required when kind is "automation"');
	}
	if (kind === "bundle" && datasource === undefined && automations === undefined) {
		throw new ExtensionManifestError(
			'extension.datasource or extension.automations is required when kind is "bundle"',
		);
	}

	const rawExtra: Record<string, unknown> = {};
	for (const [key, value] of Object.entries(raw)) {
		if (!KNOWN_MANIFEST_KEYS.has(key)) rawExtra[key] = value;
	}

	return {
		schemaVersion,
		id,
		version,
		kind,
		title,
		description,
		author,
		license,
		...(icon !== undefined ? { icon } : {}),
		...(screenshots !== undefined && screenshots.length > 0 ? { screenshots } : {}),
		...(readme !== undefined ? { readme } : {}),
		...(minAutoragVersion !== undefined ? { minAutoragVersion } : {}),
		...(maxAutoragVersion !== undefined ? { maxAutoragVersion } : {}),
		...(minProtocolVersion !== undefined ? { minProtocolVersion } : {}),
		...(platforms !== undefined ? { platforms } : {}),
		...(homepage !== undefined ? { homepage } : {}),
		...(repository !== undefined ? { repository } : {}),
		...(categories !== undefined ? { categories } : {}),
		...(tags !== undefined ? { tags } : {}),
		permissions,
		...(configSchema !== undefined ? { configSchema } : {}),
		...(datasource !== undefined ? { datasource } : {}),
		...(automations !== undefined ? { automations } : {}),
		...(Object.keys(rawExtra).length > 0 ? { rawExtra } : {}),
	};
}

export function loadExtensionManifest(installDir: string): ExtensionManifest {
	const filePath = extensionManifestPath(installDir);
	if (!existsSync(filePath)) {
		throw new ExtensionManifestError(`Extension manifest not found: ${filePath}`);
	}
	let parsed: unknown;
	try {
		parsed = JSON.parse(readFileSync(filePath, "utf8"));
	} catch (error) {
		throw new ExtensionManifestError(
			`Invalid JSON in ${filePath}: ${error instanceof Error ? error.message : String(error)}`,
		);
	}
	return parseExtensionManifest(parsed);
}

export function stripSecretFieldsFromConfig(
	config: Readonly<Record<string, unknown>>,
	manifest: ExtensionManifest,
): Record<string, unknown> {
	const secretPropNames = new Set<string>(manifest.permissions.secrets);
	for (const [key, prop] of Object.entries(manifest.configSchema?.properties ?? {})) {
		if (prop.format === "secret" || prop.secretKey !== undefined) {
			secretPropNames.add(key);
		}
	}
	const clean: Record<string, unknown> = {};
	for (const [key, value] of Object.entries(config)) {
		if (secretPropNames.has(key)) continue;
		clean[key] = value;
	}
	return clean;
}

export function validateExtensionConfig(
	config: Readonly<Record<string, unknown>>,
	manifest: ExtensionManifest,
):
	| { readonly ok: true; readonly normalized: Record<string, unknown> }
	| { readonly ok: false; readonly errors: readonly string[] } {
	const schema = manifest.configSchema;
	const clean = stripSecretFieldsFromConfig(config, manifest);
	if (schema === undefined) return { ok: true, normalized: clean };
	const errors: string[] = [];
	const normalized: Record<string, unknown> = { ...clean };

	for (const [key, prop] of Object.entries(schema.properties)) {
		if (prop.format === "secret" || prop.secretKey !== undefined) continue;
		if (normalized[key] === undefined && prop.default !== undefined) {
			normalized[key] = prop.default;
		}
		const value = normalized[key];
		if (value === undefined) continue;
		if (prop.type === "string" && typeof value !== "string") {
			errors.push(`config.${key} must be a string`);
		} else if (prop.type === "boolean" && typeof value !== "boolean") {
			errors.push(`config.${key} must be a boolean`);
		} else if (prop.type === "number" && (typeof value !== "number" || !Number.isFinite(value))) {
			errors.push(`config.${key} must be a number`);
		} else if (prop.type === "integer" && (typeof value !== "number" || !Number.isInteger(value))) {
			errors.push(`config.${key} must be an integer`);
		} else if (prop.type === "array" && !Array.isArray(value)) {
			errors.push(`config.${key} must be an array`);
		}
		if (prop.enum !== undefined && !prop.enum.includes(value as string | number)) {
			errors.push(`config.${key} must be one of: ${prop.enum.join(", ")}`);
		}
		if (typeof value === "number") {
			if (prop.minimum !== undefined && value < prop.minimum) {
				errors.push(`config.${key} must be >= ${prop.minimum}`);
			}
			if (prop.maximum !== undefined && value > prop.maximum) {
				errors.push(`config.${key} must be <= ${prop.maximum}`);
			}
		}
	}

	for (const req of schema.required ?? []) {
		const prop = schema.properties[req];
		if (prop?.format === "secret" || prop?.secretKey !== undefined) continue;
		const value = normalized[req];
		if (value === undefined || value === null || (typeof value === "string" && value.trim().length === 0)) {
			errors.push(`config.${req} is required`);
		}
	}
	return errors.length === 0 ? { ok: true, normalized } : { ok: false, errors };
}

const KNOWN_LOCKFILE_KEYS = new Set(["schemaVersion", "updatedAt", "extensions"]);
const KNOWN_RECORD_KEYS = new Set([
	"id",
	"version",
	"kind",
	"enabled",
	"installedAt",
	"updatedAt",
	"installPath",
	"integrity",
	"source",
	"approvedPermissions",
	"config",
	"secretKeys",
	"materializedAutomations",
]);

function parseSource(raw: unknown): InstalledExtensionSource | null {
	if (!isRecord(raw) || typeof raw.type !== "string") return null;
	if (raw.type === "local" && typeof raw.localPath === "string") {
		return { type: "local", localPath: raw.localPath };
	}
	if (raw.type === "url" && typeof raw.url === "string" && typeof raw.sha256 === "string") {
		return { type: "url", url: raw.url, sha256: raw.sha256 };
	}
	if (
		raw.type === "registry" &&
		typeof raw.registryUrl === "string" &&
		typeof raw.version === "string" &&
		typeof raw.tarballUrl === "string" &&
		typeof raw.sha256 === "string"
	) {
		const trustTier =
			typeof raw.trustTier === "string" && VALID_TRUST_TIERS.has(raw.trustTier as ExtensionTrustTier)
				? (raw.trustTier as ExtensionTrustTier)
				: undefined;
		return {
			type: "registry",
			registryUrl: raw.registryUrl,
			version: raw.version,
			tarballUrl: raw.tarballUrl,
			sha256: raw.sha256,
			...(trustTier !== undefined ? { trustTier } : {}),
		};
	}
	return null;
}

function parseMaterializedAutomations(raw: unknown): MaterializedWatchBinding[] | undefined {
	if (!Array.isArray(raw)) return undefined;
	const out: MaterializedWatchBinding[] = [];
	for (const entry of raw) {
		if (
			isRecord(entry) &&
			typeof entry.templateId === "string" &&
			typeof entry.automationId === "string" &&
			Array.isArray(entry.paths) &&
			typeof entry.activatedAt === "string"
		) {
			out.push({
				templateId: entry.templateId,
				automationId: entry.automationId,
				paths: entry.paths.filter((p): p is string => typeof p === "string"),
				activatedAt: entry.activatedAt,
			});
		}
	}
	return out;
}

export function emptyInstalledLockfile(now: Date = new Date()): InstalledExtensionsLockfile {
	return {
		schemaVersion: LOCKFILE_SCHEMA_VERSION,
		updatedAt: now.toISOString(),
		extensions: {},
	};
}

export function parseInstalledLockfile(raw: unknown): InstalledExtensionsLockfile {
	if (!isRecord(raw)) {
		throw new ExtensionManifestError("installed.json must be a JSON object");
	}
	const schemaVersion = typeof raw.schemaVersion === "number" ? raw.schemaVersion : LOCKFILE_SCHEMA_VERSION;
	const updatedAt = typeof raw.updatedAt === "string" ? raw.updatedAt : new Date().toISOString();
	const rawExtensions = isRecord(raw.extensions) ? raw.extensions : {};
	const extensions: Record<string, InstalledExtensionRecord> = {};
	for (const [id, entry] of Object.entries(rawExtensions)) {
		if (!isRecord(entry)) continue;
		const source = parseSource(entry.source);
		if (source === null || typeof entry.version !== "string" || typeof entry.installPath !== "string") continue;
		const kind: ExtensionKind =
			typeof entry.kind === "string" && VALID_KINDS.has(entry.kind as ExtensionKind)
				? (entry.kind as ExtensionKind)
				: "datasource";
		let approvedPermissions: ExtensionPermissions;
		try {
			approvedPermissions = parsePermissions(entry.approvedPermissions, `installed.${id}.approvedPermissions`);
		} catch {
			approvedPermissions = { filesystem: "none", network: "none", secrets: [] };
		}
		const extra: Record<string, unknown> = {};
		for (const [key, value] of Object.entries(entry)) {
			if (!KNOWN_RECORD_KEYS.has(key)) extra[key] = value;
		}
		const materializedAutomations = parseMaterializedAutomations(entry.materializedAutomations);
		extensions[id] = {
			id: typeof entry.id === "string" ? entry.id : id,
			version: entry.version,
			kind,
			enabled: entry.enabled !== false,
			installedAt: typeof entry.installedAt === "string" ? entry.installedAt : updatedAt,
			updatedAt: typeof entry.updatedAt === "string" ? entry.updatedAt : updatedAt,
			installPath: entry.installPath,
			integrity: typeof entry.integrity === "string" ? entry.integrity : "",
			source,
			approvedPermissions,
			config: isRecord(entry.config) ? entry.config : {},
			secretKeys: Array.isArray(entry.secretKeys)
				? entry.secretKeys.filter((k): k is string => typeof k === "string")
				: [],
			...(materializedAutomations !== undefined ? { materializedAutomations } : {}),
			...(Object.keys(extra).length > 0 ? { rawExtra: extra } : {}),
		};
	}

	const rawExtra: Record<string, unknown> = {};
	for (const [key, value] of Object.entries(raw)) {
		if (!KNOWN_LOCKFILE_KEYS.has(key)) rawExtra[key] = value;
	}
	return {
		schemaVersion,
		updatedAt,
		extensions,
		...(Object.keys(rawExtra).length > 0 ? { rawExtra } : {}),
	};
}

export function serializeInstalledLockfile(lockfile: InstalledExtensionsLockfile): string {
	const extensions: Record<string, Record<string, unknown>> = {};
	for (const id of Object.keys(lockfile.extensions).sort()) {
		const rec = lockfile.extensions[id]!;
		const { rawExtra, ...known } = rec;
		extensions[id] = {
			...(rawExtra ?? {}),
			...known,
		};
	}
	const { rawExtra, ...rootKnown } = lockfile;
	const payload = {
		...(rawExtra ?? {}),
		...rootKnown,
		extensions,
	};
	return `${JSON.stringify(payload, null, 2)}\n`;
}

function parseRegistryVersionEntry(raw: unknown, context: string): RegistryVersionEntry {
	if (!isRecord(raw)) throw new ExtensionManifestError(`${context} must be an object`);
	const version = requireString(raw, "version", context);
	const tarballUrl = requireString(raw, "tarballUrl", context);
	const sha256 = requireString(raw, "sha256", context);
	const minAutoragVersion = optionalString(raw, "minAutoragVersion", context);
	const maxAutoragVersion = optionalString(raw, "maxAutoragVersion", context);
	const minProtocolVersion =
		typeof raw.minProtocolVersion === "number" && Number.isInteger(raw.minProtocolVersion)
			? raw.minProtocolVersion
			: undefined;
	const rawPlatforms = optionalStringArray(raw, "platforms", context);
	const platforms = rawPlatforms?.filter((p): p is ExtensionPlatform => VALID_PLATFORMS.has(p as ExtensionPlatform));
	const publishedAt = optionalString(raw, "publishedAt", context);
	const permissions =
		raw.permissions !== undefined ? parsePermissions(raw.permissions, `${context}.permissions`) : undefined;
	return {
		version,
		tarballUrl,
		sha256,
		...(minAutoragVersion !== undefined ? { minAutoragVersion } : {}),
		...(maxAutoragVersion !== undefined ? { maxAutoragVersion } : {}),
		...(minProtocolVersion !== undefined ? { minProtocolVersion } : {}),
		...(platforms !== undefined ? { platforms } : {}),
		...(publishedAt !== undefined ? { publishedAt } : {}),
		...(permissions !== undefined ? { permissions } : {}),
	};
}

export function parseRegistryIndex(raw: unknown, registryUrl?: string): ExtensionRegistryIndex {
	if (!isRecord(raw) || !Array.isArray(raw.extensions)) {
		throw new ExtensionManifestError("registry.json must be a JSON object with an `extensions` array");
	}
	const schemaVersion = typeof raw.schemaVersion === "number" ? raw.schemaVersion : REGISTRY_SCHEMA_VERSION;
	const generatedAt = typeof raw.generatedAt === "string" ? raw.generatedAt : new Date().toISOString();
	const extensions: RegistryExtensionEntry[] = [];
	for (const [idx, item] of raw.extensions.entries()) {
		if (!isRecord(item)) continue;
		const ctx = `registry.extensions[${idx}]`;
		const id = requireString(item, "id", ctx);
		if (!EXTENSION_ID_PATTERN.test(id)) continue;
		const version = requireString(item, "version", ctx);
		const kind = requireString(item, "kind", ctx) as ExtensionKind;
		if (!VALID_KINDS.has(kind)) continue;
		const title = requireString(item, "title", ctx);
		const description = requireString(item, "description", ctx);
		const author = requireString(item, "author", ctx);
		const license = optionalString(item, "license", ctx) ?? "MIT";
		const rawTier = optionalString(item, "trustTier", ctx) ?? "community";
		const trustTier: ExtensionTrustTier = VALID_TRUST_TIERS.has(rawTier as ExtensionTrustTier)
			? (rawTier as ExtensionTrustTier)
			: "community";
		const permissions = parsePermissions(item.permissions, `${ctx}.permissions`);
		const tarballUrl = requireString(item, "tarballUrl", ctx);
		const sha256 = requireString(item, "sha256", ctx);
		const categories = optionalStringArray(item, "categories", ctx) ?? [];
		const tags = optionalStringArray(item, "tags", ctx) ?? [];
		const homepage = optionalString(item, "homepage", ctx);
		const repository = optionalString(item, "repository", ctx);
		const iconUrl = optionalString(item, "iconUrl", ctx);
		const readme = typeof item.readme === "string" && item.readme.trim().length > 0 ? item.readme : undefined;
		const screenshots: RegistryExtensionScreenshot[] | undefined = Array.isArray(item.screenshots)
			? item.screenshots
					.flatMap((entry): RegistryExtensionScreenshot[] => {
						if (typeof entry === "string" && entry.trim().length > 0) return [{ url: entry.trim() }];
						if (isRecord(entry) && typeof entry.url === "string" && entry.url.trim().length > 0) {
							const caption =
								typeof entry.caption === "string" && entry.caption.trim().length > 0
									? entry.caption.trim()
									: undefined;
							return [{ url: entry.url.trim(), ...(caption !== undefined ? { caption } : {}) }];
						}
						return [];
					})
					.slice(0, 8)
			: undefined;
		const minAutoragVersion = optionalString(item, "minAutoragVersion", ctx);
		const maxAutoragVersion = optionalString(item, "maxAutoragVersion", ctx);
		const minProtocolVersion =
			typeof item.minProtocolVersion === "number" && Number.isInteger(item.minProtocolVersion)
				? item.minProtocolVersion
				: undefined;
		const rawPlatforms = optionalStringArray(item, "platforms", ctx);
		const platforms = rawPlatforms?.filter((p): p is ExtensionPlatform =>
			VALID_PLATFORMS.has(p as ExtensionPlatform),
		);
		const configSchema =
			item.configSchema === undefined ? undefined : parseConfigSchema(item.configSchema, `${ctx}.configSchema`);
		const capabilities = optionalStringArray(item, "capabilities", ctx);
		const publishedAt = optionalString(item, "publishedAt", ctx);
		const versions = Array.isArray(item.versions)
			? item.versions.map((v, vIdx) => parseRegistryVersionEntry(v, `${ctx}.versions[${vIdx}]`))
			: undefined;

		extensions.push({
			id,
			version,
			kind,
			title,
			description,
			author,
			license,
			...(iconUrl !== undefined ? { iconUrl } : {}),
			...(screenshots !== undefined && screenshots.length > 0 ? { screenshots } : {}),
			...(readme !== undefined ? { readme } : {}),
			trustTier,
			categories,
			tags,
			...(homepage !== undefined ? { homepage } : {}),
			...(repository !== undefined ? { repository } : {}),
			...(minAutoragVersion !== undefined ? { minAutoragVersion } : {}),
			...(maxAutoragVersion !== undefined ? { maxAutoragVersion } : {}),
			...(minProtocolVersion !== undefined ? { minProtocolVersion } : {}),
			...(platforms !== undefined ? { platforms } : {}),
			permissions,
			...(configSchema !== undefined ? { configSchema } : {}),
			...(capabilities !== undefined ? { capabilities } : {}),
			tarballUrl,
			sha256,
			...(publishedAt !== undefined ? { publishedAt } : {}),
			...(versions !== undefined ? { versions } : {}),
		});
	}
	const revoked: RevokedExtensionEntry[] = [];
	if (Array.isArray(raw.revoked)) {
		for (const item of raw.revoked) {
			if (!isRecord(item)) continue;
			const id = typeof item.id === "string" ? item.id.trim() : "";
			const reason = typeof item.reason === "string" ? item.reason.trim() : "";
			if (!EXTENSION_ID_PATTERN.test(id) || reason.length === 0) continue;
			const versions: "*" | readonly string[] | undefined =
				item.versions === "*"
					? "*"
					: Array.isArray(item.versions)
						? item.versions
								.filter((v): v is string => typeof v === "string" && v.trim().length > 0)
								.map((v) => v.trim())
						: undefined;
			if (versions === undefined || (Array.isArray(versions) && versions.length === 0)) continue;
			const revokedAt =
				typeof item.revokedAt === "string" && item.revokedAt.trim().length > 0 ? item.revokedAt.trim() : undefined;
			revoked.push({
				id,
				versions,
				reason,
				...(revokedAt !== undefined ? { revokedAt } : {}),
			});
		}
	}
	return {
		schemaVersion,
		generatedAt,
		...(registryUrl !== undefined ? { registryUrl } : {}),
		extensions,
		...(revoked.length > 0 ? { revoked } : {}),
	};
}

export function isSupportedManifestSchema(schemaVersion: number): boolean {
	return schemaVersion >= 1 && schemaVersion <= EXTENSION_SCHEMA_VERSION;
}
