export const EXTENSION_SCHEMA_VERSION = 1;
export const LOCKFILE_SCHEMA_VERSION = 1;
export const REGISTRY_SCHEMA_VERSION = 1;
export const EXTENSION_PROTOCOL_VERSION = 1;
export const EXTENSION_API_VERSION = 1;

export type ExtensionKind = "datasource" | "automation" | "bundle";
export type ExtensionTrustTier = "official" | "verified" | "community";
export type FilesystemPermission = "none" | "read-only" | "scoped-write";
export type NetworkPermission = "none" | readonly string[];
export type ExtensionPlatform = "darwin" | "linux" | "win32";

export interface ExtensionPermissions {
	readonly filesystem: FilesystemPermission;
	readonly network: NetworkPermission;
	readonly secrets: readonly string[];
}

export type ConfigSchemaPropertyType = "string" | "number" | "integer" | "boolean" | "array";
export type ConfigSchemaStringFormat = "path" | "directory" | "secret" | "url" | "email";

export interface ConfigSchemaProperty {
	readonly type: ConfigSchemaPropertyType;
	readonly title?: string;
	readonly description?: string;
	readonly default?: unknown;
	readonly enum?: readonly (string | number)[];
	readonly format?: ConfigSchemaStringFormat;
	readonly placeholder?: string;
	readonly secretKey?: string;
	readonly items?: { readonly type: "string" | "number" | "integer" };
	readonly minimum?: number;
	readonly maximum?: number;
	readonly dynamicOptions?: boolean;
	readonly dependsOn?: readonly string[];
}

export interface ExtensionConfigSchema {
	readonly type: "object";
	readonly properties: Readonly<Record<string, ConfigSchemaProperty>>;
	readonly required?: readonly string[];
}

export type DatasourceExtensionCapability =
	| "fetch"
	| "healthcheck"
	| "preview"
	| "grep"
	| "searchFilters"
	| "search"
	| "options";

export interface DatasourceChunkingSpec {
	readonly mode?: "auto" | "prechunked";
	readonly maxChunkChars?: number;
}

export type DatasourceFilterMatchMode = "exact" | "contains" | "prefix";

export interface DatasourceFilterSpec {
	readonly field?: string;
	readonly description?: string;
	readonly enum?: readonly (string | number)[];
	readonly match?: DatasourceFilterMatchMode;
}

export interface DatasourceExtensionPolling {
	readonly mode: "none" | "poll" | "cron";
	readonly intervalMs?: number;
	readonly cronExpr?: string;
}

export interface DatasourceExtensionSpec {
	readonly protocol: "stdio-json";
	readonly protocolVersion?: number;
	readonly command: readonly string[];
	readonly defaultPolling?: DatasourceExtensionPolling;
	readonly capabilities?: readonly DatasourceExtensionCapability[];
	readonly contentType?: string;
	readonly tags?: readonly string[];
	readonly semantic?: boolean;
	readonly chunking?: DatasourceChunkingSpec;
	readonly filters?: Readonly<Record<string, DatasourceFilterSpec>>;
}

export type WatchEventType = "create" | "update" | "delete";

export interface WatchAutomationAgentSpec {
	readonly profile: string;
	readonly task?: string;
	readonly skillFile?: string;
	readonly retrieval?: {
		readonly searchAll?: boolean;
		readonly lightfind?: boolean;
		readonly datasources?: readonly string[];
	};
}

export interface WatchAutomationTemplate {
	readonly id: string;
	readonly title: string;
	readonly description?: string;
	readonly folderHints?: readonly string[];
	readonly events: readonly WatchEventType[];
	readonly include: readonly string[];
	readonly exclude?: readonly string[];
	readonly debounceMs?: number;
	readonly timeoutMs?: number;
	readonly mode: "script" | "agent";
	readonly command?: readonly string[];
	readonly appendFiles?: boolean;
	readonly agent?: WatchAutomationAgentSpec;
}

export type ActionSelectionRule = "any" | "single" | "multiple";
export type ActionTargetKind = "any" | "file" | "folder";
export type ActionAgentMode = "read" | "organize";

export interface ActionAutomationAgentSpec {
	readonly mode: ActionAgentMode;
	readonly prompt?: string;
	readonly skillFile?: string;
	readonly useSkills?: boolean;
	readonly useMcp?: boolean;
}

export interface ActionAutomationSpec {
	readonly id: string;
	readonly title: string;
	readonly description?: string;
	readonly selection: ActionSelectionRule;
	readonly targetKind: ActionTargetKind;
	readonly extensions?: readonly string[];
	readonly mode: "script" | "agent";
	readonly command?: readonly string[];
	readonly agent?: ActionAutomationAgentSpec;
	readonly supportsDryRun?: boolean;
}

export interface AutomationExtensionSpec {
	readonly watch?: readonly WatchAutomationTemplate[];
	readonly actions?: readonly ActionAutomationSpec[];
}

export interface ExtensionScreenshotSpec {
	readonly src: string;
	readonly caption?: string;
}

export interface RegistryExtensionScreenshot {
	readonly url: string;
	readonly caption?: string;
}

export interface ExtensionManifest {
	readonly schemaVersion: number;
	readonly id: string;
	readonly version: string;
	readonly kind: ExtensionKind;
	readonly title: string;
	readonly description: string;
	readonly author: string;
	readonly license: string;
	readonly icon?: string;
	readonly screenshots?: readonly ExtensionScreenshotSpec[];
	readonly readme?: string;
	readonly minAutoragVersion?: string;
	readonly maxAutoragVersion?: string;
	readonly minProtocolVersion?: number;
	readonly platforms?: readonly ExtensionPlatform[];
	readonly homepage?: string;
	readonly repository?: string;
	readonly categories?: readonly string[];
	readonly tags?: readonly string[];
	readonly permissions: ExtensionPermissions;
	readonly configSchema?: ExtensionConfigSchema;
	readonly datasource?: DatasourceExtensionSpec;
	readonly automations?: AutomationExtensionSpec;
	readonly rawExtra?: Readonly<Record<string, unknown>>;
}

export type InstalledExtensionSource =
	| {
			readonly type: "registry";
			readonly registryUrl: string;
			readonly version: string;
			readonly tarballUrl: string;
			readonly sha256: string;
			readonly trustTier?: ExtensionTrustTier;
	  }
	| {
			readonly type: "local";
			readonly localPath: string;
	  }
	| {
			readonly type: "url";
			readonly url: string;
			readonly sha256: string;
	  };

export interface MaterializedWatchBinding {
	readonly templateId: string;
	readonly automationId: string;
	readonly paths: readonly string[];
	readonly activatedAt: string;
}

export interface InstalledExtensionRecord {
	readonly id: string;
	readonly version: string;
	readonly kind: ExtensionKind;
	readonly enabled: boolean;
	readonly installedAt: string;
	readonly updatedAt: string;
	readonly installPath: string;
	readonly integrity: string;
	readonly source: InstalledExtensionSource;
	readonly approvedPermissions: ExtensionPermissions;
	readonly config: Readonly<Record<string, unknown>>;
	readonly secretKeys: readonly string[];
	readonly materializedAutomations?: readonly MaterializedWatchBinding[];
	readonly rawExtra?: Readonly<Record<string, unknown>>;
}

export interface InstalledExtensionsLockfile {
	readonly schemaVersion: number;
	readonly updatedAt: string;
	readonly extensions: Readonly<Record<string, InstalledExtensionRecord>>;
	readonly rawExtra?: Readonly<Record<string, unknown>>;
}

export interface RegistryVersionEntry {
	readonly version: string;
	readonly minAutoragVersion?: string;
	readonly maxAutoragVersion?: string;
	readonly minProtocolVersion?: number;
	readonly platforms?: readonly ExtensionPlatform[];
	readonly tarballUrl: string;
	readonly sha256: string;
	readonly publishedAt?: string;
	readonly permissions?: ExtensionPermissions;
}

export interface RegistryExtensionEntry {
	readonly id: string;
	readonly version: string;
	readonly kind: ExtensionKind;
	readonly title: string;
	readonly description: string;
	readonly author: string;
	readonly license: string;
	readonly iconUrl?: string;
	readonly screenshots?: readonly RegistryExtensionScreenshot[];
	readonly readme?: string;
	readonly trustTier: ExtensionTrustTier;
	readonly categories: readonly string[];
	readonly tags: readonly string[];
	readonly homepage?: string;
	readonly repository?: string;
	readonly minAutoragVersion?: string;
	readonly maxAutoragVersion?: string;
	readonly minProtocolVersion?: number;
	readonly platforms?: readonly ExtensionPlatform[];
	readonly permissions: ExtensionPermissions;
	readonly configSchema?: ExtensionConfigSchema;
	readonly capabilities?: readonly string[];
	readonly tarballUrl: string;
	readonly sha256: string;
	readonly publishedAt?: string;
	readonly versions?: readonly RegistryVersionEntry[];
}

export interface RevokedExtensionEntry {
	readonly id: string;
	readonly versions: "*" | readonly string[];
	readonly reason: string;
	readonly revokedAt?: string;
}

export interface ExtensionRegistryIndex {
	readonly schemaVersion: number;
	readonly generatedAt: string;
	readonly registryUrl?: string;
	readonly extensions: readonly RegistryExtensionEntry[];
	readonly revoked?: readonly RevokedExtensionEntry[];
}

export type CompatibilityFailureReason =
	| "schema-unsupported"
	| "protocol-unsupported"
	| "autorag-version-too-old"
	| "autorag-version-too-new"
	| "platform-unsupported";

export type CompatibilityStatus =
	| { readonly compatible: true }
	| {
			readonly compatible: false;
			readonly reason: CompatibilityFailureReason;
			readonly message: string;
	  };

export interface ExtensionHostInfo {
	readonly autoragVersion: string;
	readonly protocolVersion?: number;
	readonly platform?: NodeJS.Platform;
}
