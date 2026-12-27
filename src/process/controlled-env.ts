export const SAFE_INHERITED_ENV_KEYS: readonly string[] = [
	"HOME",
	"USERPROFILE",
	"HOMEDRIVE",
	"HOMEPATH",
	"APPDATA",
	"LOCALAPPDATA",
	"SystemRoot",
	"SystemDrive",
	"WINDIR",
	"PATHEXT",
	"ComSpec",
	"PATH",
	"TMPDIR",
	"TMP",
	"TEMP",
	"LANG",
	"LC_ALL",
	"NO_COLOR",
	"INL_CACHE_DIR",
	"XDG_CONFIG_HOME",
	"XDG_DATA_HOME",
	"XDG_STATE_HOME",
];

export interface ControlledEnvOptions {
	readonly baseEnv?: NodeJS.ProcessEnv;
	readonly configuredEnv?: Readonly<Record<string, string | undefined>>;
	readonly allowedPrefixes?: readonly string[];
	readonly extraAllowedKeys?: Iterable<string>;
	readonly platform?: NodeJS.Platform;
}

export function getEnvEntry(
	env: NodeJS.ProcessEnv,
	key: string,
	platform: NodeJS.Platform = process.platform,
): string | undefined {
	if (env[key] !== undefined) return env[key];
	if (platform !== "win32") return undefined;
	const target = key.toUpperCase();
	for (const [candidate, value] of Object.entries(env)) {
		if (value !== undefined && candidate.toUpperCase() === target) return value;
	}
	return undefined;
}

export function setEnvEntry(
	env: NodeJS.ProcessEnv,
	key: string,
	value: string,
	platform: NodeJS.Platform = process.platform,
): void {
	if (platform === "win32") {
		const target = key.toUpperCase();
		for (const existing of Object.keys(env)) {
			if (existing !== key && existing.toUpperCase() === target) delete env[existing];
		}
	}
	env[key] = value;
}

export function deleteEnvEntry(
	env: NodeJS.ProcessEnv,
	key: string,
	platform: NodeJS.Platform = process.platform,
): void {
	if (platform !== "win32") {
		delete env[key];
		return;
	}
	const target = key.toUpperCase();
	for (const existing of Object.keys(env)) {
		if (existing.toUpperCase() === target) delete env[existing];
	}
}

export function buildControlledEnv(options: ControlledEnvOptions = {}): NodeJS.ProcessEnv {
	const platform = options.platform ?? process.platform;
	const caseInsensitive = platform === "win32";
	const normalize = (key: string): string => (caseInsensitive ? key.toUpperCase() : key);
	const allowedKeys = new Set(SAFE_INHERITED_ENV_KEYS.map(normalize));
	if (options.extraAllowedKeys !== undefined) {
		for (const key of options.extraAllowedKeys) allowedKeys.add(normalize(key));
	}
	const allowedPrefixes = (options.allowedPrefixes ?? []).map(normalize);
	const isAllowed = (key: string): boolean => {
		const normalized = normalize(key);
		return allowedKeys.has(normalized) || allowedPrefixes.some((prefix) => normalized.startsWith(prefix));
	};

	const env: NodeJS.ProcessEnv = {};
	const canonicalByNormalized = new Map<string, string>();
	const setKey = (key: string, value: string): void => {
		const normalized = normalize(key);
		const existing = canonicalByNormalized.get(normalized);
		if (existing !== undefined && existing !== key) delete env[existing];
		env[key] = value;
		canonicalByNormalized.set(normalized, key);
	};
	const deleteKey = (key: string): void => {
		const normalized = normalize(key);
		const existing = canonicalByNormalized.get(normalized);
		if (existing !== undefined) {
			delete env[existing];
			canonicalByNormalized.delete(normalized);
		}
	};

	for (const [key, value] of Object.entries(options.baseEnv ?? process.env)) {
		if (value !== undefined && isAllowed(key)) setKey(key, value);
	}
	for (const [key, value] of Object.entries(options.configuredEnv ?? {})) {
		if (value === undefined) deleteKey(key);
		else if (isAllowed(key)) setKey(key, value);
	}
	return env;
}
