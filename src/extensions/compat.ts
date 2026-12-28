import {
	type CompatibilityStatus,
	EXTENSION_PROTOCOL_VERSION,
	EXTENSION_SCHEMA_VERSION,
	type ExtensionHostInfo,
	type ExtensionManifest,
	type ExtensionPlatform,
	type RegistryExtensionEntry,
	type RegistryVersionEntry,
} from "./types.ts";

interface ParsedSemver {
	readonly major: number;
	readonly minor: number;
	readonly patch: number;
	readonly prerelease: readonly string[];
}

const SEMVER_PATTERN = /^v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$/u;

export function parseSemver(raw: string): ParsedSemver | null {
	const match = SEMVER_PATTERN.exec(raw.trim());
	if (match === null) return null;
	const major = Number(match[1]);
	const minor = Number(match[2]);
	const patch = Number(match[3]);
	if (!Number.isSafeInteger(major) || !Number.isSafeInteger(minor) || !Number.isSafeInteger(patch)) return null;
	const prerelease = match[4] ? match[4].split(".") : [];
	return { major, minor, patch, prerelease };
}

export function compareSemver(a: string, b: string): number {
	const pa = parseSemver(a);
	const pb = parseSemver(b);
	if (pa === null || pb === null) return a.localeCompare(b);
	if (pa.major !== pb.major) return pa.major - pb.major;
	if (pa.minor !== pb.minor) return pa.minor - pb.minor;
	if (pa.patch !== pb.patch) return pa.patch - pb.patch;
	if (pa.prerelease.length === 0 && pb.prerelease.length === 0) return 0;
	if (pa.prerelease.length === 0) return 1;
	if (pb.prerelease.length === 0) return -1;
	const len = Math.max(pa.prerelease.length, pb.prerelease.length);
	for (let i = 0; i < len; i += 1) {
		const sa = pa.prerelease[i];
		const sb = pb.prerelease[i];
		if (sa === undefined) return -1;
		if (sb === undefined) return 1;
		const na = /^\d+$/u.test(sa) ? Number(sa) : null;
		const nb = /^\d+$/u.test(sb) ? Number(sb) : null;
		if (na !== null && nb !== null && na !== nb) return na - nb;
		if (na !== null && nb === null) return -1;
		if (na === null && nb !== null) return 1;
		if (sa !== sb) return sa.localeCompare(sb);
	}
	return 0;
}

export function checkVersionConstraints(
	spec: {
		readonly schemaVersion?: number;
		readonly minAutoragVersion?: string;
		readonly maxAutoragVersion?: string;
		readonly minProtocolVersion?: number;
		readonly platforms?: readonly ExtensionPlatform[];
	},
	host: ExtensionHostInfo,
): CompatibilityStatus {
	const hostProtocol = host.protocolVersion ?? EXTENSION_PROTOCOL_VERSION;
	const hostPlatform = host.platform ?? process.platform;
	if (spec.schemaVersion !== undefined && spec.schemaVersion > EXTENSION_SCHEMA_VERSION) {
		return {
			compatible: false,
			reason: "schema-unsupported",
			message: `Extension uses manifest schema v${spec.schemaVersion}, but this host supports up to v${EXTENSION_SCHEMA_VERSION}. Upgrade AutoRAG/Dazzi to load it.`,
		};
	}
	const requiredProtocol = spec.minProtocolVersion ?? 1;
	if (requiredProtocol > hostProtocol) {
		return {
			compatible: false,
			reason: "protocol-unsupported",
			message: `Extension requires protocol v${requiredProtocol}, but this host supports up to v${hostProtocol}.`,
		};
	}
	if (spec.platforms !== undefined && spec.platforms.length > 0) {
		if (!spec.platforms.includes(hostPlatform as ExtensionPlatform)) {
			return {
				compatible: false,
				reason: "platform-unsupported",
				message: `Extension supports ${spec.platforms.join(", ")}, not ${hostPlatform}.`,
			};
		}
	}
	if (spec.minAutoragVersion !== undefined && compareSemver(host.autoragVersion, spec.minAutoragVersion) < 0) {
		return {
			compatible: false,
			reason: "autorag-version-too-old",
			message: `Extension requires AutoRAG >= ${spec.minAutoragVersion}, current version is ${host.autoragVersion}.`,
		};
	}
	if (spec.maxAutoragVersion !== undefined && compareSemver(host.autoragVersion, spec.maxAutoragVersion) > 0) {
		return {
			compatible: false,
			reason: "autorag-version-too-new",
			message: `Extension supports AutoRAG <= ${spec.maxAutoragVersion}, current version is ${host.autoragVersion}.`,
		};
	}
	return { compatible: true };
}

export function checkExtensionCompatibility(manifest: ExtensionManifest, host: ExtensionHostInfo): CompatibilityStatus {
	return checkVersionConstraints(
		{
			schemaVersion: manifest.schemaVersion,
			minAutoragVersion: manifest.minAutoragVersion,
			maxAutoragVersion: manifest.maxAutoragVersion,
			minProtocolVersion: manifest.datasource?.protocolVersion ?? manifest.minProtocolVersion,
			platforms: manifest.platforms,
		},
		host,
	);
}

export interface ResolvedRegistryRelease {
	readonly version: string;
	readonly tarballUrl: string;
	readonly sha256: string;
	readonly permissions: RegistryExtensionEntry["permissions"];
	readonly minAutoragVersion?: string;
	readonly maxAutoragVersion?: string;
	readonly minProtocolVersion?: number;
	readonly platforms?: readonly ExtensionPlatform[];
	readonly compatibility: CompatibilityStatus;
}

export function selectCompatibleRegistryVersion(
	entry: RegistryExtensionEntry,
	host: ExtensionHostInfo,
): ResolvedRegistryRelease {
	const candidates: RegistryVersionEntry[] = [];
	if (entry.versions !== undefined && entry.versions.length > 0) {
		candidates.push(...entry.versions);
	}
	if (!candidates.some((v) => v.version === entry.version)) {
		candidates.push({
			version: entry.version,
			minAutoragVersion: entry.minAutoragVersion,
			maxAutoragVersion: entry.maxAutoragVersion,
			minProtocolVersion: entry.minProtocolVersion,
			platforms: entry.platforms,
			tarballUrl: entry.tarballUrl,
			sha256: entry.sha256,
			publishedAt: entry.publishedAt,
			permissions: entry.permissions,
		});
	}
	candidates.sort((a, b) => compareSemver(b.version, a.version));

	let latestIncompatible: ResolvedRegistryRelease | undefined;
	for (const candidate of candidates) {
		const compatibility = checkVersionConstraints(
			{
				minAutoragVersion: candidate.minAutoragVersion,
				maxAutoragVersion: candidate.maxAutoragVersion,
				minProtocolVersion: candidate.minProtocolVersion,
				platforms: candidate.platforms,
			},
			host,
		);
		const resolved: ResolvedRegistryRelease = {
			version: candidate.version,
			tarballUrl: candidate.tarballUrl,
			sha256: candidate.sha256,
			permissions: candidate.permissions ?? entry.permissions,
			...(candidate.minAutoragVersion !== undefined ? { minAutoragVersion: candidate.minAutoragVersion } : {}),
			...(candidate.maxAutoragVersion !== undefined ? { maxAutoragVersion: candidate.maxAutoragVersion } : {}),
			...(candidate.minProtocolVersion !== undefined ? { minProtocolVersion: candidate.minProtocolVersion } : {}),
			...(candidate.platforms !== undefined ? { platforms: candidate.platforms } : {}),
			compatibility,
		};
		if (compatibility.compatible) return resolved;
		latestIncompatible ??= resolved;
	}

	return (
		latestIncompatible ?? {
			version: entry.version,
			tarballUrl: entry.tarballUrl,
			sha256: entry.sha256,
			permissions: entry.permissions,
			compatibility: {
				compatible: false,
				reason: "autorag-version-too-old",
				message: "No compatible extension version found.",
			},
		}
	);
}
