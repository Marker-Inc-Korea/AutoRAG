export interface MinSyncReleaseAssetSpec {
	readonly name: string;
	readonly downloadUrl: string;
	readonly sha256: string;
}

export interface InstallMinSyncReleaseOptions {
	readonly version: string;
	readonly arch: string;
	readonly destination?: string;
	readonly overrideSha256?: string;
	readonly token?: string;
	readonly fetchImpl?: typeof fetch;
}

export interface InstalledMinSyncRelease {
	readonly version: string;
	readonly asset: string;
	readonly destination: string;
	readonly sha256: string;
}

export function targetTripleForArch(arch: string): string;
export function selectLinuxReleaseAsset(
	release: {
		readonly tag_name?: string;
		readonly assets?: readonly {
			readonly name?: string;
			readonly browser_download_url?: string;
			readonly digest?: string;
		}[];
	},
	arch: string,
	overrideSha256?: string,
): MinSyncReleaseAssetSpec;
export function installMinSyncRelease(
	options: InstallMinSyncReleaseOptions,
): Promise<InstalledMinSyncRelease>;
