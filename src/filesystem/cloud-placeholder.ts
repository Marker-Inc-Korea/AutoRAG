import { execFile } from "node:child_process";
import { realpathSync } from "node:fs";
import { lstat, readdir } from "node:fs/promises";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);

/**
 * Darwin `SF_DATALESS` (st_flags): the file's data lives only in the cloud. `UF_DATALESS` is not a flag;
 * `0x8000` is `UF_HIDDEN`, which dotfiles carry, so it must never be read as a placeholder marker.
 */
export const SF_DATALESS = 0x4000_0000;
export const FILE_PROVIDER_XATTR = "com.apple.file-provider-domain-id";

export const WINDOWS_FILE_ATTRIBUTE_PINNED = 0x0008_0000;
export const WINDOWS_FILE_ATTRIBUTE_UNPINNED = 0x0010_0000;
export const WINDOWS_FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS = 0x0040_0000;

const MAC_CLOUD_PATH_MARKERS = ["/Library/CloudStorage/", "/Library/Mobile Documents/"] as const;

const WINDOWS_CLOUD_PATH_MARKERS = [
	"\\OneDrive",
	"/OneDrive",
	"\\Google Drive",
	"/Google Drive",
	"\\GoogleDriveFS",
	"/GoogleDriveFS",
	"\\My Drive",
	"/My Drive",
	"\\Shared drives",
	"/Shared drives",
] as const;

export function pathLooksLikeCloudRoot(target: string): boolean {
	const normalized = target.replaceAll("\\", "/");
	return (
		MAC_CLOUD_PATH_MARKERS.some((marker) => normalized.includes(marker)) ||
		WINDOWS_CLOUD_PATH_MARKERS.some((marker) => normalized.toLowerCase().includes(marker.toLowerCase()))
	);
}

export function homeCloudRoots(home = homedir()): readonly string[] {
	const normalizedHome = home.replaceAll("\\", "/").replace(/\/+$/, "");
	return [`${normalizedHome}/Library/CloudStorage`, `${normalizedHome}/Library/Mobile Documents`];
}

export function datalessFromDarwinFlags(flags: number): boolean {
	return Number.isFinite(flags) && ((flags >>> 0) & SF_DATALESS) !== 0;
}

// Windows 11 OneDrive online-only placeholders carry FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS without FILE_ATTRIBUTE_OFFLINE.
export function datalessFromWindowsAttributes(attributes: number): boolean {
	return Number.isFinite(attributes) && (attributes & WINDOWS_FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS) !== 0;
}

export type CloudProvider = "icloud" | "google-drive" | "onedrive" | "dropbox" | "file-provider";

export function cloudProviderFromPath(target: string): CloudProvider {
	const lower = target.toLowerCase();
	if (lower.includes("googledrive") || lower.includes("google drive") || lower.includes("drivefs"))
		return "google-drive";
	if (lower.includes("onedrive")) return "onedrive";
	if (lower.includes("dropbox")) return "dropbox";
	if (lower.includes("mobile documents") || lower.includes("clouddocs")) return "icloud";
	return "file-provider";
}

export function cloudProviderFromDomain(domain: string): CloudProvider {
	const lower = domain.toLowerCase();
	if (lower.includes("clouddocs") || lower.includes("icloud")) return "icloud";
	if (lower.includes("google")) return "google-drive";
	if (lower.includes("onedrive")) return "onedrive";
	if (lower.includes("dropbox")) return "dropbox";
	return "file-provider";
}

export interface CloudDirEntry {
	readonly name: string;
	readonly isDirectory: () => boolean;
}

function normalizeCloudPath(value: string): string {
	let normalized = value.replaceAll("\\", "/");
	if (normalized.length > 1) normalized = normalized.replace(/\/+$/u, "");
	return normalized;
}

export function isPathInside(target: string, parent: string): boolean {
	const normalizedParent = normalizeCloudPath(parent);
	if (normalizedParent === "") return false;
	const left = normalizeCloudPath(target);
	const [a, b] =
		process.platform === "win32" ? [left.toLowerCase(), normalizedParent.toLowerCase()] : [left, normalizedParent];
	return a === b || a.startsWith(`${b}/`);
}

export type CloudRootKind = "file-provider" | "cloud-files" | "network";

export interface CloudRoot {
	readonly path: string;
	readonly kind: CloudRootKind;
}

export function canonicalPath(value: string): string {
	try {
		return realpathSync(value);
	} catch {
		return value;
	}
}

export function canonicalPathMapper(searchRoots: readonly string[]): (path: string) => string {
	const forms = searchRoots
		.map((root) => ({ raw: normalizeCloudPath(root), canonical: normalizeCloudPath(canonicalPath(root)) }))
		.filter(({ raw, canonical }) => raw !== "" && raw !== canonical)
		.sort((left, right) => right.raw.length - left.raw.length);
	if (forms.length === 0) return (path) => path;
	return (path) => {
		const normalized = normalizeCloudPath(path);
		for (const { raw, canonical } of forms) {
			if (isPathInside(normalized, raw)) return `${canonical}${normalized.slice(raw.length)}`;
		}
		return path;
	};
}

export interface CloudScope {
	readonly insideCloudRoot: boolean;
	readonly nestedCloudRoots: readonly CloudRoot[];
}

export function cloudScope(searchRoot: string, cloudRoots: readonly CloudRoot[]): CloudScope {
	const canonicalSearchRoot = canonicalPath(searchRoot);
	const roots = cloudRoots.map((root) => ({ path: canonicalPath(root.path), kind: root.kind }));
	return {
		insideCloudRoot: roots.some((root) => isPathInside(canonicalSearchRoot, root.path)),
		nestedCloudRoots: roots.filter(
			(root) => isPathInside(root.path, canonicalSearchRoot) && !isPathInside(canonicalSearchRoot, root.path),
		),
	};
}

export type CloudEvictResult = { readonly ok: true } | { readonly ok: false; readonly message: string };

export interface CloudFileProbe {
	cloudRoots(searchRoots: readonly string[]): Promise<readonly CloudRoot[]>;
	datalessAmong(paths: readonly string[]): Promise<ReadonlySet<string>>;
	providerOf(path: string): Promise<CloudProvider | undefined>;
	canRelease(provider: CloudProvider | undefined): boolean;
	evict(path: string): Promise<CloudEvictResult>;
}

const STAT_BATCH = 200;

export interface CloudExecOptions {
	readonly timeoutMs?: number;
	readonly maxBuffer?: number;
}

export type CloudExec = (
	file: string,
	args: readonly string[],
	options?: CloudExecOptions,
) => Promise<{ readonly stdout: string; readonly stderr: string }>;

const defaultCloudExec: CloudExec = (file, args, options) =>
	execFileAsync(file, [...args], {
		timeout: options?.timeoutMs ?? 30_000,
		...(options?.maxBuffer === undefined ? {} : { maxBuffer: options.maxBuffer }),
	});

/**
 * JXA escaped into `osascript -l JavaScript`. It calls `evictUbiquitousItemAtURLError` — the one public
 * Foundation release call that works for every File Provider measured here (iCloud, Google Drive, OneDrive, Dropbox),
 * with no helper binary and no entitlement.
 *
 * The failed eviction's NSError out-param must never be read: on a refusal, dereferencing it segfaults
 * osascript (measured exit 139). The program passes a Ref and ignores it; a useful refusal reason comes from
 * the file's resource keys instead, which are safe to read. The target path is the helper's last argument.
 */
const JXA_RELEASE_PROGRAM = `ObjC.import("Foundation");
function run(argv) {
	var url = $.NSURL.fileURLWithPath(argv[0]);
	var errorRef = Ref();
	var released = $.NSFileManager.defaultManager.evictUbiquitousItemAtURLError(url, errorRef);
	if (released) return JSON.stringify({ ok: true });
	function resourceValue(key) {
		var ref = Ref();
		if (!url.getResourceValueForKeyError(ref, key, null)) return null;
		var value = ref[0];
		return value === undefined || value === null ? null : ObjC.unwrap(value);
	}
	return JSON.stringify({
		ok: false,
		isUploaded: resourceValue($.NSURLUbiquitousItemIsUploadedKey),
		isUploading: resourceValue($.NSURLUbiquitousItemIsUploadingKey),
		downloadingStatus: resourceValue($.NSURLUbiquitousItemDownloadingStatusKey)
	});
}`;

const RELEASABLE_DARWIN_PROVIDERS: Readonly<Partial<Record<CloudProvider, true>>> = {
	icloud: true,
	"google-drive": true,
	onedrive: true,
	dropbox: true,
};

interface ReleaseOutcome {
	readonly ok: boolean;
	readonly isUploaded?: unknown;
	readonly isUploading?: unknown;
	readonly downloadingStatus?: unknown;
}

function parseReleaseOutcome(stdout: string): ReleaseOutcome | undefined {
	let parsed: unknown;
	try {
		parsed = JSON.parse(stdout.trim());
	} catch {
		return undefined;
	}
	if (typeof parsed !== "object" || parsed === null || !("ok" in parsed) || typeof parsed.ok !== "boolean") {
		return undefined;
	}
	return {
		ok: parsed.ok,
		...("isUploaded" in parsed ? { isUploaded: parsed.isUploaded } : {}),
		...("isUploading" in parsed ? { isUploading: parsed.isUploading } : {}),
		...("downloadingStatus" in parsed ? { downloadingStatus: parsed.downloadingStatus } : {}),
	};
}

function describeReleaseRefusal(outcome: ReleaseOutcome): string {
	if (outcome.isUploading === true) return "The file is still uploading to the cloud, so it cannot be released yet.";
	if (outcome.isUploaded === false)
		return "The file has not finished uploading to the cloud, so it cannot be released yet.";
	const status = typeof outcome.downloadingStatus === "string" ? outcome.downloadingStatus : "unknown";
	return `The cloud provider declined to release the local copy (download status ${status}).`;
}

function describeReleaseHelperFailure(error: unknown): string {
	const failure = error as { signal?: unknown; killed?: unknown; code?: unknown; stderr?: unknown };
	const parts: string[] = [];
	if (failure.killed === true || typeof failure.signal === "string") {
		parts.push(`the helper was killed${typeof failure.signal === "string" ? ` by ${failure.signal}` : ""}`);
	} else if (typeof failure.code === "number") {
		parts.push(`the helper exited with code ${failure.code}`);
	}
	const stderr = typeof failure.stderr === "string" ? failure.stderr.trim() : "";
	if (stderr !== "") parts.push(stderr);
	if (parts.length === 0) parts.push(error instanceof Error ? error.message : String(error));
	return `osascript could not release the local copy: ${parts.join("; ")}`;
}

async function defaultDarwinReadDir(path: string): Promise<readonly CloudDirEntry[]> {
	const entries = await readdir(path, { withFileTypes: true });
	return entries.map((entry) => ({ name: entry.name, isDirectory: () => entry.isDirectory() }));
}

export const XATTR_BATCH = 200;

const DARWIN_NON_STORAGE_FILE_SYSTEMS: Readonly<Record<string, true>> = { autofs: true };

const DARWIN_LOCAL_MOUNT_OPTION = "local";

export interface DarwinMount {
	readonly device: string;
	readonly mountPoint: string;
	readonly fileSystem: string;
	readonly options: readonly string[];
}

export function parseDarwinMounts(stdout: string): DarwinMount[] {
	const mounts: DarwinMount[] = [];
	for (const line of stdout.split("\n")) {
		if (line.trim() === "") continue;
		const open = line.lastIndexOf(" (");
		if (open <= 0 || !line.endsWith(")")) continue;
		const head = line.slice(0, open);
		const on = head.indexOf(" on ");
		if (on <= 0) continue;
		const mountPoint = head.slice(on + " on ".length);
		if (mountPoint === "") continue;
		const fields = line
			.slice(open + 2, -1)
			.split(",")
			.map((field) => field.trim())
			.filter((field) => field !== "");
		mounts.push({
			device: head.slice(0, on),
			mountPoint,
			fileSystem: fields[0] ?? "",
			options: fields.slice(1),
		});
	}
	return mounts;
}

export function networkMountPoints(mounts: readonly DarwinMount[]): readonly string[] {
	const points: string[] = [];
	const seen = new Set<string>();
	for (const mount of mounts) {
		if (DARWIN_NON_STORAGE_FILE_SYSTEMS[mount.fileSystem] === true) continue;
		if (mount.options.includes(DARWIN_LOCAL_MOUNT_OPTION)) continue;
		if (seen.has(mount.mountPoint)) continue;
		seen.add(mount.mountPoint);
		points.push(mount.mountPoint);
	}
	return points;
}

export function parseXattrValues(stdout: string, candidates: readonly string[]): ReadonlyMap<string, string> {
	const values = new Map<string, string>();
	if (candidates.length === 0) return values;
	const ordered = [...candidates].sort((left, right) => right.length - left.length);
	for (const line of stdout.split("\n")) {
		if (line === "") continue;
		for (const candidate of ordered) {
			if (line.startsWith(`${candidate}: `)) {
				values.set(candidate, line.slice(candidate.length + 2));
				break;
			}
		}
	}
	return values;
}

export interface DarwinCloudProbeOptions {
	readonly exec?: CloudExec;
	readonly readDir?: (path: string) => Promise<readonly CloudDirEntry[]>;
	readonly home?: string;
}

export class DarwinCloudProbe implements CloudFileProbe {
	private readonly exec: CloudExec;
	private readonly readDir: (path: string) => Promise<readonly CloudDirEntry[]>;
	private readonly home: string;

	constructor(options: DarwinCloudProbeOptions = {}) {
		this.exec = options.exec ?? defaultCloudExec;
		this.readDir = options.readDir ?? defaultDarwinReadDir;
		this.home = options.home ?? homedir();
	}

	async cloudRoots(searchRoots: readonly string[] = []): Promise<readonly CloudRoot[]> {
		const roots: CloudRoot[] = [];
		const seen = new Set<string>();
		const add = (path: string, kind: CloudRootKind): void => {
			const canonical = canonicalPath(path);
			const key = normalizeCloudPath(canonical);
			if (key === "" || seen.has(key)) return;
			seen.add(key);
			roots.push({ path: canonical, kind });
		};
		const [cloudStorage, mobileDocuments] = homeCloudRoots(this.home);
		for (const entry of (await this.tryReadDir(cloudStorage)) ?? []) {
			if (entry.isDirectory()) add(join(cloudStorage, entry.name), "file-provider");
		}
		if ((await this.tryReadDir(mobileDocuments)) !== undefined) add(mobileDocuments, "file-provider");
		for (const mountPoint of await this.networkMountPoints()) add(mountPoint, "network");
		for (const directory of await this.fileProviderDirectories(searchRoots)) add(directory, "file-provider");
		return roots;
	}

	private async networkMountPoints(): Promise<readonly string[]> {
		try {
			const { stdout } = await this.exec("/sbin/mount", [], { timeoutMs: 10_000, maxBuffer: 4 * 1024 * 1024 });
			return networkMountPoints(parseDarwinMounts(stdout));
		} catch {
			return [];
		}
	}

	private async fileProviderDirectories(searchRoots: readonly string[]): Promise<readonly string[]> {
		if (searchRoots.length === 0) return [];
		const candidates = new Set<string>();
		for (const searchRoot of searchRoots) {
			const canonical = canonicalPath(searchRoot);
			for (let cursor = canonical; ; cursor = dirname(cursor)) {
				candidates.add(cursor);
				const parent = dirname(cursor);
				if (parent === cursor) break;
			}
			for (const entry of (await this.tryReadDir(canonical)) ?? []) {
				if (entry.isDirectory()) candidates.add(join(canonical, entry.name));
			}
		}
		const paths = [...candidates];
		const managed: string[] = [];
		for (let start = 0; start < paths.length; start += XATTR_BATCH) {
			for (const path of (await this.xattrValues(paths.slice(start, start + XATTR_BATCH))).keys())
				managed.push(path);
		}
		return managed;
	}

	private async xattrValues(paths: readonly string[]): Promise<ReadonlyMap<string, string>> {
		try {
			const { stdout } = await this.exec("/usr/bin/xattr", ["-v", "-p", FILE_PROVIDER_XATTR, ...paths], {
				timeoutMs: 15_000,
				maxBuffer: 8 * 1024 * 1024,
			});
			return parseXattrValues(stdout, paths);
		} catch (error) {
			const failure = error as { stdout?: unknown };
			return typeof failure.stdout === "string" ? parseXattrValues(failure.stdout, paths) : new Map();
		}
	}

	private async tryReadDir(path: string): Promise<readonly CloudDirEntry[] | undefined> {
		try {
			return await this.readDir(path);
		} catch {
			return undefined;
		}
	}

	async datalessAmong(paths: readonly string[]): Promise<ReadonlySet<string>> {
		const dataless = new Set<string>();
		const record = (path: string, flags: string | undefined): void => {
			if (datalessFromDarwinFlags(Number.parseInt(flags ?? "", 10))) dataless.add(path);
		};
		for (let start = 0; start < paths.length; start += STAT_BATCH) {
			const batch = paths.slice(start, start + STAT_BATCH);
			const outcome = await this.statFlags(batch);
			if (outcome.kind === "flags") {
				for (const [index, path] of batch.entries()) record(path, outcome.flags[index]);
			} else if (outcome.kind === "unreadable-path") {
				for (const path of batch) {
					const single = await this.statFlags([path]);
					if (single.kind === "flags") record(path, single.flags[0]);
				}
			}
		}
		return dataless;
	}

	private async statFlags(
		paths: readonly string[],
	): Promise<
		| { readonly kind: "flags"; readonly flags: readonly string[] }
		| { readonly kind: "unreadable-path" | "unanswered" }
	> {
		try {
			const { stdout } = await this.exec("/usr/bin/stat", ["-f", "%f", ...paths], {
				timeoutMs: 30_000,
				maxBuffer: 4 * 1024 * 1024,
			});
			return { kind: "flags", flags: stdout.split("\n").filter(Boolean) };
		} catch (error) {
			const failure = error as { killed?: unknown; code?: unknown };
			return {
				kind: failure.killed !== true && typeof failure.code === "number" ? "unreadable-path" : "unanswered",
			};
		}
	}

	async providerOf(path: string): Promise<CloudProvider | undefined> {
		const domain = await readFileProviderDomainUpwards(path);
		return domain === undefined ? undefined : cloudProviderFromDomain(domain);
	}

	canRelease(provider: CloudProvider | undefined): boolean {
		return provider !== undefined && RELEASABLE_DARWIN_PROVIDERS[provider] === true;
	}

	async evict(path: string): Promise<CloudEvictResult> {
		let stdout: string;
		try {
			stdout = (
				await this.exec("/usr/bin/osascript", ["-l", "JavaScript", "-e", JXA_RELEASE_PROGRAM, path], {
					timeoutMs: 30_000,
				})
			).stdout;
		} catch (error) {
			return { ok: false, message: describeReleaseHelperFailure(error) };
		}
		const outcome = parseReleaseOutcome(stdout);
		if (outcome === undefined) {
			const detail = stdout.trim();
			return {
				ok: false,
				message: `osascript returned no release result${detail === "" ? "" : `: ${detail}`}`,
			};
		}
		return outcome.ok ? { ok: true } : { ok: false, message: describeReleaseRefusal(outcome) };
	}
}

export const WINDOWS_ATTRIBUTE_BATCH = 100;

export interface PowerShellResult {
	readonly ok: boolean;
	readonly stdout: string;
	readonly stderr: string;
}

export type PowerShellRunner = (script: string, timeoutMs: number) => Promise<PowerShellResult>;

export interface WindowsSyncRoot {
	readonly path: string;
	readonly label: string;
}

export function buildWindowsAttributeScript(paths: readonly string[]): string {
	return (
		"[Console]::OutputEncoding=[System.Text.Encoding]::UTF8\n" +
		"$ErrorActionPreference='SilentlyContinue'\n" +
		`foreach($p in @(${paths.map(quotePowerShell).join(",")})){` +
		"$i=Get-Item -LiteralPath $p -Force -ErrorAction SilentlyContinue;" +
		"if($null -eq $i){'ERR'}else{$i.Attributes.value__}}\n"
	);
}

export function buildWindowsSyncRootsScript(): string {
	return (
		"[Console]::OutputEncoding=[System.Text.Encoding]::UTF8\n" +
		"$k='HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\SyncRootManager'\n" +
		"if(Test-Path $k){Get-ChildItem $k|ForEach-Object{" +
		"$u=Join-Path $_.PSPath 'UserSyncRoots';" +
		"if(Test-Path $u){$p=Get-ItemProperty -LiteralPath $u -ErrorAction SilentlyContinue;" +
		"$p.PSObject.Properties|Where-Object{$_.Name -notlike 'PS*'}|ForEach-Object{" +
		'"$($_.Name)$([char]9)$($_.Value)"}}}}\n'
	);
}

export function buildWindowsDehydrateScript(path: string): string {
	return (
		"[Console]::OutputEncoding=[System.Text.Encoding]::UTF8\n" +
		"$ErrorActionPreference='Stop'\n" +
		"Add-Type -Namespace Autorag -Name CfApi -MemberDefinition @'\n" +
		'[DllImport("cldapi.dll", CharSet=CharSet.Unicode, SetLastError=false)] public static extern int CfOpenFileWithOplock(string FilePath, uint Flags, out System.IntPtr ProtectedHandle);\n' +
		'[DllImport("cldapi.dll", CharSet=CharSet.Unicode, SetLastError=false)] public static extern int CfDehydratePlaceholder(System.IntPtr FileHandle, long StartingOffset, long Length, uint DehydrateFlags, System.IntPtr Overlapped);\n' +
		'[DllImport("cldapi.dll", SetLastError=false)] public static extern void CfCloseHandle(System.IntPtr FileHandle);\n' +
		"'@\n" +
		"$h=[IntPtr]::Zero\n" +
		`$open=[Autorag.CfApi]::CfOpenFileWithOplock(${quotePowerShell(path)},0x1,[ref]$h)\n` +
		"'OPEN={0:X8}' -f ($open -band 0xFFFFFFFF)\n" +
		"if($open -ne 0){if($h -ne [IntPtr]::Zero){[Autorag.CfApi]::CfCloseHandle($h)};" +
		'$m=([System.Runtime.InteropServices.Marshal]::GetExceptionForHR($open)).Message;"MSG=$m";exit 0}\n' +
		"$dry=[Autorag.CfApi]::CfDehydratePlaceholder($h,0,-1,0,[IntPtr]::Zero)\n" +
		"[Autorag.CfApi]::CfCloseHandle($h)\n" +
		"'DEHYDRATE={0:X8}' -f ($dry -band 0xFFFFFFFF)\n" +
		'if($dry -ne 0){$m=([System.Runtime.InteropServices.Marshal]::GetExceptionForHR($dry)).Message;"MSG=$m"}\n'
	);
}

export function parseWindowsAttributeOutput(stdout: string, paths: readonly string[]): Map<string, number> {
	const lines = stdout.split(/\r?\n/);
	const attributes = new Map<string, number>();
	for (const [index, path] of paths.entries()) {
		const value = Number.parseInt((lines[index] ?? "").trim(), 10);
		if (Number.isFinite(value)) attributes.set(path, value);
	}
	return attributes;
}

export function parseWindowsSyncRoots(stdout: string): WindowsSyncRoot[] {
	const roots: WindowsSyncRoot[] = [];
	for (const line of stdout.split(/\r?\n/)) {
		const tab = line.indexOf("\t");
		if (tab <= 0) continue;
		const path = line.slice(0, tab).trim();
		if (path !== "") roots.push({ path, label: line.slice(tab + 1).trim() });
	}
	return roots;
}

export function providerFromWindowsSyncRoot(label: string): CloudProvider {
	const lower = label.toLowerCase();
	if (lower.includes("onedrive") || lower.includes("one drive")) return "onedrive";
	if (lower.includes("google")) return "google-drive";
	return "file-provider";
}

export const WINDOWS_DRIVE_TYPE_NETWORK = 4;

export interface WindowsLogicalDisk {
	readonly deviceId: string;
	readonly driveType: number;
	readonly fileSystem: string;
	readonly volumeName: string;
}

export function buildWindowsDiskScript(): string {
	return (
		"[Console]::OutputEncoding=[System.Text.Encoding]::UTF8\n" +
		"Get-CimInstance -ClassName Win32_LogicalDisk | ForEach-Object {" +
		"$_.DeviceID + [char]9 + $_.DriveType + [char]9 + $_.FileSystem + [char]9 + $_.VolumeName}\n"
	);
}

export function parseWindowsLogicalDisks(stdout: string): WindowsLogicalDisk[] {
	const disks: WindowsLogicalDisk[] = [];
	for (const line of stdout.split(/\r?\n/)) {
		if (line.trim() === "") continue;
		const [deviceId, driveType, fileSystem, ...rest] = line.split("\t");
		const type = Number.parseInt((driveType ?? "").trim(), 10);
		if (!Number.isFinite(type)) continue;
		disks.push({
			deviceId: (deviceId ?? "").trim(),
			driveType: type,
			fileSystem: (fileSystem ?? "").trim(),
			volumeName: rest.join("\t").trim(),
		});
	}
	return disks;
}

const WINDOWS_FUSE_FILE_SYSTEM_PREFIXES = ["fuse", "winfsp", "dokan"] as const;

export function windowsRootsFromDisks(disks: readonly WindowsLogicalDisk[]): readonly CloudRoot[] {
	const roots: CloudRoot[] = [];
	for (const disk of disks) {
		if (disk.deviceId === "") continue;
		const path = `${disk.deviceId}\\`;
		const fileSystem = disk.fileSystem.toLowerCase();
		if (disk.driveType === WINDOWS_DRIVE_TYPE_NETWORK) {
			roots.push({ path, kind: "network" });
			continue;
		}
		if (WINDOWS_FUSE_FILE_SYSTEM_PREFIXES.some((prefix) => fileSystem.startsWith(prefix))) {
			roots.push({ path, kind: "network" });
			continue;
		}
		if (fileSystem.startsWith("googledrivefs") || disk.volumeName.toLowerCase().includes("google drive")) {
			roots.push({ path, kind: "cloud-files" });
		}
	}
	return roots;
}

export function uncShareRoot(target: string): string | undefined {
	const normalized = target.replaceAll("/", "\\");
	if (!normalized.startsWith("\\\\") || normalized.startsWith("\\\\?\\") || normalized.startsWith("\\\\.\\"))
		return undefined;
	const rest = normalized.slice(2);
	const separator = rest.indexOf("\\");
	if (separator <= 0) return undefined;
	const server = rest.slice(0, separator);
	const share = rest.slice(separator + 1).split("\\")[0] ?? "";
	if (server === "" || share === "") return undefined;
	return `\\\\${server}\\${share}`;
}

export function parseWindowsDehydrateOutput(result: PowerShellResult): CloudEvictResult {
	const open = /^OPEN=(?:0x)?([0-9A-Fa-f]{8})$/mu.exec(result.stdout);
	if (open === null)
		return { ok: false, message: windowsFailureMessage(result, "the release command produced no result") };
	if (Number.parseInt(open[1] as string, 16) !== 0) {
		return {
			ok: false,
			message: windowsFailureMessage(result, `could not open the file for release (0x${open[1]})`),
		};
	}
	const dehydrate = /^DEHYDRATE=(?:0x)?([0-9A-Fa-f]{8})$/mu.exec(result.stdout);
	if (dehydrate === null) {
		return { ok: false, message: windowsFailureMessage(result, "the release command produced no result") };
	}
	const hresult = dehydrate[1] as string;
	if (Number.parseInt(hresult, 16) === 0) return { ok: true };
	const refusal = WINDOWS_DEHYDRATE_REFUSALS[hresult.toUpperCase()];
	return {
		ok: false,
		message: refusal ?? windowsFailureMessage(result, `the provider refused to dehydrate the file (0x${hresult})`),
	};
}

const WINDOWS_DEHYDRATE_REFUSALS: Readonly<Record<string, string>> = {
	"80070179": "The file has changes the cloud provider has not synced yet, so it cannot be released.",
	"80070188": "The file is pinned to stay on this device, so it is not released.",
};

function windowsFailureMessage(result: PowerShellResult, fallback: string): string {
	const printed = /^MSG=(.*)$/mu.exec(result.stdout)?.[1]?.trim();
	if (printed !== undefined && printed !== "") return printed;
	const stderr = result.stderr.trim();
	return stderr !== "" ? stderr : fallback;
}

export interface WindowsCloudProbeOptions {
	readonly run?: PowerShellRunner;
}

export class WindowsCloudProbe implements CloudFileProbe {
	private readonly run: PowerShellRunner;
	private syncRoots: Promise<readonly WindowsSyncRoot[]> | undefined;
	private disks: Promise<readonly CloudRoot[]> | undefined;

	constructor(options: WindowsCloudProbeOptions = {}) {
		this.run = options.run ?? runPowerShell;
	}

	async cloudRoots(searchRoots: readonly string[] = []): Promise<readonly CloudRoot[]> {
		const roots: CloudRoot[] = [];
		const seen = new Set<string>();
		const add = (path: string, kind: CloudRootKind): void => {
			const canonical = canonicalPath(path);
			const key = normalizeCloudPath(canonical).toLowerCase();
			if (key === "" || seen.has(key)) return;
			seen.add(key);
			roots.push({ path: canonical, kind });
		};
		for (const root of await this.loadSyncRoots()) add(root.path, "cloud-files");
		for (const root of await this.loadDiskRoots()) add(root.path, root.kind);
		for (const searchRoot of searchRoots) {
			const share = uncShareRoot(searchRoot);
			if (share !== undefined) add(share, "network");
		}
		return roots;
	}

	async datalessAmong(paths: readonly string[]): Promise<ReadonlySet<string>> {
		const dataless = new Set<string>();
		for (let start = 0; start < paths.length; start += WINDOWS_ATTRIBUTE_BATCH) {
			const batch = paths.slice(start, start + WINDOWS_ATTRIBUTE_BATCH);
			const result = await this.run(buildWindowsAttributeScript(batch), 30_000);
			if (!result.ok) {
				throw new Error(
					`Could not read Windows cloud file attributes: ${result.stderr.trim() || "powershell.exe failed"}`,
				);
			}
			for (const [path, attributes] of parseWindowsAttributeOutput(result.stdout, batch)) {
				if (datalessFromWindowsAttributes(attributes)) dataless.add(path);
			}
		}
		return dataless;
	}

	async providerOf(path: string): Promise<CloudProvider | undefined> {
		const root = longestSyncRoot(await this.loadSyncRoots(), path);
		return root === undefined ? cloudProviderFromPath(path) : providerFromWindowsSyncRoot(root.label);
	}

	canRelease(provider: CloudProvider | undefined): boolean {
		return provider !== undefined;
	}

	async evict(path: string): Promise<CloudEvictResult> {
		return parseWindowsDehydrateOutput(await this.run(buildWindowsDehydrateScript(path), 60_000));
	}

	private loadSyncRoots(): Promise<readonly WindowsSyncRoot[]> {
		this.syncRoots ??= this.run(buildWindowsSyncRootsScript(), 15_000).then(
			(result) => (result.ok ? parseWindowsSyncRoots(result.stdout) : []),
			() => [],
		);
		return this.syncRoots;
	}

	private loadDiskRoots(): Promise<readonly CloudRoot[]> {
		this.disks ??= this.run(buildWindowsDiskScript(), 30_000).then(
			(result) => (result.ok ? windowsRootsFromDisks(parseWindowsLogicalDisks(result.stdout)) : []),
			() => [],
		);
		return this.disks;
	}
}

function longestSyncRoot(roots: readonly WindowsSyncRoot[], target: string): WindowsSyncRoot | undefined {
	const normalized = target.replaceAll("/", "\\").toLowerCase();
	let match: WindowsSyncRoot | undefined;
	let matchLength = -1;
	for (const root of roots) {
		const prefix = root.path.replaceAll("/", "\\").replace(/\\+$/u, "").toLowerCase();
		if (prefix === "" || prefix.length <= matchLength) continue;
		if (normalized === prefix || normalized.startsWith(`${prefix}\\`)) {
			match = root;
			matchLength = prefix.length;
		}
	}
	return match;
}

const POWERSHELL_SCRIPT_VARIABLE = "AUTORAG_POWERSHELL_SCRIPT";

/**
 * How {@link runPowerShell} starts `powershell.exe`. The command line itself is a fixed, ASCII statement that
 * switches the console to UTF-8 and only then evaluates the script, which it reads from the environment. An error in
 * the script itself (a parse error included) is then written in UTF-8. A script passed on the command line is
 * parsed before any statement can run, so a parse error came out in the console code page (CP949 on Korean Windows),
 * which reads as mojibake.
 */
export function powerShellLaunch(script: string): {
	readonly args: readonly string[];
	readonly env: Readonly<Record<string, string>>;
} {
	return {
		args: [
			"-NoProfile",
			"-NonInteractive",
			"-Command",
			`[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; Invoke-Expression $env:${POWERSHELL_SCRIPT_VARIABLE}`,
		],
		env: { [POWERSHELL_SCRIPT_VARIABLE]: script },
	};
}

export async function runPowerShell(script: string, timeoutMs: number): Promise<PowerShellResult> {
	const launch = powerShellLaunch(script);
	try {
		const { stdout, stderr } = await execFileAsync("powershell.exe", [...launch.args], {
			timeout: timeoutMs,
			maxBuffer: 16 * 1024 * 1024,
			windowsHide: true,
			env: { ...process.env, ...launch.env },
		});
		return { ok: true, stdout, stderr };
	} catch (error) {
		const record = typeof error === "object" && error !== null ? (error as Record<string, unknown>) : {};
		return {
			ok: false,
			stdout: typeof record.stdout === "string" ? record.stdout : "",
			stderr: typeof record.stderr === "string" ? record.stderr : String(error),
		};
	}
}

export function defaultCloudProbe(): CloudFileProbe | undefined {
	if (process.platform === "darwin") return new DarwinCloudProbe();
	if (process.platform === "win32") return new WindowsCloudProbe();
	return undefined;
}

async function readFileProviderDomain(target: string): Promise<string | undefined> {
	try {
		await lstat(target);
		const { stdout } = await execFileAsync("/usr/bin/xattr", ["-p", FILE_PROVIDER_XATTR, target], {
			timeout: 2_000,
		});
		const value = stdout.trim();
		return value.length > 0 ? value : undefined;
	} catch {
		return undefined;
	}
}

async function readFileProviderDomainUpwards(target: string): Promise<string | undefined> {
	let cursor = target;
	for (let depth = 0; depth < 12; depth += 1) {
		const domain = await readFileProviderDomain(cursor);
		if (domain !== undefined) return domain;
		const parent = dirname(cursor);
		if (parent === cursor) return undefined;
		cursor = parent;
	}
	return undefined;
}

function quotePowerShell(value: string): string {
	return `'${value.replace(/['\u2018\u2019\u201A\u201B]/gu, (quote) => quote + quote)}'`;
}
