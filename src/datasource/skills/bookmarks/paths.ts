import { readdirSync, statSync } from "node:fs";
import { basename, dirname, isAbsolute, join, resolve } from "node:path";
import { resolveUserHome } from "../../../config/home.ts";

export const SUPPORTED_BOOKMARK_BROWSERS = ["chrome", "arc", "brave", "edge"] as const;

export type BookmarkBrowser = (typeof SUPPORTED_BOOKMARK_BROWSERS)[number];

export interface DiscoveredBookmarkFile {
	readonly browser: string;
	readonly profile: string;
	readonly filePath: string;
}

export interface DiscoverBookmarkFilesOptions {
	readonly profilePath?: string;
	readonly profileLabel?: string;
	readonly browsers?: readonly BookmarkBrowser[];
	readonly profiles?: readonly string[];
	readonly platform?: NodeJS.Platform;
	readonly env?: NodeJS.ProcessEnv;
}

export interface DiscoverBookmarkFilesResult {
	readonly files: readonly DiscoveredBookmarkFile[];
	readonly explicitError?: "missing" | "permission";
}

const BOOKMARKS_FILE_NAME = "Bookmarks";

export function resolveDefaultBrowserRoots(
	platform: NodeJS.Platform = process.platform,
	env: NodeJS.ProcessEnv = process.env,
): Readonly<Record<BookmarkBrowser, readonly string[]>> {
	const home = resolveUserHome(env);
	if (platform === "darwin") {
		const base = join(home, "Library", "Application Support");
		return {
			chrome: [join(base, "Google", "Chrome")],
			arc: [join(base, "Arc", "User Data")],
			brave: [join(base, "BraveSoftware", "Brave-Browser")],
			edge: [join(base, "Microsoft Edge")],
		};
	}
	if (platform === "win32") {
		const localAppData = env.LOCALAPPDATA?.trim() || join(home, "AppData", "Local");
		return {
			chrome: [join(localAppData, "Google", "Chrome", "User Data")],
			arc: [
				join(
					localAppData,
					"Packages",
					"TheBrowserCompany.Arc_ttt1ap7aakyb4",
					"LocalCache",
					"Local",
					"Arc",
					"User Data",
				),
				join(localAppData, "Arc", "User Data"),
			],
			brave: [join(localAppData, "BraveSoftware", "Brave-Browser", "User Data")],
			edge: [join(localAppData, "Microsoft", "Edge", "User Data")],
		};
	}
	const xdgConfig = env.XDG_CONFIG_HOME?.trim();
	const configHome = xdgConfig && isAbsolute(xdgConfig) ? xdgConfig : join(home, ".config");
	return {
		chrome: [join(configHome, "google-chrome")],
		arc: [],
		brave: [join(configHome, "BraveSoftware", "Brave-Browser")],
		edge: [join(configHome, "microsoft-edge")],
	};
}

function isFile(filePath: string): boolean {
	try {
		return statSync(filePath).isFile();
	} catch {
		return false;
	}
}

function isDefaultProfileName(name: string): boolean {
	return name === "Default" || /^Profile \d+$/u.test(name);
}

function isPermissionError(error: unknown): boolean {
	const code = (error as NodeJS.ErrnoException | undefined)?.code;
	return code === "EACCES" || code === "EPERM";
}

function opaqueCustomProfile(dirName: string, explicitLabel?: string): string {
	const trimmed = explicitLabel?.trim();
	if (trimmed !== undefined && trimmed.length > 0) return trimmed;
	return isDefaultProfileName(dirName) ? dirName : "custom";
}

function profileDirsUnder(
	root: string,
	allowedProfiles: ReadonlySet<string> | undefined,
): { readonly dirs: readonly string[]; readonly permissionDenied: boolean } {
	try {
		const dirs = readdirSync(root, { withFileTypes: true })
			.filter((entry) => {
				if (!entry.isDirectory()) return false;
				return allowedProfiles !== undefined ? allowedProfiles.has(entry.name) : isDefaultProfileName(entry.name);
			})
			.map((entry) => entry.name)
			.sort((a, b) => a.localeCompare(b));
		return { dirs, permissionDenied: false };
	} catch (error) {
		return { dirs: [], permissionDenied: isPermissionError(error) };
	}
}

export function defaultBookmarkStoreCandidates(
	platform: NodeJS.Platform = process.platform,
	env: NodeJS.ProcessEnv = process.env,
): readonly string[] {
	const roots = resolveDefaultBrowserRoots(platform, env);
	const seen = new Set<string>();
	const candidates: string[] = [];
	const push = (candidate: string): void => {
		if (!seen.has(candidate)) {
			seen.add(candidate);
			candidates.push(candidate);
		}
	};
	for (const browser of SUPPORTED_BOOKMARK_BROWSERS) {
		for (const root of roots[browser]) {
			push(join(root, "Default", BOOKMARKS_FILE_NAME));
			for (const profile of profileDirsUnder(root, undefined).dirs) {
				const filePath = join(root, profile, BOOKMARKS_FILE_NAME);
				if (isFile(filePath)) push(filePath);
			}
		}
	}
	return candidates;
}

export function discoverBookmarkFiles(options: DiscoverBookmarkFilesOptions = {}): DiscoverBookmarkFilesResult {
	const allowedProfiles =
		options.profiles !== undefined && options.profiles.length > 0 ? new Set(options.profiles) : undefined;
	const profilePath = options.profilePath?.trim();
	if (profilePath !== undefined && profilePath.length > 0) {
		const resolved = resolve(profilePath);
		let isDirectory = false;
		let isRegularFile = false;
		try {
			const stats = statSync(resolved);
			isDirectory = stats.isDirectory();
			isRegularFile = stats.isFile();
		} catch (error) {
			return { files: [], explicitError: isPermissionError(error) ? "permission" : "missing" };
		}
		if (isRegularFile) {
			return {
				files: [
					{
						browser: "custom",
						profile: opaqueCustomProfile(basename(dirname(resolved)), options.profileLabel),
						filePath: resolved,
					},
				],
			};
		}
		if (isDirectory) {
			const direct = join(resolved, BOOKMARKS_FILE_NAME);
			if (isFile(direct)) {
				return {
					files: [
						{
							browser: "custom",
							profile: opaqueCustomProfile(basename(resolved), options.profileLabel),
							filePath: direct,
						},
					],
				};
			}
			const scanned = profileDirsUnder(resolved, allowedProfiles);
			if (scanned.permissionDenied) {
				return { files: [], explicitError: "permission" };
			}
			const files: DiscoveredBookmarkFile[] = [];
			for (const profile of scanned.dirs) {
				const candidate = join(resolved, profile, BOOKMARKS_FILE_NAME);
				if (isFile(candidate)) {
					files.push({ browser: "custom", profile, filePath: candidate });
				}
			}
			if (files.length === 0) {
				return { files: [], explicitError: "missing" };
			}
			return { files };
		}
		return { files: [], explicitError: "missing" };
	}

	const platform = options.platform ?? process.platform;
	const env = options.env ?? process.env;
	const roots = resolveDefaultBrowserRoots(platform, env);
	const browsers =
		options.browsers !== undefined && options.browsers.length > 0 ? options.browsers : SUPPORTED_BOOKMARK_BROWSERS;
	const seenPaths = new Set<string>();
	const files: DiscoveredBookmarkFile[] = [];
	for (const browser of browsers) {
		const browserRoots = roots[browser];
		if (browserRoots === undefined) continue;
		for (const root of browserRoots) {
			for (const profile of profileDirsUnder(root, allowedProfiles).dirs) {
				const filePath = join(root, profile, BOOKMARKS_FILE_NAME);
				if (seenPaths.has(filePath) || !isFile(filePath)) continue;
				seenPaths.add(filePath);
				files.push({ browser, profile, filePath });
			}
		}
	}
	return { files };
}
