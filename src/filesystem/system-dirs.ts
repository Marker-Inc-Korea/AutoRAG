const SYSTEM_SKIP_DIR_NAMES = new Set([
	"$recycle.bin",
	"$sysreset",
	"$winreagent",
	"appdata",
	"epic games",
	"msocache",
	"onedrivetemp",
	"perflogs",
	"program files",
	"program files (x86)",
	"programdata",
	"riot games",
	"steamlibrary",
	"system volume information",
	"windows.old",
	"winsxs",
	"xboxgames",
]);

const POSIX_ROOT_SYSTEM_DIRS = new Set([
	"/applications",
	"/bin",
	"/boot",
	"/cores",
	"/dev",
	"/etc",
	"/lib",
	"/lib64",
	"/library",
	"/opt",
	"/private",
	"/proc",
	"/run",
	"/sbin",
	"/snap",
	"/sys",
	"/system",
	"/usr",
	"/var",
]);

const WINDOWS_DRIVE_ROOT_SYSTEM_DIRS = new Set([
	"amd",
	"boot",
	"efi",
	"inetpub",
	"intel",
	"nvidia",
	"recovery",
	"windows",
]);

const MACOS_USER_LIBRARY_PATTERN = /^\/users\/[^/]+\/library$/u;
const WINDOWS_DRIVE_ROOT_CHILD_PATTERN = /^[a-z]:\/([^/]+)$/u;

function normalizePathForSystemCheck(path: string): string {
	const slashed = path.replaceAll("\\", "/").normalize("NFC");
	const trimmed = slashed.length > 1 ? slashed.replace(/\/+$/u, "") : slashed;
	return trimmed.toLowerCase();
}

export function isSystemDirectoryName(dirName: string): boolean {
	return SYSTEM_SKIP_DIR_NAMES.has(dirName.normalize("NFC").toLowerCase());
}

export function isSystemDirectoryToSkip(dirName: string, dirPath: string): boolean {
	if (isSystemDirectoryName(dirName)) return true;
	const normalized = normalizePathForSystemCheck(dirPath);
	if (POSIX_ROOT_SYSTEM_DIRS.has(normalized)) return true;
	if (MACOS_USER_LIBRARY_PATTERN.test(normalized)) return true;
	const driveChild = WINDOWS_DRIVE_ROOT_CHILD_PATTERN.exec(normalized);
	if (driveChild !== null && WINDOWS_DRIVE_ROOT_SYSTEM_DIRS.has(driveChild[1] as string)) return true;
	return false;
}
