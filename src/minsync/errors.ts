import { MINSYNC_VERSION } from "./installer.ts";
import { MINSYNC_MIN_VERSION, type OutdatedMinSyncBinary } from "./version.ts";

/**
 * MinSync is the only retrieval method that searches document content
 * semantically, so AutoRAG treats it as required: when it cannot be used there
 * is no degraded mode that answers from other retrieval paths. This error is
 * the one failure that is never swallowed per-method; it ends the operation and
 * reaches the operator with the reason attached.
 */
export class MinSyncRequiredError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "MinSyncRequiredError";
	}
}

/** Raised when the `minsync` executable cannot be resolved. Path-free on purpose. */
export function minSyncBinaryMissingError(): MinSyncRequiredError {
	return new MinSyncRequiredError(
		"MinSync is required but the `minsync` binary was not found on PATH or in the workspace .autorag/bin cache. " +
			"Install it with `cargo install minsync`, or leave `minSync.autoInstall` enabled and run `autorag refresh`.",
	);
}

/** Raised when every `minsync` found is older than {@link MINSYNC_MIN_VERSION} and none may be installed now. */
export function minSyncOutdatedError(found: readonly OutdatedMinSyncBinary[]): MinSyncRequiredError {
	const list = found.map((binary) => `${binary.version} at ${binary.path}`).join(", ");
	return new MinSyncRequiredError(
		`MinSync ${MINSYNC_MIN_VERSION} or newer is required, but only an older \`minsync\` was found (${list}). ` +
			"Run `autorag refresh` with `minSync.autoInstall` enabled to install the pinned version, or upgrade it with " +
			`\`cargo install minsync --version ${MINSYNC_VERSION} --locked\`.`,
	);
}

/** Windows NTSTATUS `STATUS_DLL_NOT_FOUND` (0xC0000135), reported as unsigned or signed 32-bit exit code. */
export const WINDOWS_STATUS_DLL_NOT_FOUND_UNSIGNED = 0xc0000135;
export const WINDOWS_STATUS_DLL_NOT_FOUND_SIGNED = -1073741515;
export const WINDOWS_VCREDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe";
export const WINDOWS_VCREDIST_WINGET_COMMAND = "winget install Microsoft.VCRedist.2015+.x64";

const WINDOWS_DLL_NOT_FOUND_MESSAGE_PATTERN = /(?:3221225781|-1073741515|0x?c0000135|STATUS_DLL_NOT_FOUND)/i;

/** True when `code` is Windows `STATUS_DLL_NOT_FOUND` (0xC0000135) on win32. */
export function isWindowsDllNotFoundExitCode(
	code: number | null | undefined,
	platform: NodeJS.Platform = process.platform,
): boolean {
	if (platform !== "win32" || typeof code !== "number") return false;
	return code === WINDOWS_STATUS_DLL_NOT_FOUND_UNSIGNED || code === WINDOWS_STATUS_DLL_NOT_FOUND_SIGNED;
}

/** True when `cause` indicates `minsync.exe` failed to load required Windows runtime DLLs (0xC0000135). */
export function isWindowsDllNotFoundError(cause: unknown, platform: NodeJS.Platform = process.platform): boolean {
	if (platform !== "win32") return false;
	if (typeof cause === "object" && cause !== null) {
		const record = cause as { readonly exitCode?: unknown; readonly code?: unknown };
		if (typeof record.exitCode === "number" && isWindowsDllNotFoundExitCode(record.exitCode, platform)) return true;
		if (typeof record.code === "number" && isWindowsDllNotFoundExitCode(record.code, platform)) return true;
	}
	const message = cause instanceof Error ? cause.message : typeof cause === "string" ? cause : "";
	return WINDOWS_DLL_NOT_FOUND_MESSAGE_PATTERN.test(message);
}

const WINDOWS_RUNTIME_MISSING_PREFIX =
	"MinSync failed to start on Windows with exit code 0xC0000135 (STATUS_DLL_NOT_FOUND)";

/** Raised on Windows when `minsync.exe` exits with `0xC0000135` (`STATUS_DLL_NOT_FOUND`). */
export function minSyncWindowsRuntimeMissingError(detail?: string): MinSyncRequiredError {
	if (detail !== undefined && detail.startsWith(WINDOWS_RUNTIME_MISSING_PREFIX)) {
		return new MinSyncRequiredError(detail);
	}
	const trimmed = detail?.trim().replace(/\.+$/u, "");
	const context = trimmed && trimmed.length > 0 ? ` (${trimmed})` : "";
	return new MinSyncRequiredError(
		`${WINDOWS_RUNTIME_MISSING_PREFIX}${context}. ` +
			"This usually means the Microsoft Visual C++ Redistributable runtime (vcruntime140.dll, msvcp140.dll) is not installed. " +
			`Install it with \`${WINDOWS_VCREDIST_WINGET_COMMAND}\` or download it from ${WINDOWS_VCREDIST_URL}, then retry.`,
	);
}

/** Raised when auto-install ran and failed; carries the installer's own message. */
export function minSyncInstallFailedError(
	cause: unknown,
	platform: NodeJS.Platform = process.platform,
): MinSyncRequiredError {
	const detail = cause instanceof Error ? cause.message : String(cause);
	if (isWindowsDllNotFoundError(cause, platform)) {
		return minSyncWindowsRuntimeMissingError(detail);
	}
	return new MinSyncRequiredError(
		`MinSync is required but installing the \`minsync\` binary failed: ${detail}. ` +
			"Install it manually with `cargo install minsync`.",
	);
}
