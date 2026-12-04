import { createHash } from "node:crypto";
import { mkdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import { runCommand } from "../run-command.ts";
import { MessagingError, type SecretStore } from "../types.ts";

type Run = (
	command: string,
	args: readonly string[],
	options?: { readonly input?: string; readonly timeoutMs?: number },
) => Promise<{ ok: boolean; stdout: string; stderr: string; code: number | null }>;

export interface OsSecretStoreOptions {
	readonly run?: Run;
	readonly platform?: NodeJS.Platform;
	/** Windows only: where the encrypted files live. Defaults to `%LOCALAPPDATA%\AutoRAG\secrets`. */
	readonly directory?: string;
}

/**
 * The OS's own protected store for a login, read both ways: macOS Keychain, Linux libsecret, and on Windows a file per
 * login encrypted with DPAPI for the current user (what Credential Manager and Electron's safeStorage use).
 */
export function osSecretStore(options: OsSecretStoreOptions = {}): SecretStore {
	const run = options.run ?? runCommand;
	const platform = options.platform ?? process.platform;
	if (platform === "darwin") return macStore(run);
	if (platform === "win32") {
		const local = process.env.LOCALAPPDATA ?? join(homedir(), "AppData", "Local");
		return windowsStore(run, options.directory ?? join(local, "AutoRAG", "secrets"));
	}
	return linuxStore(run);
}

function macStore(run: Run): SecretStore {
	return {
		async set(service, account, value) {
			// `security -i` reads its commands from stdin, so the value is never on a command line; hex avoids quoting.
			const hex = Buffer.from(value, "utf8").toString("hex");
			const result = await run("security", ["-i"], {
				input: `add-generic-password -U -a "${account}" -s "${service}" -X ${hex}\n`,
			});
			if (!result.ok) {
				throw new MessagingError(
					`The macOS keychain refused to keep the login: ${result.stderr.trim() || `exit ${result.code}`}`,
				);
			}
		},
		async get(service, account) {
			const result = await run("security", ["find-generic-password", "-a", account, "-s", service, "-w"]);
			if (result.ok) return result.stdout.replace(/\r?\n$/, "");
			if (result.code === 44) return undefined;
			throw new MessagingError(
				`The macOS keychain could not be read: ${result.stderr.trim() || `exit ${result.code}`}`,
			);
		},
		async delete(service, account) {
			await run("security", ["delete-generic-password", "-a", account, "-s", service]).catch(() => undefined);
		},
	};
}

/**
 * Windows PowerShell 5.1 ships with every Windows and can call DPAPI. The script travels as -EncodedCommand and the value
 * on stdin, both base64 of UTF-8 text, so nothing secret is on a command line and no console code page touches it.
 */
const DPAPI_SCRIPT = (direction: "Protect" | "Unprotect"): string => {
	const script = [
		"$ErrorActionPreference = 'Stop'",
		"Add-Type -AssemblyName System.Security",
		"$bytes = [Convert]::FromBase64String([Console]::In.ReadToEnd().Trim())",
		`$out = [Security.Cryptography.ProtectedData]::${direction}($bytes, $null, [Security.Cryptography.DataProtectionScope]::CurrentUser)`,
		"[Console]::Out.Write([Convert]::ToBase64String($out))",
	].join("; ");
	return Buffer.from(script, "utf16le").toString("base64");
};

const POWERSHELL_ARGS = (direction: "Protect" | "Unprotect"): string[] => [
	"-NoProfile",
	"-NonInteractive",
	"-EncodedCommand",
	DPAPI_SCRIPT(direction),
];

function windowsStore(run: Run, directory: string): SecretStore {
	const fileFor = (service: string, account: string): string =>
		join(directory, `${createHash("sha256").update(`${service}\n${account}`).digest("hex")}.bin`);
	const dpapi = async (direction: "Protect" | "Unprotect", base64: string): Promise<string> => {
		const result = await run("powershell.exe", POWERSHELL_ARGS(direction), { input: base64 });
		if (!result.ok) {
			throw new MessagingError(
				`Windows could not ${direction === "Protect" ? "encrypt" : "decrypt"} the login (DPAPI): ${result.stderr.trim() || `exit ${result.code}`}`,
			);
		}
		return result.stdout.trim();
	};
	return {
		async set(service, account, value) {
			const sealed = await dpapi("Protect", Buffer.from(value, "utf8").toString("base64"));
			const file = fileFor(service, account);
			await mkdir(directory, { recursive: true });
			await writeFile(`${file}.tmp`, sealed, "utf8");
			await rename(`${file}.tmp`, file);
		},
		async get(service, account) {
			let sealed: string;
			try {
				sealed = (await readFile(fileFor(service, account), "utf8")).trim();
			} catch (error) {
				if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
				throw error;
			}
			return Buffer.from(await dpapi("Unprotect", sealed), "base64").toString("utf8");
		},
		async delete(service, account) {
			await rm(fileFor(service, account), { force: true });
		},
	};
}

function linuxStore(run: Run): SecretStore {
	return {
		async set(service, account, value) {
			const result = await run(
				"secret-tool",
				["store", `--label=AutoRAG ${service} ${account}`, "service", service, "account", account],
				{
					input: value,
				},
			);
			if (!result.ok) {
				throw new MessagingError(
					`secret-tool (libsecret) could not keep the login: ${result.stderr.trim() || `exit ${result.code}`}. Install libsecret-tools and make sure a keyring is running.`,
				);
			}
		},
		async get(service, account) {
			const result = await run("secret-tool", ["lookup", "service", service, "account", account]);
			return result.ok && result.stdout !== "" ? result.stdout.replace(/\r?\n$/, "") : undefined;
		},
		async delete(service, account) {
			await run("secret-tool", ["clear", "service", service, "account", account]).catch(() => undefined);
		},
	};
}
