import { runLoginCommand } from "../../datasource/skills/mailcrawl/login.ts";
import { MessagingError, type SecretStore } from "../types.ts";

type Run = (
	command: string,
	args: readonly string[],
	options?: { readonly input?: string; readonly timeoutMs?: number },
) => Promise<{ ok: boolean; stdout: string; stderr: string; code: number | null }>;

export interface OsSecretStoreOptions {
	readonly run?: Run;
	readonly platform?: NodeJS.Platform;
}

/** The same keychain items the mail login uses, read both ways. macOS Keychain and Linux libsecret; nothing else is secure enough. */
export function osSecretStore(options: OsSecretStoreOptions = {}): SecretStore {
	const run = options.run ?? runLoginCommand;
	const platform = options.platform ?? process.platform;
	if (platform === "darwin") return macStore(run);
	if (platform === "linux") return linuxStore(run);
	const unsupported = (): never => {
		throw new MessagingError(
			"Logging in to Gmail is not supported on Windows yet: there is no secure place to keep the login. Use `autorag connect mail` with an app password instead.",
		);
	};
	return { get: async () => unsupported(), set: async () => unsupported(), delete: async () => unsupported() };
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
