import { spawn } from "node:child_process";
import {
	chmodSync,
	copyFileSync,
	existsSync,
	mkdirSync,
	readFileSync,
	renameSync,
	rmSync,
	statSync,
	writeFileSync,
} from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { readRawConfigObject, writeConfigObject } from "../../../cli/config.ts";
import { portableSpawnCommand } from "../../../process/portable-spawn.ts";

/**
 * One login for mail: read and write.
 *
 * mailcrawl reads mail through a Himalaya account and the `himalaya` messaging channel sends through the same
 * account, so connecting a mailbox is one thing, not two. {@link connectMail} takes an address and an app password,
 * keeps the password in the OS keychain (Himalaya fetches it with its own `password.command`; AutoRAG never keeps
 * it and never writes it into any config), writes the Himalaya account, proves it works against the real servers,
 * and only then wires both sides into the AutoRAG config. If the login does not work, everything it touched is put
 * back. An account Himalaya already has is verified and wired without asking for anything.
 */

export class MailLoginError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "MailLoginError";
	}
}

export interface LoginRunResult {
	readonly ok: boolean;
	readonly stdout: string;
	readonly stderr: string;
	readonly code: number | null;
}

/** Runs a program with no shell. `input` goes to its stdin. A missing program rejects with `code: "ENOENT"`. */
export type LoginRunner = (
	command: string,
	args: readonly string[],
	options?: { readonly input?: string; readonly timeoutMs?: number },
) => Promise<LoginRunResult>;

const RUN_TIMEOUT_MS = 60_000;

export const runLoginCommand: LoginRunner = (command, args, options = {}) =>
	new Promise((resolve, reject) => {
		const portable = portableSpawnCommand(command, args);
		const child = spawn(portable.command, [...portable.args], { stdio: ["pipe", "pipe", "pipe"] });
		let stdout = "";
		let stderr = "";
		let settled = false;
		const timer = setTimeout(() => {
			child.kill("SIGKILL");
		}, options.timeoutMs ?? RUN_TIMEOUT_MS);
		child.stdout.setEncoding("utf8");
		child.stderr.setEncoding("utf8");
		child.stdout.on("data", (chunk: string) => {
			stdout += chunk;
		});
		child.stderr.on("data", (chunk: string) => {
			stderr += chunk;
		});
		child.on("error", (error) => {
			clearTimeout(timer);
			if (settled) return;
			settled = true;
			reject(error);
		});
		child.on("close", (code) => {
			clearTimeout(timer);
			if (settled) return;
			settled = true;
			resolve({ ok: code === 0, stdout, stderr, code });
		});
		child.stdin.on("error", () => undefined);
		child.stdin.end(options.input ?? "");
	});

export interface MailProviderPreset {
	readonly id: string;
	readonly label: string;
	readonly domains: readonly string[];
	readonly imapServer: string;
	readonly smtpServer: string;
	readonly mailboxAliases?: Readonly<Record<string, string>>;
	/** Where the user creates the app password this provider requires. */
	readonly appPasswordHelp: string;
}

const PROVIDERS: readonly MailProviderPreset[] = [
	{
		id: "gmail",
		label: "Gmail",
		domains: ["gmail.com", "googlemail.com"],
		imapServer: "imaps://imap.gmail.com:993",
		smtpServer: "smtp://smtp.gmail.com:587",
		mailboxAliases: {
			inbox: "INBOX",
			sent: "[Gmail]/Sent Mail",
			drafts: "[Gmail]/Drafts",
			trash: "[Gmail]/Trash",
		},
		appPasswordHelp:
			"Gmail needs 2-Step Verification and an app password, not your Google password: https://myaccount.google.com/apppasswords",
	},
	{
		id: "icloud",
		label: "iCloud Mail",
		domains: ["icloud.com", "me.com", "mac.com"],
		imapServer: "imaps://imap.mail.me.com:993",
		smtpServer: "smtp://smtp.mail.me.com:587",
		appPasswordHelp: "iCloud Mail needs an app-specific password: https://account.apple.com (Sign-In and Security)",
	},
	{
		id: "naver",
		label: "Naver Mail",
		domains: ["naver.com"],
		imapServer: "imaps://imap.naver.com:993",
		smtpServer: "smtp://smtp.naver.com:587",
		appPasswordHelp:
			"Naver Mail needs IMAP/SMTP switched on in Mail settings (POP3/IMAP), and an app password when 2-step verification is on.",
	},
	{
		id: "yahoo",
		label: "Yahoo Mail",
		domains: ["yahoo.com", "ymail.com"],
		imapServer: "imaps://imap.mail.yahoo.com:993",
		smtpServer: "smtp://smtp.mail.yahoo.com:587",
		appPasswordHelp: "Yahoo Mail needs an app password: https://login.yahoo.com/account/security",
	},
];

export function detectMailProvider(email: string): MailProviderPreset | undefined {
	const domain = email.split("@")[1]?.toLowerCase();
	return PROVIDERS.find((provider) => domain !== undefined && provider.domains.includes(domain));
}

const EMAIL = /^[^\s@<>(),;:"'\\]+@[^\s@<>(),;:"'\\]+\.[^\s@<>(),;:"'\\]+$/;
const ACCOUNT = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
/** Printable ASCII only: `security find-generic-password -w` prints anything else as hex, so Himalaya would get garbage. */
const PASSWORD = /^[\x20-\x7e]+$/;
const KEYCHAIN_SERVICE_PREFIX = "autorag-mail-";

function tomlString(value: string): string {
	return JSON.stringify(value);
}

export interface HimalayaAccountSpec {
	readonly name: string;
	readonly email: string;
	readonly displayName?: string;
	readonly preset: Pick<MailProviderPreset, "imapServer" | "smtpServer" | "mailboxAliases">;
	readonly passwordCommand: string;
	readonly makeDefault: boolean;
}

/** The `[accounts.<name>]` table, in the shape Himalaya documents: servers by URL, the password as a command. */
export function renderHimalayaAccount(spec: HimalayaAccountSpec): string {
	const starttls = !spec.preset.smtpServer.startsWith("smtps://");
	const command = `'${spec.passwordCommand}'`;
	const lines = [
		`[accounts.${spec.name}]`,
		`email = ${tomlString(spec.email)}`,
		...(spec.displayName === undefined ? [] : [`display-name = ${tomlString(spec.displayName)}`]),
		`default = ${spec.makeDefault ? "true" : "false"}`,
		"",
		`imap.server = '${spec.preset.imapServer}'`,
		`imap.sasl.plain.username = ${tomlString(spec.email)}`,
		`imap.sasl.plain.password.command = ${command}`,
		"",
		`smtp.server = '${spec.preset.smtpServer}'`,
		...(starttls ? ["smtp.starttls = true"] : []),
		`smtp.sasl.plain.username = ${tomlString(spec.email)}`,
		`smtp.sasl.plain.password.command = ${command}`,
		...(spec.preset.mailboxAliases === undefined
			? []
			: [
					"",
					...Object.entries(spec.preset.mailboxAliases).map(([role, name]) => `mailbox.alias.${role} = '${name}'`),
				]),
	];
	return `${lines.join("\n")}\n`;
}

/** Where Himalaya looks for its config when nothing says otherwise. */
export function defaultHimalayaConfigPath(
	platform: NodeJS.Platform,
	env: Readonly<Record<string, string | undefined>>,
	home: string,
): string {
	if (platform === "darwin") return join(home, "Library", "Application Support", "himalaya", "config.toml");
	if (platform === "win32") return join(env.APPDATA ?? join(home, "AppData", "Roaming"), "himalaya", "config.toml");
	return join(env.XDG_CONFIG_HOME ?? join(home, ".config"), "himalaya", "config.toml");
}

interface KeychainBackend {
	/** Stores `secret` under (service, account); the secret never appears in argv. */
	store(run: LoginRunner, account: string, service: string, secret: string): Promise<void>;
	remove(run: LoginRunner, account: string, service: string): Promise<void>;
	/** The command Himalaya runs to read the password back. */
	readCommand(account: string, service: string): string;
}

const macKeychain: KeychainBackend = {
	async store(run, account, service, secret) {
		// `security -i` reads its commands from stdin, so the password is not on a command line; hex avoids quoting.
		const hex = Buffer.from(secret, "utf8").toString("hex");
		const result = await run("security", ["-i"], {
			input: `add-generic-password -U -a "${account}" -s "${service}" -X ${hex}\n`,
		});
		if (!result.ok) {
			throw new MailLoginError(
				`The macOS keychain refused the password: ${result.stderr.trim() || `exit ${result.code}`}`,
			);
		}
	},
	async remove(run, account, service) {
		await run("security", ["delete-generic-password", "-a", account, "-s", service]).catch(() => undefined);
	},
	readCommand: (account, service) => `security find-generic-password -a ${account} -s ${service} -w`,
};

const linuxKeychain: KeychainBackend = {
	async store(run, account, service, secret) {
		const result = await run(
			"secret-tool",
			["store", `--label=AutoRAG mail ${account}`, "service", service, "account", account],
			{
				input: secret,
			},
		);
		if (!result.ok) {
			throw new MailLoginError(
				`secret-tool (libsecret) could not store the password: ${result.stderr.trim() || `exit ${result.code}`}. Install it with your package manager (libsecret-tools) and make sure a keyring is running.`,
			);
		}
	},
	async remove(run, account, service) {
		await run("secret-tool", ["clear", "service", service, "account", account]).catch(() => undefined);
	},
	readCommand: (account, service) => `secret-tool lookup service ${service} account ${account}`,
};

function keychainFor(platform: NodeJS.Platform): KeychainBackend {
	if (platform === "darwin") return macKeychain;
	if (platform === "linux") return linuxKeychain;
	throw new MailLoginError(
		"On Windows, logging in from the command line is not supported yet: there is no keychain command Himalaya can read the password back from. " +
			"Add an account to Himalaya's config.toml yourself (https://github.com/pimalaya/himalaya), then run `autorag connect mail --account <name>`: that wires an existing account and needs no password.",
	);
}

interface ExistingAccount {
	readonly name: string;
	readonly email?: string;
	readonly isDefault: boolean;
}

/** Reads the account tables of a Himalaya config without a TOML parser: names, addresses, and the default flag. */
function readAccounts(text: string): ExistingAccount[] {
	const accounts: ExistingAccount[] = [];
	const header = /^\[accounts\.("?)([^\]"\s]+)\1\]\s*$/gm;
	const matches = [...text.matchAll(header)];
	for (const [index, match] of matches.entries()) {
		const start = (match.index ?? 0) + match[0].length;
		const next = text.slice(start).search(/^\[/m);
		const body = next === -1 ? text.slice(start) : text.slice(start, start + next);
		const email = /^\s*email\s*=\s*["']([^"']*)["']/m.exec(body)?.[1];
		accounts.push({
			name: match[2] as string,
			...(email === undefined ? {} : { email }),
			isDefault: /^\s*default\s*=\s*true\b/m.test(body),
		});
		void index;
	}
	return accounts;
}

function writeAtomically(path: string, contents: string, mode: number): void {
	mkdirSync(dirname(path), { recursive: true });
	const temp = `${path}.autorag-tmp-${process.pid}`;
	writeFileSync(temp, contents, { mode });
	chmodSync(temp, mode);
	renameSync(temp, path);
}

function deriveAccountName(email: string, preset: MailProviderPreset | undefined): string {
	if (preset !== undefined) return preset.id;
	const local = (email.split("@")[0] ?? "")
		.toLowerCase()
		.replace(/[^a-z0-9._-]/g, "-")
		.replace(/^[^a-z0-9]+/, "");
	return (local === "" ? "mail" : local).slice(0, 64);
}

export interface ConnectMailOptions {
	/** The address to log in with. Omitted: wire an account Himalaya already has (`account`, else its default). */
	readonly email?: string;
	/** The Himalaya account name. Defaults to the provider's name (`gmail`) for a new login. */
	readonly account?: string;
	/** The app password, or a function that asks for it. Needed only for a new login, and only then is a function called. */
	readonly password?: string | (() => Promise<string | undefined>);
	readonly displayName?: string;
	readonly imapServer?: string;
	readonly smtpServer?: string;
	/** Explicit Himalaya config file; the platform's default is used when absent. */
	readonly himalayaConfig?: string;
	/** The AutoRAG config to wire. */
	readonly autoragConfig: string;
	/** Wire the send channel too. Default true. */
	readonly send?: boolean;
	/** The send channel only saves drafts. */
	readonly draft?: boolean;
	readonly himalayaBinary?: string;
	readonly mailcrawlBinary?: string;
}

export interface ConnectMailDeps {
	readonly run?: LoginRunner;
	readonly platform?: NodeJS.Platform;
	readonly env?: Readonly<Record<string, string | undefined>>;
	readonly home?: string;
}

export interface MailConnectReport {
	readonly account: string;
	readonly email?: string;
	/** A new Himalaya account was created by this run (as opposed to an existing one reused). */
	readonly loggedIn: boolean;
	readonly verified: true;
	readonly himalayaConfig: string;
	readonly datasource: { readonly key: string; readonly created: boolean };
	readonly channel: { readonly key: string; readonly created: boolean; readonly mode: "send" | "draft" } | null;
	readonly warnings: readonly string[];
	readonly next: readonly string[];
}

const HIMALAYA_INSTALL = "brew install himalaya   (other platforms: https://github.com/pimalaya/himalaya/releases)";
const MAILCRAWL_INSTALL = "npm install -g @nomadamas/mailcrawl";

function isMissing(error: unknown): boolean {
	return (error as { code?: unknown }).code === "ENOENT";
}

interface CheckBackend {
	readonly backend: string;
	readonly ok: boolean;
	readonly error?: string | null;
}

/** `himalaya account check --json`: each backend's own verdict, or undefined when the output is not that. */
function parseCheck(stdout: string): CheckBackend[] | undefined {
	try {
		const parsed = JSON.parse(stdout) as { accounts?: { backends?: CheckBackend[] }[] };
		const backends = parsed.accounts?.[0]?.backends;
		return Array.isArray(backends) ? backends : undefined;
	} catch {
		return undefined;
	}
}

export async function connectMail(options: ConnectMailOptions, deps: ConnectMailDeps = {}): Promise<MailConnectReport> {
	const run = deps.run ?? runLoginCommand;
	const platform = deps.platform ?? process.platform;
	const env = deps.env ?? process.env;
	const home = deps.home ?? homedir();
	const send = options.send !== false;
	const himalaya = options.himalayaBinary ?? "himalaya";
	const warnings: string[] = [];

	if (options.account !== undefined && !ACCOUNT.test(options.account)) {
		throw new MailLoginError(`"${options.account}" is not a usable account name (letters, digits, ".", "_", "-").`);
	}
	const email = options.email?.trim();
	if (email !== undefined && !EMAIL.test(email)) {
		throw new MailLoginError(`"${email}" is not an email address.`);
	}

	try {
		await run(himalaya, ["--version"]);
	} catch (error) {
		if (isMissing(error))
			throw new MailLoginError(`himalaya is not installed or not on PATH. Install it with: ${HIMALAYA_INSTALL}`);
		throw error;
	}
	try {
		await run(options.mailcrawlBinary ?? "mailcrawl", ["--help"]);
	} catch (error) {
		// mailcrawl is the read half only: a login that sends fine must not die because search is not ready yet.
		warnings.push(
			isMissing(error)
				? `mailcrawl is not installed, so mail cannot be indexed for search yet. Install it with: ${MAILCRAWL_INSTALL}`
				: `mailcrawl could not be started (${error instanceof Error ? error.message : String(error)}), so mail cannot be indexed for search yet. Reinstall it with: ${MAILCRAWL_INSTALL}`,
		);
	}

	const himalayaConfig = options.himalayaConfig ?? defaultHimalayaConfigPath(platform, env, home);
	const explicitHimalayaConfig = options.himalayaConfig !== undefined;
	const existingText = existsSync(himalayaConfig) ? readFileSync(himalayaConfig, "utf8") : "";
	const existing = readAccounts(existingText);
	const preset = email === undefined ? undefined : detectMailProvider(email);

	// Which account, and does it already exist?
	let account: string;
	let reuse = false;
	if (email === undefined) {
		const chosen =
			options.account !== undefined
				? existing.find((candidate) => candidate.name === options.account)
				: (existing.find((candidate) => candidate.isDefault) ?? (existing.length === 1 ? existing[0] : undefined));
		if (chosen === undefined) {
			throw new MailLoginError(
				options.account !== undefined
					? `Himalaya has no account "${options.account}" (it has: ${existing.map((a) => a.name).join(", ") || "none"}). Log in with \`autorag connect mail --email you@example.com\`.`
					: existing.length === 0
						? "Himalaya has no account yet. Log in with `autorag connect mail --email you@example.com`."
						: `Himalaya has several accounts (${existing.map((a) => a.name).join(", ")}) and none is the default. Name one with --account.`,
			);
		}
		account = chosen.name;
		reuse = true;
	} else {
		const sameAddress = existing.find((candidate) => candidate.email?.toLowerCase() === email.toLowerCase());
		const name = options.account ?? sameAddress?.name ?? deriveAccountName(email, preset);
		if (!ACCOUNT.test(name))
			throw new MailLoginError(
				`"${name}" is not a usable account name (letters, digits, ".", "_", "-"). Pass --account.`,
			);
		const taken = existing.find((candidate) => candidate.name === name);
		if (taken !== undefined && taken.email?.toLowerCase() !== email.toLowerCase()) {
			throw new MailLoginError(
				`A Himalaya account named "${name}" already exists for ${taken.email ?? "another address"}; it was not touched. Pick another name with --account.`,
			);
		}
		account = name;
		reuse = taken !== undefined;
	}

	let appended: { readonly before: string; readonly after: string; readonly existed: boolean } | undefined;
	let keychainService: string | undefined;
	let keychain: KeychainBackend | undefined;

	const rollback = async (): Promise<void> => {
		if (keychain !== undefined && keychainService !== undefined && email !== undefined) {
			await keychain.remove(run, email, keychainService);
		}
		if (
			appended !== undefined &&
			existsSync(himalayaConfig) &&
			readFileSync(himalayaConfig, "utf8") === appended.after
		) {
			if (appended.existed) writeAtomically(himalayaConfig, appended.before, statSync(himalayaConfig).mode & 0o777);
			else rmSync(himalayaConfig, { force: true });
		}
	};

	try {
		if (!reuse) {
			if (email === undefined) throw new MailLoginError("An email address is needed to log in.");
			const password = typeof options.password === "function" ? await options.password() : options.password;
			if (password === undefined) {
				throw new MailLoginError(
					`A password is needed to log in${preset === undefined ? "" : `. ${preset.appPasswordHelp}`}. Pass it on stdin with --password-stdin, or run this in a terminal to be asked.`,
				);
			}
			const secret = password.trim();
			if (secret === "" || !PASSWORD.test(secret)) {
				throw new MailLoginError(
					"The password must be printable ASCII on one line (an app password is). The keychain could not hand anything else back to Himalaya unchanged.",
				);
			}
			const imapServer = options.imapServer ?? preset?.imapServer;
			const smtpServer = options.smtpServer ?? preset?.smtpServer;
			if (imapServer === undefined || smtpServer === undefined) {
				throw new MailLoginError(
					`${email} is not on a provider AutoRAG knows (${PROVIDERS.map((p) => p.domains[0]).join(", ")}). Give the servers with --imap-server imaps://host:993 and --smtp-server smtp://host:587.`,
				);
			}
			keychain = keychainFor(platform);
			keychainService = `${KEYCHAIN_SERVICE_PREFIX}${account}`;
			await keychain.store(run, email, keychainService, secret);

			const block = renderHimalayaAccount({
				name: account,
				email,
				...(options.displayName === undefined ? {} : { displayName: options.displayName }),
				preset: {
					imapServer,
					smtpServer,
					...(preset?.mailboxAliases === undefined ? {} : { mailboxAliases: preset.mailboxAliases }),
				},
				passwordCommand: keychain.readCommand(email, keychainService),
				makeDefault: !existing.some((candidate) => candidate.isDefault),
			});
			const separator =
				existingText === "" || existingText.endsWith("\n\n") ? "" : existingText.endsWith("\n") ? "\n" : "\n\n";
			const after = `${existingText}${separator}${block}`;
			if (existingText !== "") copyFileSync(himalayaConfig, `${himalayaConfig}.autorag-backup`);
			const mode = existingText === "" ? 0o600 : statSync(himalayaConfig).mode & 0o777;
			writeAtomically(himalayaConfig, after, mode);
			appended = { before: existingText, after, existed: existingText !== "" };
		}

		// Prove it against the real servers before anything else is wired.
		const checkArgs = [
			`--account=${account}`,
			...(explicitHimalayaConfig ? [`--config=${himalayaConfig}`] : []),
			"account",
			"check",
			"--json",
		];
		const check = await run(himalaya, checkArgs);
		const backends = parseCheck(check.stdout);
		const needed = send ? ["imap", "smtp"] : ["imap"];
		const failures =
			backends === undefined
				? check.ok
					? []
					: [check.stderr.trim() || check.stdout.trim() || `exit code ${check.code}`]
				: backends
						.filter((backend) => needed.includes(backend.backend) && !backend.ok)
						.map((backend) => `${backend.backend}: ${backend.error ?? "failed"}`);
		if (failures.length > 0) {
			const help = !reuse && preset !== undefined ? ` ${preset.appPasswordHelp}` : "";
			throw new MailLoginError(
				`Himalaya could not log in to ${email ?? `account "${account}"`}: ${failures.join("; ")}.${help}`,
			);
		}
	} catch (error) {
		await rollback();
		throw error;
	}

	const wired = wireAutoragConfig(options.autoragConfig, {
		account,
		...(explicitHimalayaConfig ? { himalayaConfig } : {}),
		send,
		draft: options.draft === true,
	});

	return {
		account,
		...(email === undefined ? {} : { email }),
		loggedIn: !reuse,
		verified: true,
		himalayaConfig,
		datasource: wired.datasource,
		channel: wired.channel,
		warnings,
		next: [
			"autorag refresh --method datasources   # index your mail for search",
			...(wired.channel === null
				? []
				: [
						wired.channel.mode === "draft"
							? "Ask the agent to write an email: it is saved to your Drafts mailbox and nothing is sent."
							: "Ask the agent to send an email: every message is shown to you, in full, before it goes.",
					]),
		],
	};
}

interface WireOptions {
	readonly account: string;
	readonly himalayaConfig?: string;
	readonly send: boolean;
	readonly draft: boolean;
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Adds the mailcrawl connection and the himalaya channel to the AutoRAG config, keeping everything else as it is. */
function wireAutoragConfig(path: string, options: WireOptions) {
	const config: Record<string, unknown> = existsSync(path) ? readRawConfigObject(path) : { searchPaths: [] };

	const datasources = isRecord(config.datasources) ? { ...config.datasources } : {};
	const sameConnection = Object.entries(datasources).find(
		([, value]) =>
			isRecord(value) &&
			value.type === "mailcrawl" &&
			isRecord(value.connector) &&
			value.connector.account === options.account,
	);
	let datasourceKey: string;
	let datasourceCreated: boolean;
	if (sameConnection !== undefined) {
		datasourceKey = sameConnection[0];
		datasourceCreated = false;
	} else {
		datasourceKey = datasources.mailcrawl === undefined ? "mailcrawl" : `mailcrawl-${options.account}`;
		datasources[datasourceKey] = {
			type: "mailcrawl",
			instanceId: options.account,
			connector: {
				account: options.account,
				mailbox: "INBOX",
				// mailcrawl's own default is a `.mailcrawl` folder in whatever directory it runs from: a mail archive
				// must not land wherever a refresh happened to start, so it lives beside the config it belongs to.
				dataDir: join(dirname(path), "mailcrawl", options.account),
				...(options.himalayaConfig === undefined ? {} : { himalayaConfig: options.himalayaConfig }),
			},
		};
		datasourceCreated = true;
	}
	config.datasources = datasources;

	let channel: { key: string; created: boolean; mode: "send" | "draft" } | null = null;
	if (options.send) {
		const messaging = isRecord(config.messaging) ? { ...config.messaging } : {};
		const channels = isRecord(messaging.channels) ? { ...messaging.channels } : {};
		const same = Object.entries(channels).find(
			([, value]) => isRecord(value) && value.kind === "himalaya" && value.account === options.account,
		);
		if (same !== undefined) {
			// An existing channel keeps its mode: running the login again must never turn a draft channel into a sending one.
			const mode = (isRecord(same[1]) && same[1].mode === "draft" ? "draft" : "send") as "send" | "draft";
			channel = { key: same[0], created: false, mode };
		} else {
			const key = channels.mail === undefined ? "mail" : `mail-${options.account}`;
			const mode = options.draft ? "draft" : "send";
			channels[key] = {
				kind: "himalaya",
				account: options.account,
				mode,
				...(options.himalayaConfig === undefined ? {} : { himalayaConfig: options.himalayaConfig }),
			};
			channel = { key, created: true, mode };
		}
		messaging.channels = channels;
		config.messaging = messaging;
	}

	writeConfigObject(path, config);
	return { datasource: { key: datasourceKey, created: datasourceCreated }, channel };
}
