import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { isAbsolute, join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { runSetup } from "../../src/cli/setup.ts";
import { discoverBookmarkFiles, resolveDefaultBrowserRoots } from "../../src/datasource/skills/bookmarks/paths.ts";
import { stopInlDaemon } from "../../src/embedding/daemon.ts";
import type { ManagedEmbedder } from "../../src/embedding/embedder.ts";
import type { CloudFileProbe, CloudRoot } from "../../src/filesystem/cloud-placeholder.ts";
import { writeFakeInlServe } from "../helpers/fake-inl-serve.ts";

function fakeCloudProbe(roots: readonly CloudRoot[]): CloudFileProbe {
	return {
		cloudRoots: async () => roots,
		datalessAmong: async () => new Set<string>(),
		providerOf: async () => undefined,
		canRelease: () => false,
		evict: async () => ({ ok: false, message: "not used" }),
	};
}

const roots: string[] = [];
afterEach(() => {
	// Windows can briefly hold the fixture executable open after its daemon stops answering.
	for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true, maxRetries: 10 });
});
function fakeLock() {
	return { path: "setup.lock", contents: "", assertOwned() {}, release() {} };
}

function fakeEmbedder(options: {
	readonly backend?: "daemon" | "in-process" | "remote" | "none";
	readonly alive?: boolean;
	readonly detail?: string;
	readonly identity?: { provider: string; model: string; dimension: number };
	readonly identityError?: string;
}): ManagedEmbedder {
	return {
		health: async () => ({
			backend: options.backend ?? "daemon",
			alive: options.alive ?? true,
			...(options.detail === undefined ? {} : { detail: options.detail }),
		}),
		identity: async () => {
			if (options.identityError !== undefined) throw new Error(options.identityError);
			return options.identity ?? { provider: "minsync", model: "Qwen/Qwen3-Embedding-0.6B", dimension: 1024 };
		},
		embed: async (texts) => texts.map(() => [0]),
		describeEndpoint: async () => undefined,
		close: async () => undefined,
	};
}

describe("setup finds wombat where cargo installs it", () => {
	it("falls back to ~/.cargo/bin when PATH does not carry it (GUI and launchd processes)", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-wombat-"));
		roots.push(root);
		const bin = join(root, ".cargo", "bin");
		mkdirSync(bin, { recursive: true });
		const wombat = join(bin, process.platform === "win32" ? "wombat.exe" : "wombat");
		writeFileSync(wombat, "#!/bin/sh\n", { mode: 0o755 });
		const configPath = join(root, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({ searchPaths: [join(root, "docs")], workspacePath: root, datasources: { wombat: {} } }),
		);
		const report = await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				env: { PATH: "/bin", HOME: root },
				pathExists: () => true,
				acquireLock: fakeLock,
				embedder: fakeEmbedder({}),
			},
		});
		expect(report.datasources.find((d) => d.name === "wombat")).toEqual({ name: "wombat", state: "configured" });

		rmSync(wombat);
		const missing = await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				env: { PATH: "/bin", HOME: root },
				pathExists: () => true,
				acquireLock: fakeLock,
				embedder: fakeEmbedder({}),
			},
		});
		expect(missing.datasources.find((d) => d.name === "wombat")).toMatchObject({
			state: "skipped",
			reason: "missing wombat binary",
		});
	});
});

describe("setup orchestration", () => {
	it("keeps probes independent, preserves operator embedder config, and degrades to BM25", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-"));
		roots.push(root);
		const configPath = join(root, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: ["/docs"],
				workspacePath: root,
				minSync: {
					embedder: { id: "operator-model", baseUrl: "https://remote.invalid/v1", apiKeyEnv: "SECRET_KEY" },
				},
				datasources: { discord: { connector: { binaryPath: "/bin/sh" } } },
			}),
		);
		const report = await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				env: { PATH: "/bin", HOME: root },
				executable: (name) => (name === "/bin/sh" ? name : undefined),
				pathExists: () => true,
				acquireLock: fakeLock,
				embedder: fakeEmbedder({ identityError: "health /Users/alice/.secret/token=abc" }),
			},
		});
		expect(report.mode).toBe("sparse");
		expect(report.datasources.find((d) => d.name === "discord")?.state).toBe("blocked");
		expect(JSON.stringify(report)).not.toContain("/Users/alice");
		const config = JSON.parse(readFileSync(configPath, "utf8"));
		expect(config.minSync.embedder).toEqual({
			id: "operator-model",
			baseUrl: "https://remote.invalid/v1",
			apiKeyEnv: "SECRET_KEY",
		});
	});

	it("reports semantic mode and the backend that answered, and writes MinSync's local default", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-"));
		roots.push(root);
		const configPath = join(root, "config.json");
		writeFileSync(configPath, JSON.stringify({ searchPaths: [join(root, "docs")], workspacePath: root }));
		const report = await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				env: { PATH: "/bin", HOME: root },
				executable: () => undefined,
				pathExists: () => true,
				acquireLock: fakeLock,
				embedder: fakeEmbedder({ backend: "daemon" }),
			},
		});
		expect(report.mode).toBe("semantic");
		expect(report.ok).toBe(true);
		expect(report.remediation).toBeUndefined();
		expect(report.embedding).toEqual({
			backend: "daemon",
			provider: "minsync",
			model: "Qwen/Qwen3-Embedding-0.6B",
			dimension: 1024,
		});
		const config = JSON.parse(readFileSync(configPath, "utf8"));
		expect(config.minSync.embedder).toEqual({
			id: "auto",
		});
	});

	it("is still semantic when no daemon runs but MinSync's in-process engine answers", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-"));
		roots.push(root);
		const configPath = join(root, "config.json");
		writeFileSync(configPath, JSON.stringify({ searchPaths: [join(root, "docs")], workspacePath: root }));
		const report = await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				env: { PATH: "/bin", HOME: root },
				executable: () => undefined,
				pathExists: () => true,
				acquireLock: fakeLock,
				embedder: fakeEmbedder({ backend: "in-process" }),
			},
		});
		expect(report.mode).toBe("semantic");
		expect(report.embedding).toMatchObject({ backend: "in-process" });
	});

	it("reports a configured remote endpoint as the backend and does not rewrite the operator's config", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-"));
		roots.push(root);
		const configPath = join(root, "config.json");
		const original = {
			searchPaths: [join(root, "docs")],
			workspacePath: root,
			minSync: { embedder: { id: "openai:text-embedding-3-small", apiKeyEnv: "OPENAI_API_KEY" } },
		};
		writeFileSync(configPath, JSON.stringify(original));
		const report = await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				env: { PATH: "/bin", HOME: root },
				executable: () => undefined,
				pathExists: () => true,
				acquireLock: fakeLock,
				embedder: fakeEmbedder({
					backend: "remote",
					identity: { provider: "openai", model: "text-embedding-3-small", dimension: 1536 },
				}),
			},
		});
		expect(report.embedding).toMatchObject({ backend: "remote", provider: "openai", dimension: 1536 });
		expect(JSON.parse(readFileSync(configPath, "utf8")).minSync.embedder).toEqual(original.minSync.embedder);
	});

	it("never requires an env credential for a CLI-backed datasource", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-"));
		roots.push(root);
		const configPath = join(root, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [join(root, "docs")],
				workspacePath: root,
				datasources: {
					discord: {
						instanceId: "geumcheon-artville",
						connector: {
							tokenEnv: "DISCORD_BOT_TOKEN",
							guildId: "1490970691820847155",
							channels: ["일반"],
							maxDocuments: 300,
						},
					},
					slack: { connector: { tokenEnv: "SLACK_TOKEN" } },
					github: { connector: { tokenEnv: "GITHUB_TOKEN", repos: ["Marker-Inc-Korea/AutoRAG"] } },
				},
			}),
		);
		const report = await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				env: { PATH: "/bin", HOME: root },
				executable: (name) => (name === "discrawl" || name === "slacrawl" ? `/usr/local/bin/${name}` : undefined),
				pathExists: () => true,
				acquireLock: fakeLock,
				embedder: fakeEmbedder({}),
			},
		});
		// The discord datasource reads discrawl's native store: the optional bot
		// token is not a runtime requirement, so the probe must not invent one.
		expect(report.datasources.find((entry) => entry.name === "discord")?.state).toBe("configured");
		expect(JSON.stringify(report)).not.toContain("DISCORD_BOT_TOKEN");
		expect(report.datasources.find((entry) => entry.name === "slack")?.state).toBe("configured");
		// A non-CLI connector still owns an AutoRAG-side credential.
		expect(report.datasources.find((entry) => entry.name === "github")).toMatchObject({
			state: "skipped",
			reason: "credential GITHUB_TOKEN is unavailable",
		});
	});

	it("treats an Obsidian vault as configured without any external binary", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-"));
		roots.push(root);
		const configPath = join(root, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [join(root, "docs")],
				workspacePath: root,
				datasources: { obsidian: { connector: { vaultPath: join(root, "vault") } } },
			}),
		);
		const report = await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				env: { PATH: "/bin", HOME: root },
				executable: () => undefined,
				pathExists: () => true,
				acquireLock: fakeLock,
				embedder: fakeEmbedder({}),
			},
		});
		expect(report.datasources.find((entry) => entry.name === "obsidian")?.state).toBe("configured");
	});

	describe("macOS-only kakao (#1998)", () => {
		async function setupOn(platform: NodeJS.Platform, datasources: Record<string, unknown>) {
			const root = mkdtempSync(join(tmpdir(), "autorag-setup-"));
			roots.push(root);
			const configPath = join(root, "config.json");
			writeFileSync(
				configPath,
				JSON.stringify({ searchPaths: [join(root, "docs")], workspacePath: root, datasources }),
			);
			const report = await runSetup({
				configPath,
				workspacePath: root,
				deps: {
					platform,
					env: { PATH: "/bin", HOME: root },
					executable: () => undefined,
					pathExists: () => true,
					acquireLock: fakeLock,
					embedder: fakeEmbedder({}),
				},
			});
			return report.datasources;
		}

		const names = async (platform: NodeJS.Platform, datasources: Record<string, unknown> = {}) =>
			(await setupOn(platform, datasources)).map((entry) => entry.name);

		it("does not offer kakao or imessage on linux or windows when nothing configures them", async () => {
			for (const platform of ["linux", "win32"] as const) {
				const offered = await names(platform);
				expect(offered).not.toContain("kakao");
				expect(offered).not.toContain("imessage");
			}
		});

		it("still offers them on darwin, and every other built-in stays offered everywhere", async () => {
			const darwin = await names("darwin");
			expect(darwin).toContain("kakao");
			expect(darwin).toContain("imessage");
			expect(darwin).toContain("apple-notes");
			expect(await names("linux")).toEqual(
				darwin.filter((name) => name !== "kakao" && name !== "imessage" && name !== "apple-notes"),
			);
		});

		it("reports configured kakao or imessage connections as unsupported instead of probing them", async () => {
			const report = await setupOn("linux", {
				kakao: { connector: { binaryPath: "/opt/lazykatok" } },
				"family-kakao": { type: "kakao" },
				imessage: { connector: { binaryPath: "/opt/imsgcrawl" } },
				"family-imessage": { type: "imessage" },
			});
			for (const name of ["kakao", "family-kakao", "imessage", "family-imessage"]) {
				expect(report.find((entry) => entry.name === name)).toEqual({
					name,
					state: "skipped",
					reason: "not supported on linux",
				});
			}
		});
	});

	it("reports that no embedding backend is alive, with the way out, instead of discarding it", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-"));
		roots.push(root);
		const configPath = join(root, "config.json");
		writeFileSync(configPath, JSON.stringify({ searchPaths: [join(root, "docs")], workspacePath: root }));
		const report = await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				env: { PATH: "/bin", HOME: root },
				executable: () => undefined,
				pathExists: () => true,
				acquireLock: fakeLock,
				embedder: fakeEmbedder({
					alive: false,
					backend: "none",
					detail: "addon missing at /Users/alice/secret token=abc",
				}),
			},
		});
		expect(report.mode).toBe("sparse");
		expect(report.embedding.reason).toContain("addon missing");
		expect(JSON.stringify(report)).not.toContain("/Users/alice");
		expect(report.remediation).toContain("inl serve");
	});
});

describe("cloud and network folder migration report", () => {
	it("reports detected cloud/network folders not covered by searchPaths, each with the add command", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-cloud-"));
		roots.push(root);
		const configPath = join(root, "config.json");
		const docs = join(root, "docs");
		writeFileSync(configPath, JSON.stringify({ searchPaths: [docs], workspacePath: root }));
		const googleDrive = join(root, "Library", "CloudStorage", "GoogleDrive-user");
		const iCloud = join(root, "Library", "Mobile Documents");
		const share = join(root, "Volumes", "shared");

		const report = await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				env: { PATH: "/bin", HOME: root },
				executable: () => undefined,
				pathExists: () => true,
				acquireLock: fakeLock,
				embedder: fakeEmbedder({}),
				cloudProbe: fakeCloudProbe([
					{ path: googleDrive, kind: "file-provider" },
					{ path: iCloud, kind: "file-provider" },
					{ path: docs, kind: "file-provider" },
					{ path: share, kind: "network" },
				]),
			},
		});

		// `docs` is covered by searchPaths and is not reported; the rest are, in probe order.
		expect(report.cloudFolders?.map((folder) => folder.path)).toEqual([googleDrive, iCloud, share]);
		expect(report.cloudFolders?.map((folder) => folder.kind)).toEqual(["file-provider", "file-provider", "network"]);
		expect(report.cloudFolders?.[0]?.command).toBe(`autorag init --search-paths '${googleDrive}'`);
		expect(report.cloudFolders?.[2]?.command).toBe(`autorag init --search-paths '${share}'`);
		// Detection is additive: readiness still reflects the embedding backend and datasources only.
		const withoutProbe = await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				env: { PATH: "/bin", HOME: root },
				executable: () => undefined,
				pathExists: () => true,
				acquireLock: fakeLock,
				embedder: fakeEmbedder({}),
				cloudProbe: fakeCloudProbe([]),
			},
		});
		expect(report.ok).toBe(withoutProbe.ok);
		expect(withoutProbe.cloudFolders).toBeUndefined();
	});

	it("omits the report when a probe finds nothing and never fails setup when a probe throws", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-cloud-"));
		roots.push(root);
		const configPath = join(root, "config.json");
		writeFileSync(configPath, JSON.stringify({ searchPaths: [join(root, "docs")], workspacePath: root }));
		const baseDeps = {
			env: { PATH: "/bin", HOME: root } as NodeJS.ProcessEnv,
			executable: () => undefined,
			pathExists: () => true,
			acquireLock: fakeLock,
			embedder: fakeEmbedder({}),
		};

		const empty = await runSetup({
			configPath,
			workspacePath: root,
			deps: { ...baseDeps, cloudProbe: fakeCloudProbe([]) },
		});
		expect(empty.cloudFolders).toBeUndefined();

		const throwingProbe: CloudFileProbe = {
			...fakeCloudProbe([]),
			cloudRoots: async () => {
				throw new Error("no mount helper");
			},
		};
		const threw = await runSetup({
			configPath,
			workspacePath: root,
			deps: { ...baseDeps, cloudProbe: throwingProbe },
		});
		expect(threw.cloudFolders).toBeUndefined();
	});

	it.skipIf(process.platform === "win32")(
		"quotes the add command so a folder name cannot inject shell syntax",
		async () => {
			const root = mkdtempSync(join(tmpdir(), "autorag-setup-cloud-quote-"));
			roots.push(root);
			const configPath = join(root, "config.json");
			writeFileSync(configPath, JSON.stringify({ searchPaths: [join(root, "docs")], workspacePath: root }));
			// A mount or folder name is user-controlled: quotes, a backslash, `$(...)` and backticks must stay literal.
			const hostile = join(root, `it's "my" \\ $(touch pwned) \`id\``);
			const report = await runSetup({
				configPath,
				workspacePath: root,
				deps: {
					env: { PATH: "/bin", HOME: root },
					executable: () => undefined,
					pathExists: () => true,
					acquireLock: fakeLock,
					embedder: fakeEmbedder({}),
					cloudProbe: fakeCloudProbe([{ path: hostile, kind: "network" }]),
				},
			});

			const command = report.cloudFolders?.[0]?.command ?? "";
			const echoed = spawnSync(
				"/bin/sh",
				["-c", `printf %s ${command.slice("autorag init --search-paths ".length)}`],
				{
					encoding: "utf8",
					cwd: root,
				},
			);
			expect(echoed.stdout).toBe(hostile);
			expect(existsSync(join(root, "pwned"))).toBe(false);
		},
	);
});

describe("discord native store probe", () => {
	async function probeDiscord(existing: (path: string) => boolean, env: Record<string, string>) {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-discrawl-"));
		roots.push(root);
		const configPath = join(root, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({ searchPaths: [join(root, "docs")], workspacePath: root, datasources: { discord: {} } }),
		);
		const report = await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				env: { PATH: "/bin", ...env },
				executable: (name) => (name === "discrawl" ? "/opt/homebrew/bin/discrawl" : undefined),
				pathExists: existing,
				acquireLock: fakeLock,
				embedder: fakeEmbedder({ alive: false, backend: "none", detail: "offline" }),
			},
		});
		return { root, entry: report.datasources.find((d) => d.name === "discord") };
	}

	it("finds discrawl's own macOS default store instead of requiring an AutoRAG-managed one", async () => {
		const home = "/home-under-test";
		const native = join(home, "Library", "Application Support", "discrawl", "discrawl.db");
		const { entry } = await probeDiscord((path) => path === native, { HOME: home });
		expect(entry?.reason).not.toBe("native store is not present");
		expect(entry?.state).toBe("blocked");
	});

	it("finds discrawl's XDG data store", async () => {
		const native = join("/xdg-data", "discrawl", "discrawl.db");
		const { entry } = await probeDiscord((path) => path === native, { HOME: "/h", XDG_DATA_HOME: "/xdg-data" });
		expect(entry?.reason).not.toBe("native store is not present");
	});

	it("still skips discord when no discrawl store exists anywhere", async () => {
		const { entry } = await probeDiscord(() => false, { HOME: "/nowhere" });
		expect(entry).toMatchObject({ state: "skipped", reason: "native store is not present" });
	});

	it("honours an explicit connector store path only", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-discrawl-explicit-"));
		roots.push(root);
		const configPath = join(root, "config.json");
		const explicit = join(root, "custom", "discrawl.db");
		writeFileSync(
			configPath,
			JSON.stringify({ workspacePath: root, datasources: { discord: { connector: { databasePath: explicit } } } }),
		);
		const seen: string[] = [];
		await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				env: { PATH: "/bin", HOME: "/h" },
				executable: (name) => (name === "discrawl" ? "/bin/discrawl" : undefined),
				pathExists: (path) => {
					seen.push(path);
					return false;
				},
				acquireLock: fakeLock,
				embedder: fakeEmbedder({ alive: false, backend: "none", detail: "offline" }),
			},
		});
		expect(seen.filter((path) => path.includes("discrawl"))).toEqual([explicit]);
	});

	async function discordCandidates(env: Record<string, string>): Promise<string[]> {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-discrawl-home-"));
		roots.push(root);
		const configPath = join(root, "config.json");
		writeFileSync(configPath, JSON.stringify({ workspacePath: root, datasources: { discord: {} } }));
		const seen: string[] = [];
		await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				env: { PATH: "/bin", ...env },
				executable: (name) => (name === "discrawl" ? "/bin/discrawl" : undefined),
				pathExists: (path) => {
					seen.push(path);
					return false;
				},
				acquireLock: fakeLock,
				embedder: fakeEmbedder({ alive: false, backend: "none", detail: "offline" }),
			},
		});
		return seen.filter((path) => path.includes("discrawl"));
	}

	it("resolves an empty or relative HOME to an absolute OS home", async () => {
		for (const home of ["", "relative-home"]) {
			const candidates = await discordCandidates({ HOME: home });
			expect(candidates.length).toBeGreaterThan(0);
			expect(candidates.every((path) => isAbsolute(path))).toBe(true);
		}
	});

	it("falls back to USERPROFILE when HOME is unset", async () => {
		const candidates = await discordCandidates({ USERPROFILE: "/win-home" });
		expect(candidates).toContain(join("/win-home", "Library", "Application Support", "discrawl", "discrawl.db"));
		expect(candidates).toContain(join("/win-home", ".discrawl", "discrawl.db"));
	});

	it("includes LOCALAPPDATA discrawl archive on win32", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-discrawl-win32-"));
		roots.push(root);
		const configPath = join(root, "config.json");
		writeFileSync(configPath, JSON.stringify({ workspacePath: root, datasources: { discord: {} } }));
		const localAppData = "C:\\Users\\Alice\\AppData\\Local";
		const seen: string[] = [];
		await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				platform: "win32",
				env: { PATH: "/bin", USERPROFILE: "C:\\Users\\Alice", localappdata: localAppData },
				executable: (name) => (name === "discrawl" ? "/bin/discrawl.exe" : undefined),
				pathExists: (path) => {
					seen.push(path);
					return false;
				},
				acquireLock: fakeLock,
				embedder: fakeEmbedder({ alive: false, backend: "none", detail: "offline" }),
			},
		});
		expect(seen).toContain(join(localAppData, "discrawl", "discrawl.db"));
	});

	it("ignores a relative XDG_DATA_HOME", async () => {
		const candidates = await discordCandidates({ HOME: "/h", XDG_DATA_HOME: "relative-xdg" });
		expect(candidates).not.toContain(join("relative-xdg", "discrawl", "discrawl.db"));
	});

	it("installs filee-cli alongside the agent, and says where it came from", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-"));
		roots.push(root);
		const configPath = join(root, "config.json");
		writeFileSync(configPath, JSON.stringify({ searchPaths: [join(root, "docs")], workspacePath: root }));
		const asked: unknown[] = [];
		const report = await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				env: { PATH: "/bin", HOME: root },
				executable: () => undefined,
				pathExists: () => true,
				acquireLock: fakeLock,
				embedder: fakeEmbedder({ backend: "daemon" }),
				filee: async (options) => {
					asked.push(options);
					return { path: join(root, "tools", "filee-cli", "filee-cli"), source: "installed" };
				},
			},
		});
		expect(asked).toEqual([{ executable: undefined, autoInstall: undefined }]);
		expect(report.filee).toEqual({ state: "installed", path: join(root, "tools", "filee-cli", "filee-cli") });
		expect(report.ok).toBe(true);
	});

	it("reports a failed filee-cli install without failing the rest of setup", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-"));
		roots.push(root);
		const configPath = join(root, "config.json");
		writeFileSync(configPath, JSON.stringify({ searchPaths: [join(root, "docs")], workspacePath: root }));
		const report = await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				env: { PATH: "/bin", HOME: root },
				executable: () => undefined,
				pathExists: () => true,
				acquireLock: fakeLock,
				embedder: fakeEmbedder({ backend: "daemon" }),
				filee: async () => {
					throw new Error("network down at /Users/alice/x");
				},
			},
		});
		expect(report.mode).toBe("semantic");
		expect(report.filee?.state).toBe("failed");
		expect(report.filee?.reason).toContain("network down");
		expect(JSON.stringify(report)).not.toContain("/Users/alice");
	});

	it("leaves filee-cli alone when the operator turned conversion or auto-install off", async () => {
		for (const filee of [{ enabled: false }, { autoInstall: false }]) {
			const root = mkdtempSync(join(tmpdir(), "autorag-setup-"));
			roots.push(root);
			const configPath = join(root, "config.json");
			writeFileSync(configPath, JSON.stringify({ searchPaths: [join(root, "docs")], workspacePath: root, filee }));
			let called = false;
			const report = await runSetup({
				configPath,
				workspacePath: root,
				deps: {
					env: { PATH: "/bin", HOME: root },
					executable: () => undefined,
					pathExists: () => true,
					acquireLock: fakeLock,
					embedder: fakeEmbedder({ backend: "daemon" }),
					filee: async () => {
						called = true;
						return { path: "x", source: "installed" };
					},
				},
			});
			expect(called).toBe(false);
			expect(report.filee?.state).toBe("skipped");
		}
	});
});

describe("setup auto-starts inl daemon when none is running (#2216)", () => {
	afterEach(() => vi.unstubAllEnvs());

	it("starts inl serve from PATH and reports mode: semantic with backend: daemon", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-inl-"));
		const bin = mkdtempSync(join(tmpdir(), "autorag-setup-bin-"));
		roots.push(root, bin);
		const previousCwd = process.cwd();
		const configPath = join(root, "config.json");
		writeFileSync(configPath, JSON.stringify({ searchPaths: [join(root, "docs")], workspacePath: root }));
		try {
			if (process.platform === "win32") {
				vi.stubEnv("LOCALAPPDATA", join(root, ".cache"));
				process.chdir(root);
			}
			writeFakeInlServe(bin, { dimension: 768 });
			const report = await runSetup({
				configPath,
				workspacePath: root,
				deps: {
					env: { ...process.env, HOME: root, PATH: bin },
					executable: () => undefined,
					pathExists: () => true,
					acquireLock: fakeLock,
					filee: async () => ({ path: "x", source: "path" }),
				},
			});
			expect(report.mode).toBe("semantic");
			expect(report.embedding).toMatchObject({
				backend: "daemon",
				provider: "minsync",
				dimension: 768,
			});
		} finally {
			if (process.platform === "win32") process.chdir(previousCwd);
			await stopInlDaemon({ home: root });
		}
	}, 40_000);

	it("reports a missing-launcher error without mentioning @nomadamas/minsync-native", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-no-inl-"));
		const bin = mkdtempSync(join(tmpdir(), "autorag-setup-empty-bin-"));
		roots.push(root, bin);
		if (process.platform === "win32") vi.stubEnv("LOCALAPPDATA", join(root, ".cache"));
		const configPath = join(root, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [join(root, "docs")],
				workspacePath: root,
				minSync: { enabled: true, autoInstall: false },
			}),
		);
		const report = await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				env: { HOME: root, PATH: bin },
				executable: () => undefined,
				pathExists: () => true,
				acquireLock: fakeLock,
				filee: async () => ({ path: "x", source: "path" }),
			},
		});
		expect(report.mode).toBe("sparse");
		expect(report.embedding.reason ?? "").not.toContain("@nomadamas/minsync-native");
		expect(report.embedding.reason ?? "").toContain("inl serve");
	});
});

describe("setup bookmarks probe", () => {
	it("reports bookmarks as configured when profilePath exists and skipped when missing", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-bookmarks-"));
		roots.push(root);
		const profileDir = join(root, "Chrome", "Default");
		mkdirSync(profileDir, { recursive: true });
		const bookmarksFile = join(profileDir, "Bookmarks");
		writeFileSync(bookmarksFile, JSON.stringify({ version: 1, roots: {} }));
		const configPath = join(root, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [join(root, "docs")],
				workspacePath: root,
				datasources: {
					bookmarks: { connector: { profilePath: profileDir } },
				},
			}),
		);
		const configured = await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				env: { HOME: root, PATH: "/bin" },
				executable: () => undefined,
				acquireLock: fakeLock,
				embedder: fakeEmbedder({}),
			},
		});
		expect(configured.datasources.find((entry) => entry.name === "bookmarks")).toEqual({
			name: "bookmarks",
			state: "configured",
		});

		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [join(root, "docs")],
				workspacePath: root,
				datasources: {
					bookmarks: { connector: { profilePath: join(root, "missing-profile") } },
				},
			}),
		);
		const missing = await runSetup({
			configPath,
			workspacePath: root,
			deps: {
				env: { HOME: root, PATH: "/bin" },
				executable: () => undefined,
				acquireLock: fakeLock,
				embedder: fakeEmbedder({}),
			},
		});
		expect(missing.datasources.find((entry) => entry.name === "bookmarks")).toEqual({
			name: "bookmarks",
			state: "skipped",
			reason: "native store is not present",
		});
	});

	it("matches discoverBookmarkFiles across browser filters, profile filters, empty directories, and file profilePath", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-setup-bookmarks-consistency-"));
		roots.push(root);
		const home = join(root, "home");
		const env = { HOME: home, PATH: "/bin" };
		const darwinRoots = resolveDefaultBrowserRoots("darwin", env);
		const chromeDefault = join(darwinRoots.chrome[0]!, "Default", "Bookmarks");
		mkdirSync(join(chromeDefault, ".."), { recursive: true });
		writeFileSync(chromeDefault, JSON.stringify({ version: 1, roots: {} }));

		const configPath = join(root, "config.json");
		const runWithBookmarksConnector = async (connector: Record<string, unknown>) => {
			writeFileSync(
				configPath,
				JSON.stringify({
					searchPaths: [join(root, "docs")],
					workspacePath: root,
					datasources: { bookmarks: { connector } },
				}),
			);
			const report = await runSetup({
				configPath,
				workspacePath: root,
				deps: {
					platform: "darwin",
					env,
					executable: () => undefined,
					acquireLock: fakeLock,
					embedder: fakeEmbedder({}),
				},
			});
			return report.datasources.find((entry) => entry.name === "bookmarks");
		};

		const arcOnly = await runWithBookmarksConnector({ browsers: ["arc"] });
		expect(discoverBookmarkFiles({ platform: "darwin", env, browsers: ["arc"] }).files).toEqual([]);
		expect(arcOnly).toEqual({ name: "bookmarks", state: "skipped", reason: "native store is not present" });

		const chromeOnly = await runWithBookmarksConnector({ browsers: ["chrome"] });
		expect(discoverBookmarkFiles({ platform: "darwin", env, browsers: ["chrome"] }).files).toHaveLength(1);
		expect(chromeOnly).toEqual({ name: "bookmarks", state: "configured" });

		const emptyDir = join(root, "empty-profile-dir");
		mkdirSync(emptyDir, { recursive: true });
		const emptyProfileResult = await runWithBookmarksConnector({ profilePath: emptyDir });
		expect(discoverBookmarkFiles({ profilePath: emptyDir }).files).toEqual([]);
		expect(emptyProfileResult).toEqual({
			name: "bookmarks",
			state: "skipped",
			reason: "native store is not present",
		});

		const missingProfile = await runWithBookmarksConnector({ profilePath: join(root, "no-such-dir") });
		expect(discoverBookmarkFiles({ profilePath: join(root, "no-such-dir") }).files).toEqual([]);
		expect(missingProfile).toEqual({
			name: "bookmarks",
			state: "skipped",
			reason: "native store is not present",
		});

		const customRoot = join(root, "CustomRoot");
		const customProfile2File = join(customRoot, "Profile 2", "Bookmarks");
		mkdirSync(join(customProfile2File, ".."), { recursive: true });
		writeFileSync(customProfile2File, JSON.stringify({ version: 1, roots: {} }));

		const directFileResult = await runWithBookmarksConnector({ profilePath: customProfile2File });
		expect(discoverBookmarkFiles({ profilePath: customProfile2File }).files).toHaveLength(1);
		expect(directFileResult).toEqual({ name: "bookmarks", state: "configured" });

		const nonMatchingProfileFilter = await runWithBookmarksConnector({
			profilePath: customRoot,
			profiles: ["Default"],
		});
		expect(discoverBookmarkFiles({ profilePath: customRoot, profiles: ["Default"] }).files).toEqual([]);
		expect(nonMatchingProfileFilter).toEqual({
			name: "bookmarks",
			state: "skipped",
			reason: "native store is not present",
		});

		const matchingProfileFilter = await runWithBookmarksConnector({
			profilePath: customRoot,
			profiles: ["Profile 2"],
		});
		expect(discoverBookmarkFiles({ profilePath: customRoot, profiles: ["Profile 2"] }).files).toHaveLength(1);
		expect(matchingProfileFilter).toEqual({ name: "bookmarks", state: "configured" });

		const defaultNonMatchingProfile = await runWithBookmarksConnector({
			browsers: ["chrome"],
			profiles: ["Profile 9"],
		});
		expect(
			discoverBookmarkFiles({ platform: "darwin", env, browsers: ["chrome"], profiles: ["Profile 9"] }).files,
		).toEqual([]);
		expect(defaultNonMatchingProfile).toEqual({
			name: "bookmarks",
			state: "skipped",
			reason: "native store is not present",
		});

		const unknownBrowser = await runWithBookmarksConnector({ browsers: ["firefox"] });
		expect(unknownBrowser).toEqual({
			name: "bookmarks",
			state: "skipped",
			reason: "native store is not present",
		});
	});
});
