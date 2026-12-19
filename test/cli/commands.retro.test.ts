import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { githubHostname, type RetroDeps, runRetro } from "../../src/cli/commands/retro.ts";
import type { CommandContext } from "../../src/cli/commands/types.ts";
import { type CliConfig, normalizePublishConfig } from "../../src/cli/config.ts";
import { parseArgs } from "../../src/cli/index.ts";
import type { RetrievalOptions } from "../../src/retrieval/types.ts";
import {
	DEFAULT_RETRO_LIFE_PROBES,
	DEFAULT_RETRO_PROBES,
	type GitHubPublishRequest,
	type GitHubTarget,
} from "../../src/retro/index.ts";

let root: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-retro-"));
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

const local = (year: number, month: number, day: number) => new Date(year, month - 1, day).getTime();

function context(
	flags: CommandContext["flags"],
	repeatedFlags?: CommandContext["repeatedFlags"],
): { ctx: CommandContext; stdout: string[]; stderr: string[] } {
	const stdout: string[] = [];
	const stderr: string[] = [];
	return {
		stdout,
		stderr,
		ctx: {
			positionals: [],
			flags,
			...(repeatedFlags === undefined ? {} : { repeatedFlags }),
			json: flags.json === true,
			debug: false,
			cwd: root,
			stdout: (line) => stdout.push(line),
			stderr: (line) => stderr.push(line),
		},
	};
}

function deps(overrides: Partial<RetroDeps> & { queries?: string[]; completerCalls?: string[] } = {}): RetroDeps {
	return {
		openSource: () => ({
			config: { workspacePath: root } as CliConfig,
			retrieve: async (query: string, options: RetrievalOptions) => {
				overrides.queries?.push(query);
				const inWindow =
					local(2026, 1, 10) >= (options.since ?? 0) && local(2026, 1, 10) < (options.until ?? Infinity);
				return {
					results: inWindow
						? [
								{
									id: "c1",
									content: "kickoff notes",
									source: "/docs/kickoff.md",
									score: 1,
									metadata: { method: "minsync", sourceMtimeMs: local(2026, 1, 10) },
								},
							]
						: [],
					diagnostics: [],
					unsearched: [],
				};
			},
		}),
		isIndexReady: () => true,
		gitKeywords: async () => [],
		createCompleter: async () => async (prompt: string) => {
			overrides.completerCalls?.push(prompt);
			return '{"highlights":[{"text":"Kickoff","evidence":["e1"]}]}';
		},
		...overrides,
	};
}

describe("autorag retro argument parsing", () => {
	it("accepts --last and --output-dir", () => {
		const parsed = parseArgs(["retro", "--last", "week", "--output-dir", "out"]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.flags.last).toBe("week");
		expect(parsed.flags["output-dir"]).toBe("out");
	});

	it("accepts --by, --evidence-only and repeated --query", () => {
		const parsed = parseArgs(["retro", "--by", "week", "--evidence-only", "--query", "a", "--query", "b"]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.positionals).toEqual(["retro"]);
		expect(parsed.flags.by).toBe("week");
		expect(parsed.flags["evidence-only"]).toBe(true);
		expect(parsed.repeatedFlags?.query).toEqual(["a", "b"]);
	});
});

describe("runRetro", () => {
	it("exits 2 when --since or --until is missing", async () => {
		const { ctx } = context({ since: "2026-01-01" });
		expect(await runRetro(ctx, deps())).toBe(2);
	});

	it("exits 2 for an invalid --by value", async () => {
		const { ctx } = context({ since: "2026-01-01", until: "2026-03-01", by: "year" });
		expect(await runRetro(ctx, deps())).toBe(2);
	});

	it("resolves --today and --last day to single days and rejects --today with a range", async () => {
		const now = () => local(2026, 1, 10) + 18 * 3_600_000;
		const today = context({ today: true, json: true, "evidence-only": true });
		expect(await runRetro(today.ctx, { ...deps(), now })).toBe(0);
		const report = JSON.parse(today.stdout.join("\n"));
		expect([report.since, report.until, report.granularity]).toEqual(["2026-01-10", "2026-01-11", "day"]);

		const yesterday = context({ last: "day", json: true, "evidence-only": true });
		expect(await runRetro(yesterday.ctx, { ...deps(), now })).toBe(0);
		expect(JSON.parse(yesterday.stdout.join("\n")).since).toBe("2026-01-09");

		expect(await runRetro(context({ today: true, since: "2026-01-01" }).ctx, { ...deps(), now })).toBe(2);
		expect(await runRetro(context({ today: true, last: "week" }).ctx, { ...deps(), now })).toBe(2);
	});

	it("exits 2 when the index has not been refreshed", async () => {
		const { ctx } = context({ since: "2026-01-01", until: "2026-03-01" });
		expect(await runRetro(ctx, deps({ isIndexReady: () => false }))).toBe(2);
	});

	it("defaults to the work probes for day and month periods", async () => {
		const now = () => local(2026, 1, 10) + 18 * 3_600_000;
		const daily: string[] = [];
		expect(
			await runRetro(context({ last: "day", "evidence-only": true }).ctx, {
				...deps({ queries: daily }),
				now,
				gitKeywords: async () => [],
			}),
		).toBe(0);
		expect(daily).toEqual([...DEFAULT_RETRO_PROBES]);

		const monthly: string[] = [];
		expect(
			await runRetro(context({ since: "2026-01-01", until: "2026-02-01", "evidence-only": true }).ctx, {
				...deps({ queries: monthly }),
				now,
			}),
		).toBe(0);
		expect(monthly).toEqual([...DEFAULT_RETRO_PROBES]);
	});

	it("adds extra queries and Git keywords to the work probes, and --topics life opts into life probes", async () => {
		const run = async (flags: CommandContext["flags"], repeatedFlags?: CommandContext["repeatedFlags"]) => {
			const queries: string[] = [];
			const gitCalls: number[] = [];
			const code = await runRetro(
				context({ since: "2026-01-01", until: "2026-02-01", "evidence-only": true, ...flags }, repeatedFlags).ctx,
				{
					...deps({ queries }),
					gitKeywords: async () => {
						gitCalls.push(1);
						return ["asr", "audio", "transcript", "changelog"];
					},
				},
			);
			return { code, queries, gitCalls: gitCalls.length };
		};

		const work = await run({}, { "extra-query": ["견적서"] });
		expect(work.code).toBe(0);
		expect(work.queries).toEqual([...DEFAULT_RETRO_PROBES, "견적서", "asr audio transcript", "changelog"]);

		const life = await run({ topics: "life" });
		expect(life.queries).toEqual([...DEFAULT_RETRO_LIFE_PROBES]);
		expect(life.gitCalls).toBe(0);

		const noGit = await run({ "no-git-topics": true });
		expect(noGit.queries).toEqual([...DEFAULT_RETRO_PROBES]);
		expect(noGit.gitCalls).toBe(0);

		const explicit = await run({}, { query: ["kickoff"], "extra-query": ["견적서"] });
		expect(explicit.queries).toEqual(["kickoff"]);
		expect(explicit.gitCalls).toBe(0);

		expect((await run({ topics: "hobby" })).code).toBe(2);
	});

	it("uses the given probes and never calls the model with --evidence-only", async () => {
		const queries: string[] = [];
		const completerCalls: string[] = [];
		const { ctx, stdout } = context(
			{ since: "2026-01-01", until: "2026-03-01", "evidence-only": true, json: true },
			{ query: ["kickoff"] },
		);
		expect(await runRetro(ctx, deps({ queries, completerCalls }))).toBe(0);
		expect(queries).toEqual(["kickoff", "kickoff"]);
		expect(completerCalls).toEqual([]);
		const report = JSON.parse(stdout.join("\n"));
		expect(report.summarized).toBe(false);
		expect(report.periods.map((period: { label: string }) => period.label)).toEqual(["2026-01", "2026-02"]);
		expect(
			report.periods[0].evidence.map((item: { ref: string; source: string }) => [item.ref, item.source]),
		).toEqual([["e1", "/docs/kickoff.md"]]);
	});

	it("summarizes only periods with evidence and returns cited highlights", async () => {
		const completerCalls: string[] = [];
		const { ctx, stdout } = context({ since: "2026-01-01", until: "2026-03-01", json: true });
		expect(await runRetro(ctx, deps({ completerCalls }))).toBe(0);
		expect(completerCalls).toHaveLength(1);
		const report = JSON.parse(stdout.join("\n"));
		expect(report.summarized).toBe(true);
		expect(
			report.periods[0].highlights.map((entry: { text: string; citations: string[] }) => [
				entry.text,
				entry.citations,
			]),
		).toEqual([["Kickoff", ["e1"]]]);
		expect(report.periods[1].highlights).toEqual([]);
	});

	it("resolves the report language from --lang or the evidence", async () => {
		const auto = context({ since: "2026-01-01", until: "2026-02-01", json: true, "evidence-only": true });
		expect(await runRetro(auto.ctx, deps())).toBe(0);
		expect(JSON.parse(auto.stdout.join("\n")).language).toBe("en");

		const korean = context({
			since: "2026-01-01",
			until: "2026-02-01",
			json: true,
			"evidence-only": true,
			lang: "ko",
		});
		expect(await runRetro(korean.ctx, deps())).toBe(0);
		expect(JSON.parse(korean.stdout.join("\n")).language).toBe("ko");

		const invalid = context({ since: "2026-01-01", until: "2026-02-01", lang: "jp" });
		expect(await runRetro(invalid.ctx, deps())).toBe(2);
	});

	it("publishes to GitHub and asks about a missing folder only when interactive", async () => {
		const flags = { since: "2026-01-01", until: "2026-02-01", "evidence-only": true, publish: "github" };
		const requests: GitHubPublishRequest[] = [];
		const publishGitHub = async (request: GitHubPublishRequest) => {
			requests.push(request);
			return {
				repo: "me/notes",
				branch: "main",
				path: request.path,
				url: "https://github.com/me/notes",
				created: true,
				folderCreated: false,
				isPrivate: true,
			};
		};
		const preflights: GitHubTarget[] = [];
		const preflightGitHub = async (target: GitHubTarget) => {
			preflights.push(target);
			if (target.confirmCreateFolder !== undefined)
				await target.confirmCreateFolder(target.folder, "me/notes", "main");
			return { repo: "me/notes", branch: "main", isPrivate: true, folderState: "missing" as const };
		};
		const optedIn = (interactive: boolean) => {
			const base = deps();
			return {
				...base,
				env: { GITHUB_TOKEN: "t" },
				publishGitHub,
				preflightGitHub,
				isInteractive: () => interactive,
				openSource: (ctx: CommandContext) => {
					const opened = (base.openSource as NonNullable<RetroDeps["openSource"]>)(ctx);
					return {
						...opened,
						config: {
							...opened.config,
							publish: normalizePublishConfig({ github: { repo: "me/notes" } }, "publish"),
						},
					};
				},
			};
		};

		expect(await runRetro(context(flags).ctx, { ...deps(), env: { GITHUB_TOKEN: "t" }, publishGitHub })).toBe(2);
		expect(requests).toHaveLength(0);

		const questions: string[] = [];
		const interactive = context(flags);
		interactive.ctx.promptYesNo = async (question) => {
			questions.push(question);
			return true;
		};
		expect(await runRetro(interactive.ctx, optedIn(true))).toBe(0);
		expect(requests[0]?.path).toBe("회고/2026-01-01_january-retro.md");
		expect(requests[0]?.folder).toBe("회고");
		expect(requests[0]?.allowPublicRepo).toBe(false);
		expect(requests[0]?.content).not.toContain("/docs/kickoff.md");
		expect(requests[0]?.preflight).toMatchObject({ branch: "main", folderState: "missing" });
		expect(questions).toHaveLength(2);

		const headless = context(flags);
		headless.ctx.promptYesNo = async () => true;
		expect(await runRetro(headless.ctx, optedIn(false))).toBe(2);
		expect(requests).toHaveLength(1);

		const unattended = context({ ...flags, yes: true });
		expect(await runRetro(unattended.ctx, optedIn(false))).toBe(0);
		expect(preflights[1]?.confirmCreateFolder).toBeUndefined();

		const allowed = optedIn(false);
		const allowPublicDeps = {
			...allowed,
			openSource: (ctx: CommandContext) => {
				const opened = allowed.openSource(ctx);
				return {
					...opened,
					config: {
						...opened.config,
						publish: normalizePublishConfig({ github: { repo: "me/notes", allowPublicRepo: true } }, "publish"),
					},
				};
			},
		};
		expect(await runRetro(context({ ...flags, yes: true }).ctx, allowPublicDeps)).toBe(0);
		expect(preflights.at(-1)?.allowPublicRepo).toBe(true);

		const completerCalls: string[] = [];
		const rejected = {
			...optedIn(true),
			...deps({ completerCalls }),
			env: { GITHUB_TOKEN: "t" },
			preflightGitHub: async () => {
				throw new Error("GitHub GET returned HTTP 401");
			},
		};
		const { "evidence-only": _evidenceOnly, ...summarizing } = flags;
		expect(
			await runRetro(context({ ...summarizing, yes: true }).ctx, {
				...rejected,
				openSource: optedIn(true).openSource,
			}),
		).toBe(1);
		expect(completerCalls).toHaveLength(0);
	});

	it("falls back to the gh login token only when GITHUB_TOKEN is unset", async () => {
		const flags = { since: "2026-01-01", until: "2026-02-01", "evidence-only": true, publish: "github", yes: true };
		const targets: GitHubTarget[] = [];
		const hosts: string[] = [];
		const make = (env: NodeJS.ProcessEnv, ghToken: string | undefined) => {
			const base = deps();
			return {
				...base,
				env,
				isInteractive: () => false,
				ghAuthToken: (hostname: string) => {
					hosts.push(hostname);
					return ghToken;
				},
				preflightGitHub: async (target: GitHubTarget) => {
					targets.push(target);
					return { repo: "me/notes", branch: "main", isPrivate: true, folderState: "exists" as const };
				},
				publishGitHub: async (request: GitHubPublishRequest) => ({
					repo: "me/notes",
					branch: "main",
					path: request.path,
					url: "https://github.com/me/notes",
					created: true,
					folderCreated: false,
					isPrivate: true,
				}),
				openSource: (ctx: CommandContext) => {
					const opened = (base.openSource as NonNullable<RetroDeps["openSource"]>)(ctx);
					return {
						...opened,
						config: {
							...opened.config,
							publish: normalizePublishConfig({ github: { repo: "me/notes" } }, "publish"),
						},
					};
				},
			};
		};

		expect(await runRetro(context(flags).ctx, make({ GITHUB_TOKEN: "env-token" }, "gh-token"))).toBe(0);
		expect(targets.at(-1)?.token).toBe("env-token");
		expect(hosts).toHaveLength(0);

		expect(await runRetro(context(flags).ctx, make({}, "gh-token"))).toBe(0);
		expect(targets.at(-1)?.token).toBe("gh-token");
		expect(hosts).toEqual(["github.com"]);

		expect(await runRetro(context(flags).ctx, make({ GITHUB_TOKEN: " " }, undefined))).toBe(1);
		expect(targets).toHaveLength(2);
		expect(githubHostname("https://ghe.example.com/api/v3")).toBe("ghe.example.com");
	});

	it("reports a missing model credential before checking GitHub", async () => {
		const preflights: GitHubTarget[] = [];
		const base = deps();
		const result = await runRetro(
			context({ since: "2026-01-01", until: "2026-02-01", publish: "github", yes: true }).ctx,
			{
				...base,
				env: { GITHUB_TOKEN: "t" },
				createCompleter: async () => {
					throw new Error("no credential");
				},
				preflightGitHub: async (target: GitHubTarget) => {
					preflights.push(target);
					return { repo: "me/notes", branch: "main", isPrivate: true, folderState: "exists" as const };
				},
				openSource: (ctx: CommandContext) => {
					const opened = (base.openSource as NonNullable<RetroDeps["openSource"]>)(ctx);
					return {
						...opened,
						config: {
							...opened.config,
							publish: normalizePublishConfig({ github: { repo: "me/notes" } }, "publish"),
						},
					};
				},
			},
		);
		expect(result).toBe(1);
		expect(preflights).toHaveLength(0);
	});

	it("picks or creates a private repository when none is configured, and saves it to the config", async () => {
		const configPath = join(root, "config.json");
		const api = "https://api.github.com";
		const listUrl = `${api}/user/repos?visibility=private&affiliation=owner&sort=pushed&per_page=100`;
		const run = async (privateRepos: string[], answers: { select?: string; input?: string }, yes = false) => {
			writeFileSync(configPath, JSON.stringify({ searchPaths: ["/docs"] }), "utf8");
			const requests: GitHubPublishRequest[] = [];
			const githubCalls: string[] = [];
			const base = deps();
			const githubFetch = async (url: string, init: RequestInit) => {
				githubCalls.push(`${init.method ?? "GET"} ${url}`);
				if (url === `${api}/user`) return new Response(JSON.stringify({ login: "me" }), { status: 200 });
				if (url === listUrl) {
					return new Response(JSON.stringify(privateRepos.map((full_name) => ({ full_name, private: true }))), {
						status: 200,
					});
				}
				if (url === `${api}/user/repos` && init.method === "POST") {
					return new Response(JSON.stringify({ full_name: "me/retro", private: true }), { status: 201 });
				}
				return new Response("not found", { status: 404 });
			};
			const { ctx } = context({
				since: "2026-01-01",
				until: "2026-02-01",
				"evidence-only": true,
				publish: "github",
				...(yes ? { yes: true } : {}),
			});
			if (!yes) {
				ctx.promptYesNo = async () => true;
				ctx.promptSelect = async () => answers.select;
				ctx.promptText = async () => answers.input;
			}
			const code = await runRetro(ctx, {
				...base,
				env: { GITHUB_TOKEN: "t" },
				isInteractive: () => !yes,
				githubFetch,
				openSource: (opened) => ({
					...(base.openSource as NonNullable<RetroDeps["openSource"]>)(opened),
					config: { workspacePath: root, configPath } as CliConfig,
				}),
				preflightGitHub: async (target: GitHubTarget) => ({
					repo: `${target.repo.owner}/${target.repo.name}`,
					branch: "main",
					isPrivate: true,
					folderState: "exists" as const,
				}),
				publishGitHub: async (request: GitHubPublishRequest) => {
					requests.push(request);
					return {
						repo: `${request.repo.owner}/${request.repo.name}`,
						branch: "main",
						path: request.path,
						url: "https://github.com/me",
						created: true,
						folderCreated: false,
						isPrivate: true,
					};
				},
			});
			return { code, requests, githubCalls, saved: JSON.parse(readFileSync(configPath, "utf8")) };
		};

		const picked = await run(["me/work-log"], { select: "me/work-log" });
		expect(picked.code).toBe(0);
		expect(picked.requests[0]?.repo).toEqual({ owner: "me", name: "work-log" });
		expect(picked.saved).toEqual({ searchPaths: ["/docs"], publish: { github: { repo: "me/work-log" } } });
		expect(picked.githubCalls.some((call) => call.startsWith("POST"))).toBe(false);

		const created = await run([], { input: "retro" });
		expect(created.code).toBe(0);
		expect(created.githubCalls).toContain(`POST ${api}/user/repos`);
		expect(created.requests[0]?.repo).toEqual({ owner: "me", name: "retro" });
		expect(created.saved.publish).toEqual({ github: { repo: "me/retro" } });

		const cancelled = await run(["me/work-log"], {});
		expect(cancelled.code).toBe(2);
		expect(cancelled.requests).toHaveLength(0);

		const unattended = await run([], {}, true);
		expect(unattended.code).toBe(2);
		expect(unattended.githubCalls).toHaveLength(0);
	});

	it("publishes a reviewed file as written, and the risk check blocks unattended commits", async () => {
		const requests: GitHubPublishRequest[] = [];
		const base = deps();
		const publishing = {
			...base,
			env: { GITHUB_TOKEN: "t" },
			isInteractive: () => true,
			preflightGitHub: async () => ({
				repo: "me/notes",
				branch: "main",
				isPrivate: true,
				folderState: "exists" as const,
			}),
			publishGitHub: async (request: GitHubPublishRequest) => {
				requests.push(request);
				return {
					repo: "me/notes",
					branch: "main",
					path: request.path,
					url: "https://github.com/me/notes",
					created: true,
					folderCreated: false,
					isPrivate: true,
				};
			},
			openSource: (ctx: CommandContext) => {
				const opened = (base.openSource as NonNullable<RetroDeps["openSource"]>)(ctx);
				return {
					...opened,
					config: {
						...opened.config,
						publish: normalizePublishConfig({ github: { repo: "me/notes" } }, "publish"),
					},
				};
			},
		};
		const clean = join(root, "reviewed.md");
		writeFileSync(clean, "# 11월 회고\n\n발표 자료를 마무리했다.\n", "utf8");
		const risky = join(root, "risky.md");
		writeFileSync(risky, "# 11월 회고\n\n- files/Downloads/resume.pdf.md\n- 010-1234-5678\n", "utf8");

		expect(await runRetro(context({ publish: "github", "publish-file": risky, yes: true }).ctx, publishing)).toBe(1);
		expect(requests).toHaveLength(0);

		const declined = context({ publish: "github", "publish-file": risky });
		const questions: string[] = [];
		declined.ctx.promptYesNo = async (question) => {
			questions.push(question);
			return false;
		};
		expect(await runRetro(declined.ctx, publishing)).toBe(0);
		expect(questions).toHaveLength(1);
		expect(requests).toHaveLength(0);

		const approved = context({ publish: "github", "publish-file": clean });
		approved.ctx.promptYesNo = async () => true;
		expect(await runRetro(approved.ctx, publishing)).toBe(0);
		expect(requests[0]?.path).toBe("회고/reviewed.md");
		expect(requests[0]?.content).toBe(readFileSync(clean, "utf8"));
		expect(requests[0]?.message).toBe("retro: 11월 회고");

		expect(await runRetro(context({ "publish-file": clean }).ctx, publishing)).toBe(2);
		expect(
			await runRetro(context({ publish: "github", "publish-file": join(root, "missing.md") }).ctx, publishing),
		).toBe(2);
	});

	it("accepts only github as a publish target and --public only with --publish", async () => {
		const base = { since: "2026-01-01", until: "2026-02-01", "evidence-only": true };
		expect(await runRetro(context({ ...base, publish: "velog" }).ctx, deps())).toBe(2);
		expect(await runRetro(context({ ...base, public: true }).ctx, deps())).toBe(2);
	});

	it("exits 1 with the model error when summarizing fails", async () => {
		const { ctx, stderr } = context({ since: "2026-01-01", until: "2026-02-01" });
		const failing = deps({
			createCompleter: async () => async () => {
				throw new Error("OpenAI API error (401)");
			},
		});
		expect(await runRetro(ctx, failing)).toBe(1);
		expect(stderr.join("\n")).toContain("OpenAI API error (401)");
	});

	it("writes --output and refuses to overwrite it without --force", async () => {
		const output = join(root, "out", "retro.md");
		const first = context({ since: "2026-01-01", until: "2026-02-01", output });
		expect(await runRetro(first.ctx, deps())).toBe(0);
		expect(existsSync(output)).toBe(true);

		writeFileSync(output, "keep", "utf8");
		const second = context({ since: "2026-01-01", until: "2026-02-01", output });
		expect(await runRetro(second.ctx, deps())).toBe(2);
		expect(readFileSync(output, "utf8")).toBe("keep");

		const forced = context({ since: "2026-01-01", until: "2026-02-01", output, force: true });
		expect(await runRetro(forced.ctx, deps())).toBe(0);
		expect(readFileSync(output, "utf8")).not.toBe("keep");
	});

	it("--last week searches the last completed week as one period", async () => {
		const windows: [number | undefined, number | undefined][] = [];
		const base = deps();
		const { ctx, stdout } = context({ last: "week", "evidence-only": true, json: true }, { query: ["kickoff"] });
		const code = await runRetro(ctx, {
			...base,
			now: () => local(2026, 1, 14),
			openSource: (c) => {
				const source = (base.openSource as NonNullable<RetroDeps["openSource"]>)(c);
				return {
					...source,
					retrieve: (query, options) => {
						windows.push([options.since, options.until]);
						return source.retrieve(query, options);
					},
				};
			},
		});
		expect(code).toBe(0);
		expect(windows).toEqual([[local(2026, 1, 5), local(2026, 1, 12)]]);
		const report = JSON.parse(stdout.join("\n"));
		expect(report.granularity).toBe("week");
		expect(report.periods[0].evidence.map((item: { ref: string }) => item.ref)).toEqual(["e1"]);
	});

	it("rejects --last combined with --since", async () => {
		const { ctx } = context({ last: "week", since: "2026-01-01" });
		expect(await runRetro(ctx, deps())).toBe(2);
	});

	it("rejects an invalid --last value", async () => {
		const { ctx } = context({ last: "year" });
		expect(await runRetro(ctx, deps())).toBe(2);
	});

	it("rejects --output together with --output-dir", async () => {
		const { ctx } = context({ last: "week", output: "a.md", "output-dir": "out" });
		expect(await runRetro(ctx, deps({ now: () => local(2026, 1, 14) }))).toBe(2);
	});

	it("--output-dir names the file by range and skips without searching when it exists", async () => {
		const outDir = join(root, "retros");
		const expected = join(outDir, "retro-2026-01-05_2026-01-12.md");
		const first = context({ last: "week", "output-dir": outDir });
		expect(await runRetro(first.ctx, deps({ now: () => local(2026, 1, 14) }))).toBe(0);
		expect(existsSync(expected)).toBe(true);

		writeFileSync(expected, "keep", "utf8");
		const queries: string[] = [];
		const second = context({ last: "week", "output-dir": outDir, json: true });
		expect(await runRetro(second.ctx, deps({ now: () => local(2026, 1, 14), queries }))).toBe(0);
		expect(queries).toEqual([]);
		expect(JSON.parse(second.stdout.join("\n"))).toMatchObject({ ok: true, skipped: true, output: expected });
		expect(readFileSync(expected, "utf8")).toBe("keep");
	});
});
