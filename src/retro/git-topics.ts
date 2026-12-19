import { execFile } from "node:child_process";
import { existsSync, readdirSync } from "node:fs";
import { basename, extname, join } from "node:path";

export const RETRO_GIT_SCAN_DEPTH = 3;
export const RETRO_GIT_MAX_REPOS = 30;
export const RETRO_GIT_TIMEOUT_MS = 5_000;
export const RETRO_GIT_KEYWORDS = 6;
export const RETRO_GIT_KEYWORDS_PER_PROBE = 3;

const SKIPPED_DIRS = new Set(["node_modules", "Library", "Applications"]);

const STOPWORDS = new Set([
	"a",
	"an",
	"and",
	"are",
	"as",
	"at",
	"be",
	"by",
	"for",
	"from",
	"in",
	"into",
	"is",
	"it",
	"of",
	"on",
	"or",
	"the",
	"to",
	"up",
	"with",
	"when",
	"not",
	"only",
	"add",
	"adds",
	"added",
	"fix",
	"fixes",
	"fixed",
	"feat",
	"refactor",
	"chore",
	"docs",
	"doc",
	"test",
	"tests",
	"style",
	"perf",
	"ci",
	"build",
	"update",
	"updates",
	"remove",
	"use",
	"make",
	"merge",
	"branch",
	"main",
	"wip",
	"src",
	"index",
	"readme",
	"md",
	"ts",
	"js",
	"tsx",
	"json",
	"py",
	"수정",
	"추가",
	"삭제",
	"변경",
	"및",
	"반영",
]);

export type GitRunner = (cwd: string, args: readonly string[]) => Promise<string>;

export const defaultGitRunner: GitRunner = (cwd, args) =>
	new Promise((resolve) => {
		execFile(
			"git",
			[...args],
			{ cwd, timeout: RETRO_GIT_TIMEOUT_MS, maxBuffer: 4 * 1024 * 1024, encoding: "utf8" },
			(error, stdout) => resolve(error ? "" : stdout),
		);
	});

export function findGitRepos(
	roots: readonly string[],
	isExcluded: (path: string) => boolean,
	depth = RETRO_GIT_SCAN_DEPTH,
	max = RETRO_GIT_MAX_REPOS,
): string[] {
	const repos: string[] = [];
	let frontier = roots.filter((root) => !isExcluded(root));
	for (let level = 0; level <= depth && frontier.length > 0 && repos.length < max; level++) {
		const next: string[] = [];
		for (const dir of frontier) {
			if (repos.length >= max) break;
			if (existsSync(join(dir, ".git"))) {
				repos.push(dir);
				continue;
			}
			if (level === depth) continue;
			let entries: import("node:fs").Dirent[];
			try {
				entries = readdirSync(dir, { withFileTypes: true });
			} catch {
				continue;
			}
			for (const entry of entries) {
				if (!entry.isDirectory() || entry.name.startsWith(".") || SKIPPED_DIRS.has(entry.name)) continue;
				const child = join(dir, entry.name);
				if (!isExcluded(child)) next.push(child);
			}
		}
		frontier = next;
	}
	return repos;
}

export interface GitActivity {
	readonly subjects: string[];
	readonly files: string[];
}

export async function gitActivity(
	repos: readonly string[],
	since: number,
	until: number,
	run: GitRunner = defaultGitRunner,
): Promise<GitActivity> {
	const subjects: string[] = [];
	const files: string[] = [];
	for (const repo of repos) {
		const author = (await run(repo, ["config", "user.email"])).trim();
		if (author === "") continue;
		const log = await run(repo, [
			"log",
			"--all",
			"--no-merges",
			`--since=@${Math.floor(since / 1000)}`,
			`--until=@${Math.floor(until / 1000)}`,
			`--author=${author}`,
			"--format=%x1e%s",
			"--name-only",
		]);
		for (const commit of log.split("\u001e")) {
			const [subject, ...paths] = commit.split("\n").map((line) => line.trim());
			if (subject === undefined || subject === "") continue;
			subjects.push(subject);
			for (const path of paths) if (path !== "") files.push(path);
		}
	}
	return { subjects, files };
}

const CONVENTIONAL_PREFIX = /^\w+(?:\(([^)]*)\))?!?:\s*/u;

function wordsOf(text: string): string[] {
	return text
		.split(/[^\p{L}\p{N}]+/u)
		.map((word) => word.toLowerCase())
		.filter((word) => word.length >= 2 && !/^\d+$/u.test(word) && !STOPWORDS.has(word));
}

export function extractGitKeywords(activity: GitActivity, limit = RETRO_GIT_KEYWORDS): string[] {
	const counts = new Map<string, number>();
	const add = (word: string) => counts.set(word, (counts.get(word) ?? 0) + 1);
	for (const subject of activity.subjects)
		for (const word of wordsOf(subject.replace(CONVENTIONAL_PREFIX, "$1 "))) add(word);
	for (const path of activity.files) {
		const name = basename(path, extname(path)).replace(/([a-z])([A-Z])/gu, "$1 $2");
		for (const word of wordsOf(name)) add(word);
	}
	return [...counts.entries()]
		.sort((left, right) => right[1] - left[1])
		.slice(0, limit)
		.map(([word]) => word);
}

export function keywordProbes(keywords: readonly string[], perProbe = RETRO_GIT_KEYWORDS_PER_PROBE): string[] {
	const probes: string[] = [];
	for (let index = 0; index < keywords.length; index += perProbe) {
		probes.push(keywords.slice(index, index + perProbe).join(" "));
	}
	return probes;
}
