import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync, realpathSync, statSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import type { ExactDuplicateRecord } from "../dupey/byte-exact.ts";
import { writeFileAtomic } from "../mirror/atomic-write.ts";
import type { ParsedMirrorEntry, ParsedMirrorIndex } from "../mirror/index-store.ts";
import { reviewForm } from "./review.ts";

interface Pair {
	template: string;
	submission: string;
}
type Review = ReturnType<typeof reviewForm>;
interface Report extends Pair {
	version: number;
	versions: string[];
	mirrorIdentity: string[];
	result?: Review;
	problem?: string;
}
const formVersion = 2;
const directory = (root: string) => join(root, ".autorag", "forms");
const pathKey = (path: string) => (process.platform === "win32" ? resolve(path).toLowerCase() : resolve(path));
const keyFor = (path: string) => createHash("sha256").update(pathKey(path)).digest("hex");
const json = (path: string) => JSON.parse(readFileSync(path, "utf8"));
function sourceVersion(path: string) {
	const stat = statSync(path, { bigint: true });
	return `${stat.size}:${stat.mtimeNs}`;
}

export function registerForm(root: string, templatePath: string, submissionPath: string) {
	const template = realpathSync(templatePath),
		submission = realpathSync(submissionPath);
	if (pathKey(template) === pathKey(submission)) throw new Error("Template and submission must be different files.");
	for (const path of [template, submission]) {
		if (!statSync(path).isFile() || ![".md", ".markdown"].includes(extname(path).toLowerCase()))
			throw new Error(`Expected a Markdown file: ${path}`);
	}
	const pair = { template, submission };
	writeFileAtomic(join(directory(root), `${keyFor(submission)}.pair.json`), JSON.stringify(pair));
	return pair;
}

function resultPath(root: string, submission: string) {
	return join(directory(root), `${keyFor(submission)}.result.json`);
}
function readSaved(root: string, submission: string): Report | undefined {
	const path = resultPath(root, submission);
	return existsSync(path) ? json(path) : undefined;
}

export function checkForm(root: string, submissionPath: string): Review & Pair {
	const submission = realpathSync(submissionPath);
	const pair: Pair = json(join(directory(root), `${keyFor(submission)}.pair.json`));
	const saved = readSaved(root, submission);
	if (
		!saved ||
		saved.version !== formVersion ||
		pair.template !== saved.template ||
		pair.submission !== saved.submission
	)
		throw new Error("Run refresh after registering this form.");
	if (saved.problem || !saved.result) throw new Error(saved.problem ?? "Form review unavailable.");
	if ([pair.template, pair.submission].some((p, i) => sourceVersion(p) !== saved.versions[i]))
		throw new Error("Form changed since the last refresh. Run refresh again.");
	return { ...pair, ...saved.result };
}

export function refreshForms(
	root: string,
	getIndex: () => ParsedMirrorIndex,
	duplicates: readonly ExactDuplicateRecord[] = [],
): string[] {
	const dir = directory(root);
	if (!existsSync(dir)) return [];
	const registrations = readdirSync(dir).filter((p) => p.endsWith(".pair.json"));
	if (!registrations.length) return [];
	const index = getIndex();
	const skipped = new Map(Object.values(index.skipped ?? {}).map((entry) => [pathKey(entry.sourcePath), entry]));
	const copies = new Map(
		duplicates
			.filter((record) => record.byteHash)
			.map((record) => [pathKey(record.duplicatePath), record.keeperPath]),
	);
	const sources = new Map(Object.values(index.entries).map((entry) => [pathKey(entry.sourcePath), entry]));
	const problems: string[] = [];
	for (const file of registrations) {
		const pair: Pair = json(join(dir, file));
		const paths = [pair.template, pair.submission];
		const entries: ParsedMirrorEntry[] = [];
		const versions: string[] = [];
		const mirrorIdentity: string[] = [];
		let result: Review | undefined;
		let problem: string | undefined;
		try {
			for (const path of paths) {
				const key = pathKey(path);
				const stamp = sourceVersion(path);
				let entry = sources.get(key);
				if (!entry && skipped.get(key)?.reason === "duplicate-excluded") {
					const keeper = copies.get(key);
					const omission = skipped.get(key);
					const info = statSync(path, { bigint: true });
					if (
						keeper &&
						omission &&
						omission.sourceMtimeNs === Number(info.mtimeNs) &&
						omission.sourceSizeBytes === Number(info.size) &&
						[".md", ".markdown"].includes(extname(keeper).toLowerCase())
					)
						entry = sources.get(pathKey(keeper));
				}
				if (!entry || entry.sourceVersion !== sourceVersion(entry.sourcePath))
					throw new Error(`No current Markdown mirror for ${path}`);
				versions.push(stamp);
				mirrorIdentity.push(JSON.stringify([entry.virtualPath, entry.updatedAt, entry.parserFingerprint]));
				entries.push(entry);
			}
			const saved = readSaved(root, pair.submission);
			if (
				saved?.result &&
				saved.version === formVersion &&
				saved.template === pair.template &&
				versions.every((v, i) => v === saved.versions[i] && mirrorIdentity[i] === saved.mirrorIdentity[i])
			)
				continue;
			result = reviewForm(readFileSync(entries[0].outputPath, "utf8"), readFileSync(entries[1].outputPath, "utf8"));
		} catch (error) {
			problem = error instanceof Error ? error.message : String(error);
			problems.push(problem);
		}
		const report: Report = { ...pair, version: formVersion, versions, mirrorIdentity, result, problem };
		writeFileAtomic(resultPath(root, pair.submission), JSON.stringify(report));
	}
	return problems;
}
