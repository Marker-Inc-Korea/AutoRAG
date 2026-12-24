import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { defaultAppleNotesDatabasePath } from "../../src/datasource/skills/apple-notes/index.ts";
import { buildDatasourceSkills } from "../../src/datasource/skills/factory.ts";
import { createEmbedderFromConfig, releaseEmbedders } from "../../src/embedding/index.ts";

const query = process.argv[2];
if (query === undefined) {
	console.error('usage: bun scripts/manual-qa/run-qa-apple-notes-live.ts "<words from one of your notes>"');
	process.exit(2);
}

const tmpRoot = mkdtempSync(join(tmpdir(), "autorag-apple-notes-live-qa-"));
const docsDir = join(tmpRoot, "docs");
mkdirSync(docsDir, { recursive: true });
writeFileSync(join(docsDir, "readme.txt"), "placeholder");

let failures = 0;
function check(name: string, pass: boolean, note?: string): void {
	if (!pass) failures += 1;
	console.log(`${pass ? "PASS" : "FAIL"}  ${name}${note ? ` — ${note}` : ""}`);
}

function liveDatabaseDigests(): string[] {
	const databasePath = defaultAppleNotesDatabasePath();
	return [databasePath, `${databasePath}-wal`, `${databasePath}-shm`].map((path) =>
		existsSync(path) ? createHash("sha256").update(readFileSync(path)).digest("hex") : "absent",
	);
}

try {
	const embedder = createEmbedderFromConfig({});
	const { skills, unknown } = buildDatasourceSkills({ "apple-notes": {} }, tmpRoot, { embedder });
	check("factory builds apple-notes skill", skills.length === 1 && unknown.length === 0);
	const skill = skills[0];
	if (skill === undefined) throw new Error("apple-notes skill was not built (macOS only)");

	const agent = new AutoRAGAgent({
		searchPaths: [docsDir],
		workspacePath: tmpRoot,
		minSync: { autoInstall: false },
		datasourceSkills: skills,
	});

	const before = liveDatabaseDigests();
	const started = Date.now();
	const refresh1 = await agent.refresh(true, { methods: ["datasources"] });
	const first = refresh1.datasources?.find((result) => result.skill === "apple-notes");
	check("live index: apple-notes ok", first?.ok === true, `${Date.now() - started} ms`);
	const firstChunks = first?.ok === true ? first.chunkCount : 0;
	check("live index: chunks indexed", firstChunks > 0, `${firstChunks} chunk(s)`);
	for (const diagnostic of first?.diagnostics ?? []) {
		console.log(`  diagnostic[${diagnostic.severity}] ${diagnostic.code}: ${diagnostic.message}`);
	}
	check(
		"semantic sidecar synced (no semantic-unavailable diagnostic)",
		(first?.diagnostics ?? []).every((diagnostic) => !diagnostic.message.includes("semantic-unavailable")),
	);

	const refresh2 = await agent.refresh(true, { methods: ["datasources"] });
	check("live Notes database files unchanged by both refreshes", liveDatabaseDigests().join() === before.join());
	const second = refresh2.datasources?.find((result) => result.skill === "apple-notes");
	const secondChunks = second?.ok === true ? second.chunkCount : -1;
	check(
		"incremental re-index: no-op keeps chunk count",
		second?.ok === true && secondChunks === firstChunks,
		`${firstChunks} -> ${secondChunks}`,
	);

	for (const name of ["apple-notes-lexical", "apple-notes-semantic"]) {
		const method = skill.retrievalMethods().find((candidate) => candidate.describe().name === name);
		check(`${name} registered`, method !== undefined);
		if (method === undefined) continue;
		const hits = await method.retrieve(query, { topK: 5, scope: "/apple-notes/**" });
		check(
			`${name}: hits with opaque, fragment-free sources`,
			hits.length > 0 && hits.every((hit) => hit.source.startsWith("/apple-notes/") && !hit.source.includes("#")),
			hits[0] ? `${hits.length} hit(s), top ${hits[0].source} score=${hits[0].score.toFixed(3)}` : "no hits",
		);
	}

	console.log(failures === 0 ? "\nLIVE QA PASSED" : `\nLIVE QA: ${failures} failure(s)`);
	if (failures > 0) process.exitCode = 1;
} finally {
	await releaseEmbedders().catch(() => {});
	rmSync(tmpRoot, { recursive: true, force: true });
}
