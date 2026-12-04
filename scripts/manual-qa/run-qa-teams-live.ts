#!/usr/bin/env node
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { buildDatasourceSkills } from "../../src/datasource/skills/factory.ts";
import type { TeamscrawlSkill } from "../../src/datasource/skills/teamscrawl/index.ts";

const workspace = mkdtempSync(join(tmpdir(), "autorag-qa-teams-"));
const binaryPath = process.env.TEAMSCRAWL_BIN ?? "teamscrawl";
const databasePath = process.env.TEAMSCRAWL_DB ?? join(workspace, "teamscrawl.db");
const leveldbPath = process.env.TEAMSCRAWL_LEVELDB;

try {
	const built = buildDatasourceSkills(
		{
			teams: {
				type: "teams",
				instanceId: "qa",
				connector: {
					binaryPath,
					databasePath,
					...(leveldbPath !== undefined ? { leveldbPath } : {}),
				},
			},
		},
		workspace,
	);
	const skill = built.skills[0] as TeamscrawlSkill | undefined;
	if (skill === undefined) {
		console.error("Failed to construct TeamscrawlSkill");
		process.exit(1);
	}
	try {
		const indexResult = await skill.index();
		console.log("index:", JSON.stringify(indexResult));
		if (!indexResult.ok) process.exit(1);
		const query = process.argv[2] ?? "budget";
		const hits = await skill.grep(query);
		console.log(`grep(${JSON.stringify(query)}):`, JSON.stringify(hits));
	} finally {
		skill.close();
	}
} finally {
	rmSync(workspace, { recursive: true, force: true });
}
