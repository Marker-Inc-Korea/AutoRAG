import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DiscrawlClient, DiscrawlSkill } from "../../src/datasource/skills/discrawl/index.ts";

const workspace = mkdtempSync(join(tmpdir(), "discrawl-live-qa-"));
const client = new DiscrawlClient({
	root: workspace,
	timeoutMs: 600_000,
	...(process.env.DISCRAWL_GUILD_ID !== undefined ? { guildId: process.env.DISCRAWL_GUILD_ID } : {}),
});

const doctor = await client.doctor();
if (!doctor.ok) {
	console.error(`discrawl doctor failed: ${doctor.reason}`);
	console.error("Is the discrawl binary installed? brew install openclaw/tap/discrawl");
	process.exit(1);
}
console.log(
	`doctor: db=${doctor.data.databaseOk} fts=${doctor.data.ftsOk} embeddings=${doctor.data.embeddingsOk}` +
	(doctor.data.embeddingModel !== undefined ? ` model=${doctor.data.embeddingModel}` : ""),
);

const skill = new DiscrawlSkill({
	client,
	instanceId: "live",
	...(doctor.data.embeddingModel !== undefined ? { embeddingModel: doctor.data.embeddingModel } : {}),
});

console.log("\nIndexing (discrawl wiretap into the native archive)...");
const indexed = await skill.index();
if (!indexed.ok) {
	console.error(`index failed: ${indexed.code} ${indexed.message}`);
	process.exit(1);
}
console.log(`indexed: ${indexed.chunkCount} message(s) synced`);
for (const diagnostic of indexed.diagnostics) {
	console.log(`  [${diagnostic.severity}] ${diagnostic.code}: ${diagnostic.message}`);
}

const status = await client.status();
if (status.ok) {
	console.log(`archive: ${status.data.messages} messages / ${status.data.channels} channels / ${status.data.guilds} guilds`);
}

const queries = process.argv.slice(2);
const effectiveQueries = queries.length > 0 ? queries : ["meeting schedule", "deploy failed"];

for (const method of skill.retrievalMethods()) {
	const name = method.describe().name;
	for (const query of effectiveQueries) {
		const results = await method.retrieve(query, { topK: 3 });
		console.log(`\n[${name}] "${query}" -> ${results.length} hit(s)`);
		for (const [index, result] of results.entries()) {
			const channel = result.metadata?.channelName ?? "?";
			const author = result.metadata?.authorName ?? "?";
			const line = result.content.replace(/\s+/gu, " ").slice(0, 100);
			console.log(`  ${index + 1}. #${channel} <${author}> ${line}`);
			console.log(`     source=${result.source} score=${result.score.toFixed(4)}`);
		}
	}
}

console.log("\nIncremental check: re-running index should sync 0 new messages.");
const second = await skill.index();
console.log(second.ok ? `  second pass: ${second.chunkCount} new message(s)` : `  second pass failed: ${second.message}`);
