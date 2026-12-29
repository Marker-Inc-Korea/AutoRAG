import { readdirSync } from "node:fs";
import { join, relative } from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

const root = fileURLToPath(new URL("..", import.meta.url));
const testRoot = join(root, "test");
const vitest = join(root, "node_modules", "vitest", "vitest.mjs");

function collectTestFiles(directory) {
	const files = [];
	for (const entry of readdirSync(directory, { withFileTypes: true })) {
		const path = join(directory, entry.name);
		if (entry.isDirectory()) files.push(...collectTestFiles(path));
		else if (entry.isFile() && entry.name.endsWith(".test.ts")) files.push(path);
	}
	return files;
}

function parseShard(value) {
	const [index, count] = value.split("/").map(Number);
	if (!Number.isInteger(index) || !Number.isInteger(count) || index < 1 || index > count) {
		throw new Error(`Invalid --shard ${value}; expected <index>/<count>, such as 1/4`);
	}
	return { index, count };
}

const { values } = parseArgs({ options: { shard: { type: "string", default: "1/1" } } });
const shard = parseShard(values.shard);
const testFiles = collectTestFiles(testRoot)
	.sort()
	.filter((_, position) => position % shard.count === shard.index - 1);
const failed = [];
for (const testFile of testFiles) {
	const displayPath = relative(root, testFile);
	console.log(`\n=== ${displayPath} ===`);
	const result = spawnSync(process.execPath, [vitest, "run", testFile], {
		cwd: root,
		stdio: "inherit",
	});
	if (result.error) throw result.error;
	if (result.signal === "SIGINT" || result.signal === "SIGTERM") process.exit(1);
	if (result.status !== 0) failed.push(displayPath);
}

if (failed.length > 0) {
	console.error(`\n${failed.length} of ${testFiles.length} test files failed:\n${failed.join("\n")}`);
	process.exit(1);
}
console.log(`\nAll ${testFiles.length} test files passed.`);
