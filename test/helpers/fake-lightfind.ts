import { chmodSync, writeFileSync } from "node:fs";
import { join } from "node:path";

export function writeFakeLightFindExecutable(directory: string, resultPath: string): string {
	const binaryPath = join(directory, process.platform === "win32" ? "lightfind.exe" : "lightfind");
	const script = `#!/usr/bin/env node
const { mkdirSync, writeFileSync } = require("node:fs");
const { basename, dirname } = require("node:path");
const args = process.argv.slice(2);
if (args[0] === "--version") {
  console.log("lightfind 0.1.1");
  process.exit(0);
}
if (args[0] === "index" || args[0] === "refresh") {
  const db = args[args.indexOf("--db") + 1];
  mkdirSync(dirname(db), { recursive: true });
  writeFileSync(db, "lfdb");
  console.log(JSON.stringify({ indexed: true }));
  process.exit(0);
}
if (args[0] === "stats") {
  console.log(JSON.stringify({ live: false, files: 1, folders: 0, delta: 0, includes: [] }));
  process.exit(0);
}
if (args[0] === "search") {
  const p = ${JSON.stringify(resultPath)};
  console.log(JSON.stringify({ path: p, name: basename(p), type: "file", size: 1, mtime: 0 }));
  console.log(JSON.stringify({ done: true, total: 1 }));
  process.exit(0);
}
console.error("unexpected fake lightfind command: " + args.join(" "));
process.exit(2);
`;
	writeFileSync(binaryPath, script);
	chmodSync(binaryPath, 0o755);
	return binaryPath;
}
