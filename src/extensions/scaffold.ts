import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { EXTENSION_ID_PATTERN, ExtensionManifestError } from "./schema.ts";
import { EXTENSION_PROTOCOL_VERSION, EXTENSION_SCHEMA_VERSION, type ExtensionKind } from "./types.ts";

export interface ScaffoldExtensionOptions {
	readonly name: string;
	readonly kind: ExtensionKind;
	readonly outputDir?: string;
	readonly author?: string;
}

export interface ScaffoldExtensionResult {
	readonly id: string;
	readonly dir: string;
	readonly files: readonly string[];
}

function toExtensionId(name: string): string {
	return name
		.trim()
		.toLowerCase()
		.replace(/[^a-z0-9-]+/gu, "-")
		.replace(/-+/gu, "-")
		.replace(/^-|-$/gu, "");
}

function toTitle(id: string): string {
	return id
		.split("-")
		.filter((part) => part.length > 0)
		.map((part) => `${part[0]!.toUpperCase()}${part.slice(1)}`)
		.join(" ");
}

function datasourceEntrypointSource(id: string): string {
	return `import { readFileSync } from "node:fs";

const raw = readFileSync(0, "utf8").trim();
const req = raw.length > 0 ? JSON.parse(raw) : { op: "healthcheck", config: {} };
const config = req.config ?? {};

if (req.op === "healthcheck") {
	process.stdout.write(JSON.stringify({ ok: true, message: "${id} connector ready" }) + "\\n");
	process.exit(0);
}

if (req.op === "fetch") {
	process.stdout.write(
		JSON.stringify({
			ok: true,
			changed: true,
			documents: [
				{
					docId: "sample-1",
					hierarchy: ["general", "sample-1"],
					title: "${toTitle(id)} Sample Document",
					content: "Replace this connector fetch logic with your datasource API or local store reader.",
					publishedAt: Date.now(),
					metadata: { extensionId: "${id}" },
				},
			],
		}) + "\\n",
	);
	process.exit(0);
}

if (req.op === "searchFilters") {
	process.stdout.write(JSON.stringify({ ok: true, filters: [] }) + "\\n");
	process.exit(0);
}

process.stdout.write(JSON.stringify({ ok: false, reason: "invalid-data", message: \`Unsupported op: \${req.op}\` }) + "\\n");
`;
}

function automationEntrypointSource(id: string): string {
	return `import { readFileSync } from "node:fs";
import { basename } from "node:path";

const raw = readFileSync(0, "utf8").trim();
const req = raw.length > 0 ? JSON.parse(raw) : { op: "action", paths: [], files: [], config: {} };
const targets = Array.isArray(req.paths) ? req.paths : Array.isArray(req.files) ? req.files : [];
const dryRun = req.dryRun === true || process.env.AUTORAG_EXT_DRY_RUN === "1";

const lines = targets.map((p) => \`- \${basename(String(p))} (\${p})\`);
const header = dryRun ? "[dry-run] ${id}" : "${id}";
process.stdout.write(\`\${header}: processed \${targets.length} item(s)\\n\${lines.join("\\n")}\\n\`);
`;
}

function testHarnessSource(kind: ExtensionKind): string {
	if (kind === "datasource") {
		return `import { execFileSync } from "node:child_process";
import assert from "node:assert/strict";

const out = execFileSync(process.execPath, ["./index.mjs"], {
	input: JSON.stringify({ protocolVersion: 1, op: "fetch", config: {} }),
	encoding: "utf8",
});
const res = JSON.parse(out);
assert.equal(res.ok, true);
assert.ok(Array.isArray(res.documents));
console.log("OK:", res.documents.length, "document(s)");
`;
	}
	return `import { execFileSync } from "node:child_process";
import assert from "node:assert/strict";

const out = execFileSync(process.execPath, ["./index.mjs"], {
	input: JSON.stringify({ protocolVersion: 1, op: "action", dryRun: true, paths: ["./extension.json"], config: {} }),
	encoding: "utf8",
});
assert.ok(out.includes("processed 1 item(s)"));
console.log("OK:", out.trim());
`;
}

function defaultIconSvg(title: string): string {
	const letter = (title.trim().slice(0, 1) || "E").toUpperCase();
	return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" fill="none">
  <rect width="64" height="64" rx="14" fill="#18181B"/>
  <text x="32" y="40" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="28" font-weight="600" fill="#FAFAFA">${letter}</text>
</svg>
`;
}

export function scaffoldExtension(options: ScaffoldExtensionOptions): ScaffoldExtensionResult {
	const id = toExtensionId(options.name);
	if (!EXTENSION_ID_PATTERN.test(id)) {
		throw new ExtensionManifestError(`Extension name "${options.name}" produced invalid id "${id}"`);
	}
	const dir = resolve(options.outputDir ?? id);
	if (existsSync(dir)) {
		throw new Error(`Target directory already exists: ${dir}`);
	}
	mkdirSync(dir, { recursive: true });

	const title = toTitle(id);
	const manifest: Record<string, unknown> = {
		schemaVersion: EXTENSION_SCHEMA_VERSION,
		id,
		version: "0.1.0",
		kind: options.kind,
		title,
		description: `${title} extension for AutoRAG and Dazzi.`,
		author: options.author ?? "local-dev",
		license: "MIT",
		icon: "./icon.svg",
		readme: "./README.md",
		screenshots: [],
		minAutoragVersion: "2.20.0",
		permissions: {
			filesystem: options.kind === "datasource" ? "read-only" : "scoped-write",
			network: "none",
			secrets: [],
		},
		configSchema: {
			type: "object",
			properties: {},
		},
	};

	if (options.kind === "datasource" || options.kind === "bundle") {
		manifest.datasource = {
			protocol: "stdio-json",
			protocolVersion: EXTENSION_PROTOCOL_VERSION,
			command: ["node", "./index.mjs"],
			defaultPolling: { mode: "poll", intervalMs: 300_000 },
			capabilities: ["fetch", "healthcheck", "searchFilters"],
			contentType: "text/markdown",
		};
	}

	if (options.kind === "automation" || options.kind === "bundle") {
		manifest.automations = {
			watch: [
				{
					id: "default-watch",
					title: `${title} Folder Watch`,
					description: "Runs when matching files appear in watched folders.",
					events: ["create"],
					include: ["**/*"],
					debounceMs: 1000,
					mode: "script",
					command: ["node", options.kind === "bundle" ? "./automation.mjs" : "./index.mjs"],
					appendFiles: true,
				},
			],
			actions: [
				{
					id: "default-action",
					title: `${title} Action`,
					description: "Runs on selected files or folders from Dazzi or CLI.",
					selection: "any",
					targetKind: "any",
					mode: "script",
					command: ["node", options.kind === "bundle" ? "./automation.mjs" : "./index.mjs"],
					supportsDryRun: true,
				},
			],
		};
	}

	const written: string[] = [];
	const write = (relPath: string, content: string): void => {
		writeFileSync(join(dir, relPath), content, "utf8");
		written.push(relPath);
	};

	write("extension.json", `${JSON.stringify(manifest, null, 2)}\n`);
	write("icon.svg", defaultIconSvg(title));
	if (options.kind === "bundle") {
		write("index.mjs", datasourceEntrypointSource(id));
		write("automation.mjs", automationEntrypointSource(id));
	} else {
		write(
			"index.mjs",
			options.kind === "datasource" ? datasourceEntrypointSource(id) : automationEntrypointSource(id),
		);
	}
	write("test.mjs", testHarnessSource(options.kind));
	write(
		"README.md",
		[
			`# ${title}`,
			"",
			"## Local development",
			"",
			"```bash",
			"node ./test.mjs",
			`autorag ext install ${dir} --local --yes`,
			"autorag ext list",
			"```",
			"",
			"## Protocol",
			"",
			options.kind === "datasource"
				? "Reads one JSON request line from stdin (`op`: `fetch` | `healthcheck` | `preview` | `grep` | `searchFilters`) and writes one JSON response line to stdout."
				: "Reads one JSON request line from stdin (`op`: `watch` | `action`, `paths` / `files`, `config`, `dryRun`) and writes output to stdout.",
			"",
		].join("\n"),
	);

	return { id, dir, files: written };
}
