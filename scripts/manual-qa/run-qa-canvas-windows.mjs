import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { Client } from "@modelcontextprotocol/client";
import { StdioClientTransport } from "@modelcontextprotocol/client/stdio";
import { startCanvas } from "./canvas-fixture.mjs";

if (process.platform !== "win32") throw new Error("This account-launcher check requires Windows DPAPI");
const exec = promisify(execFile);
const temp = await mkdtemp(join(tmpdir(), "autorag-canvas-windows-"));
const lms = await startCanvas();
const resultFile = join(temp, "connection-result.json");
const summaryFile = join(temp, "checks.json");
const env = {
	...process.env,
	LOCALAPPDATA: temp,
	CANVAS_BASE_URL: lms.origin,
	CANVAS_TOKEN: "public-fixture",
	CANVAS_CONNECTION_RESULT: resultFile,
};
const client = new Client({ name: "canvas-windows-host-check", version: "1.0.0" });
try {
	const args = [
		fileURLToPath(new URL("../canvas/connect.mjs", import.meta.url)),
		"--verify",
		"--summary=" + summaryFile,
	];
	const bin = process.argv.find((v) => v.startsWith("--minsync-dir="));
	if (bin) args.push(bin);
	await exec(process.execPath, args, { env, windowsHide: true, timeout: 240000 });
	const receipt = JSON.parse(await readFile(summaryFile, "utf8"));
	assert.equal(receipt.courseCount, 2);
	assert.equal(receipt.status, "queried");
	assert.equal(receipt.material.matches, 1);
	const createProfile = [
		"$ErrorActionPreference='Stop'",
		"Import-Module (Join-Path $PSHOME 'Modules/Microsoft.PowerShell.Security/Microsoft.PowerShell.Security.psd1') -ErrorAction Stop",
		"$c=Get-Content -Raw -Encoding UTF8 $env:CANVAS_CONNECTION_RESULT | ConvertFrom-Json",
		"$encrypted=ConvertFrom-SecureString (ConvertTo-SecureString $env:CANVAS_TOKEN -AsPlainText -Force)",
		"$p=@{root=$c.root;origin=$c.origin;node=$env:CANVAS_QA_NODE;credential=$encrypted}|ConvertTo-Json",
		"[IO.File]::WriteAllText((Join-Path $env:LOCALAPPDATA 'AutoRAG-Canvas\\connection.json'),$p)",
		"[IO.File]::WriteAllText((Join-Path $c.root 'materials-refreshed'),'')",
	].join("\n");
	await exec("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command", createProfile], {
		env: { ...env, CANVAS_QA_NODE: process.execPath },
		windowsHide: true,
	});
	const settings = await readFile(join(temp, "AutoRAG-Canvas", "connection.json"), "utf8");
	assert.equal(settings.includes("public-fixture"), false);
	delete env.CANVAS_TOKEN;
	delete env.CANVAS_BASE_URL;
	delete env.AUTORAG_HOME;
	delete env.AUTORAG_CONFIG;
	const transport = new StdioClientTransport({
		command: "powershell.exe",
		args: [
			"-NoLogo",
			"-NoProfile",
			"-NonInteractive",
			"-ExecutionPolicy",
			"RemoteSigned",
			"-File",
			fileURLToPath(new URL("../windows/Start-CanvasMcp.ps1", import.meta.url)),
		],
		env,
		stderr: "pipe",
	});
	await client.connect(transport);
	const names = (await client.listTools()).tools.map((t) => t.name);
	const tool = "autorag.search_datasource_canvas";
	assert.ok(names.includes(tool));
	assert.equal(names.includes("autorag.refresh"), false);
	const queried = await client.callTool({ name: tool, arguments: { query: "weekly" } });
	assert.deepEqual(queried.structuredContent?.results[0].metadata.checked, ["101", "202"]);
	console.log(
		JSON.stringify({
			courseIdsConfigured: false,
			discovered: receipt.courseCount,
			material: receipt.material,
			grading: receipt.grading,
			tools: names,
			dpapiReconnect: true,
		}),
	);
} finally {
	await client.close();
	await lms.close();
	await rm(temp, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
}
