import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { registeredMcpTools } from "../helpers/mcp-tool-names.ts";

const ROOT = new URL("../../plugins/dazzi/", import.meta.url);
const REPO = new URL("../../", import.meta.url);
const RELAY_MCP = "https://relay.dazziapp.com/mcp";

type Json = Record<string, unknown>;
const obj = (value: unknown): Json => {
	if (typeof value !== "object" || value === null || Array.isArray(value)) throw new Error("not an object");
	return Object.fromEntries(Object.entries(value));
};
const readJson = (relative: string, base: URL = ROOT): Json =>
	obj(JSON.parse(readFileSync(new URL(relative, base), "utf8")));
const list = (value: unknown): Json[] => (Array.isArray(value) ? value.map(obj) : []);

const manifest = readJson("plugin.json");
const openai = obj(obj(manifest.extensions)["com.openai"]);
const ui = obj(openai.interface);
const review = obj(openai.review);
const cases = obj(review.test_cases);
const SKILL = readFileSync(new URL("skills/search/SKILL.md", ROOT), "utf8");
const README = readFileSync(new URL("README.md", ROOT), "utf8");

/** Width and height from a PNG's IHDR chunk. */
function pngSize(relative: string): { width: number; height: number } {
	const bytes = readFileSync(new URL(relative, ROOT));
	expect(bytes.subarray(1, 4).toString("ascii")).toBe("PNG");
	return { width: bytes.readUInt32BE(16), height: bytes.readUInt32BE(20) };
}

describe("dazzi plugin: one MCP server, the universal relay address", () => {
	it("points every MCP config at the relay's /mcp over HTTPS, with no headers or secrets", () => {
		for (const file of [".mcp.json", "mcp.json"]) {
			const servers = obj(readJson(file).mcpServers);
			expect(Object.keys(servers), file).toEqual(["dazzi"]);
			const server = obj(servers.dazzi);
			expect(server.url, file).toBe(RELAY_MCP);
			expect(server, file).not.toHaveProperty("headers");
			expect(JSON.stringify(server), file).not.toMatch(/token|secret|bearer/i);
		}
		expect(readJson("mcp.json").$schema).toBe("https://agent-plugins.org/schemas/1.0.0/mcp.schema.json");
	});

	it("keeps the Claude Code and Grok Build manifests identical to the portable one in every shared field", () => {
		expect(manifest.$schema).toBe("https://agent-plugins.org/schemas/1.0.0/plugin.schema.json");
		expect(manifest.name).toBe("dazzi");
		expect(manifest.version).toMatch(/^\d+\.\d+\.\d+$/);
		for (const file of [".claude-plugin/plugin.json", ".grok-plugin/plugin.json"]) {
			const host = readJson(file);
			for (const [key, value] of Object.entries(host)) {
				if (key === "logo" || key === "privacyPolicyUrl") continue;
				expect(manifest[key], `${file} ${key}`).toEqual(value);
			}
		}
		expect(existsSync(new URL(String(readJson(".grok-plugin/plugin.json").logo), ROOT))).toBe(true);
	});

	it("is listed in the Claude, Codex and Cursor marketplaces of this repo", () => {
		const sourceOf = (entry: Json | undefined) => {
			const source = entry?.source;
			return String(typeof source === "object" && source !== null ? obj(source).path : source).replace(/^\.\//, "");
		};
		for (const file of [
			".claude-plugin/marketplace.json",
			".agents/plugins/marketplace.json",
			".cursor-plugin/marketplace.json",
		]) {
			const entry = list(readJson(file, REPO).plugins).find((plugin) => plugin.name === "dazzi");
			expect(sourceOf(entry), file).toBe("plugins/dazzi");
		}
	});
});

describe("dazzi plugin: OpenAI listing and review cases", () => {
	it("fills the required listing fields within OpenAI's limits", () => {
		expect(String(ui.displayName).length).toBeLessThanOrEqual(30);
		expect(String(ui.shortDescription).length).toBeLessThanOrEqual(30);
		expect(String(ui.longDescription).length).toBeLessThanOrEqual(4000);
		expect(String(ui.developerName).length).toBeLessThanOrEqual(80);
		expect(ui.category).toEqual(expect.any(String));
		for (const key of ["websiteURL", "supportURL", "privacyPolicyURL", "termsOfServiceURL"])
			expect(String(ui[key]), key).toMatch(/^https:\/\/dazziapp\.com(\/|$)/);
		const prompts = Array.isArray(ui.defaultPrompt) ? ui.defaultPrompt.map(String) : [];
		expect(prompts.length).toBeGreaterThan(0);
		expect(prompts.length).toBeLessThanOrEqual(3);
		expect(new Set(prompts).size).toBe(prompts.length);
		for (const prompt of prompts) {
			expect(prompt.length).toBeLessThanOrEqual(128);
			expect(prompt).not.toContain("@");
		}
		for (const key of ["brandColor", "brandColorDark"]) expect(String(ui[key]), key).toMatch(/^#[0-9A-F]{6}$/i);
	});

	it("ships square icons of at least 48 px for every path it references", () => {
		for (const key of ["composerIcon", "logo"]) {
			const { width, height } = pngSize(String(ui[key]));
			expect(width, key).toBe(height);
			expect(width, key).toBeGreaterThanOrEqual(48);
		}
		expect(existsSync(new URL(String(openai.onboardingSkill), ROOT))).toBe(true);
	});

	it("has exactly five positive and three negative cases, as initial MCP review requires", () => {
		expect(list(cases.positive)).toHaveLength(5);
		expect(list(cases.negative)).toHaveLength(3);
		for (const testCase of [...list(cases.positive), ...list(cases.negative)]) {
			expect(String(testCase.description).length).toBeGreaterThan(10);
			expect(String(testCase.prompt).length).toBeGreaterThan(10);
		}
	});

	it("names in each positive case only tools the read-only server really offers", async () => {
		const offered = new Set((await registeredMcpTools({ readOnly: true })).map((tool) => tool.name));
		for (const testCase of list(cases.positive)) {
			const tools = String(testCase.tools_triggered)
				.split(",")
				.map((name) => name.trim());
			expect(tools.length).toBeGreaterThan(0);
			for (const tool of tools) expect(offered.has(tool), tool).toBe(true);
			expect(String(testCase.expected_behavior).length).toBeGreaterThan(20);
		}
	});

	it("keeps out of the package what OpenAI refuses in a ZIP: reviewer credentials and instructions", () => {
		expect(review).not.toHaveProperty("test_credentials");
		expect(review).not.toHaveProperty("reviewer_instructions");
		expect(JSON.stringify(manifest)).not.toMatch(/password|dz_[a-z0-9]|dzr_/i);
	});
});

describe("dazzi plugin: skill and README", () => {
	it("names only tools the read-only connector offers, and says the write tools are not offered", async () => {
		const offered = new Set((await registeredMcpTools({ readOnly: true })).map((tool) => tool.name));
		const all = new Set((await registeredMcpTools({ readOnly: false })).map((tool) => tool.name));
		for (const name of new Set(SKILL.match(/\bautorag\.[a-z]+(?:\.[a-z]+)?\b/g) ?? []))
			expect(all.has(name), name).toBe(true);
		for (const name of ["autorag.refresh", "autorag.report", "autorag.convert"]) {
			expect(offered.has(name), name).toBe(false);
			expect(SKILL).toContain(name);
		}
		expect(SKILL).toMatch(/not offered/);
	});

	it("does not claim to mask people's names, which the redactor does not detect", () => {
		for (const text of [SKILL, README, String(ui.longDescription)]) {
			expect(text).not.toMatch(/mask[^.]*\bnames? of people|names?[^.]*\bare masked/i);
		}
		expect(SKILL).toMatch(/names are not masked/i);
		expect(README).toMatch(/names are not masked/i);
	});

	it("connects by signing in with Dazzi and picking a computer; a link code is only the fallback", () => {
		const listing = String(ui.longDescription);
		for (const text of [README, listing]) {
			expect(text).toMatch(/sign\s+in\s+with\s+your\s+Dazzi\s+account/i);
			expect(text).toMatch(/(pick|choose)\s+(your|the|which)\s+computer/i);
		}
		expect(listing).not.toMatch(/connection code the app shows/i);
		expect(README.indexOf("--relay-link-code")).toBeGreaterThan(
			README.search(/sign\s+in\s+with\s+your\s+Dazzi\s+account/i),
		);
		expect(SKILL).not.toMatch(/paired with a connection code/i);
	});

	it("discloses that search results are read by the connected app's model", () => {
		expect(README).toMatch(/results[^.]*\bread by the model/i);
		expect(README).toContain(RELAY_MCP);
		expect(fileURLToPath(ROOT)).toMatch(/plugins[\\/]dazzi[\\/]?$/);
	});
});
