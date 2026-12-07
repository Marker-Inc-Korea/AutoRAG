import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parse, stringify } from "smol-toml";
import { resolveEmbeddingPrefixes } from "../../../embedding/prefixes.ts";

export function applyWombatQueryPrefix(mirrorDir: string): boolean {
	const path = join(mirrorDir, ".minsync", "config.toml");
	if (!existsSync(path)) return false;
	try {
		const doc = parse(readFileSync(path, "utf8")) as Record<string, unknown>;
		const embedder = doc.embedder;
		if (typeof embedder !== "object" || embedder === null || Array.isArray(embedder)) return false;
		const section = embedder as Record<string, unknown>;
		if (typeof section.id !== "string" || Object.hasOwn(section, "query_prefix")) return false;
		const baseUrl = typeof section.base_url === "string" ? section.base_url : undefined;
		const prefix = resolveEmbeddingPrefixes({ id: section.id, ...(baseUrl === undefined ? {} : { baseUrl }) }).query;
		if (prefix === "") return false;
		section.query_prefix = prefix;
		writeFileSync(path, stringify(doc));
		return true;
	} catch {
		return false;
	}
}
