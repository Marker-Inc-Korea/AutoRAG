import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import type { SkillInvocation } from "./skill-invocation.ts";

export const SETUP_SKILL_NAME = "autorag-setup";
export const ORGANIZE_SKILL_NAME = "organize";

const PACKAGED_SKILL_ROOTS = ["skills", "internal-skills"] as const;

export type PackagedAgentSkill = SkillInvocation;

export function packagedSkillLocation(name: string): string {
	return `autorag-skill://${name}`;
}

function findPackagedSkillFile(name: string): string | undefined {
	let dir = dirname(fileURLToPath(import.meta.url));
	for (let depth = 0; depth < 6; depth += 1) {
		for (const root of PACKAGED_SKILL_ROOTS) {
			const candidate = join(dir, root, name, "SKILL.md");
			if (existsSync(candidate)) return candidate;
		}
		const parent = dirname(dir);
		if (parent === dir) break;
		dir = parent;
	}
	return undefined;
}

export function loadPackagedSkill(name: string, path?: string): PackagedAgentSkill {
	const file = path ?? findPackagedSkillFile(name);
	if (file === undefined) {
		const searched = PACKAGED_SKILL_ROOTS.map((root) => join(root, name, "SKILL.md")).join(" or ");
		throw new Error(
			`The packaged ${name} skill (${searched}, relative to the package root) was not found next to this AutoRAG install.`,
		);
	}
	let text: string;
	try {
		text = readFileSync(file, "utf8");
	} catch (error) {
		throw new Error(
			`Could not read the ${name} skill ${file}: ${error instanceof Error ? error.message : String(error)}`,
		);
	}
	return {
		name,
		location: packagedSkillLocation(name),
		content: text.replace(/^---\r?\n[\s\S]*?\r?\n---(?:\r?\n)+/u, ""),
	};
}
