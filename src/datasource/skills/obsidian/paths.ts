import { join } from "node:path";
import { sanitizeIdSegment } from "../../connector.ts";

export const OBSIDIAN_DATASOURCE_ID = "obsidian";
export const OBSIDIAN_SKILL_TYPE = "obsidian-vault";

export function obsidianDatasourceDir(workspaceRoot: string, instanceId: string): string {
	return join(workspaceRoot, ".autorag", "datasources", OBSIDIAN_DATASOURCE_ID, sanitizeIdSegment(instanceId));
}

export function obsidianMinSyncWorkspace(workspaceRoot: string, instanceId: string): string {
	return join(obsidianDatasourceDir(workspaceRoot, instanceId), "minsync");
}

export function obsidianStagingStatePath(workspaceRoot: string, instanceId: string): string {
	return join(obsidianDatasourceDir(workspaceRoot, instanceId), "staging.json");
}

export function encodeSourceSegment(segment: string): string {
	return segment.replace(
		/[%/#\\*]/gu,
		(character) => `%${character.charCodeAt(0).toString(16).toUpperCase().padStart(2, "0")}`,
	);
}

export function obsidianInstanceSource(instanceId: string): string {
	return `/${OBSIDIAN_DATASOURCE_ID}/${encodeSourceSegment(instanceId)}`;
}

export function obsidianNoteSource(instanceId: string, relativePath: string): string {
	const segments = relativePath.normalize("NFC").split("/").map(encodeSourceSegment);
	return `${obsidianInstanceSource(instanceId)}/${segments.join("/")}`;
}
