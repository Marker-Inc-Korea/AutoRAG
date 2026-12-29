import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, isAbsolute, join, relative, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { formatPlatformLabel } from "../datasource/preview.ts";
import { PAST_CHATS_METHOD_PREFIX } from "../memory/session-memory.ts";
import type { DatasourceCatalogEntry } from "../retrieval/selection.ts";
import type { FolderState, SourceLocation } from "./contract.ts";
import { GLYPH, oneLine } from "./style.ts";

export type SourceKind = "file" | "datasource" | "chat" | "web";

export interface SourceRef {
	readonly kind: SourceKind;
	readonly title: string;
	readonly detail?: string;
	readonly url?: string;
}

const MAX_RANGES = 3;
const SEPARATOR = ` ${GLYPH.separator} `;
const TITLES: Readonly<Record<string, string>> = { mailcrawl: "Mail" };

function display(text: string): string {
	return oneLine(text.normalize("NFC"));
}

export function shortPath(path: string): string {
	const home = homedir();
	const inside = relative(home, path);
	if (inside === "") return "~";
	return inside.startsWith("..") || isAbsolute(inside) ? display(path) : display(join("~", inside));
}

export function pathWithin(path: string, folder: string): string | undefined {
	const inside = relative(folder.normalize("NFC"), path.normalize("NFC"));
	return inside === ".." || /^\.\.[\\/]/u.test(inside) || isAbsolute(inside) ? undefined : inside;
}

export function datasourceTitle(entry: Pick<DatasourceCatalogEntry, "datasourceId" | "name">): string {
	const named = entry.name.trim();
	if (named !== "" && named !== entry.datasourceId) return display(named);
	return TITLES[entry.datasourceId] ?? display(formatPlatformLabel(entry.datasourceId));
}

function decoded(segment: string): string {
	try {
		return decodeURIComponent(segment);
	} catch {
		return segment;
	}
}

function archiveDetail(segments: readonly string[]): string | undefined {
	const labels = segments.map((segment) => display(decoded(segment)));
	const marker = Math.max(...["chunks", "messages", "sessions"].map((name) => labels.lastIndexOf(name)));
	const parts =
		marker === -1
			? labels
			: [
					...labels.slice(1, marker),
					`${labels[marker] === "sessions" ? "session" : "message"} ${labels.slice(marker + 1).join("/")}`,
				];
	const detail = parts.filter((part) => part !== "").join(SEPARATOR);
	return detail === "" ? undefined : detail;
}

function webRef(source: string): SourceRef {
	try {
		const url = new URL(source);
		const path = decoded(url.pathname).replace(/\/+$/u, "");
		return { kind: "web", title: display(`${url.host}${path}`), url: url.href };
	} catch {
		return { kind: "web", title: display(source) };
	}
}

function locateFile(source: string, folders: readonly FolderState[], cwd: string): string {
	if (isAbsolute(source)) return source;
	const candidates = [...folders.map((folder) => folder.path), cwd].map((root) => resolve(root, source));
	return candidates.find((candidate) => existsSync(candidate)) ?? resolve(cwd, source);
}

function fileRef(source: string, folders: readonly FolderState[], cwd: string): SourceRef {
	const path = locateFile(source, folders, cwd);
	const inside = [...folders.map((folder) => folder.path), cwd]
		.map((root) => pathWithin(path, root))
		.filter((candidate) => candidate !== undefined)
		.sort((left, right) => left.length - right.length)[0];
	const parent = inside === undefined ? shortPath(dirname(path)) : display(dirname(inside));
	return {
		kind: "file",
		title: display(basename(path)),
		...(parent === "." ? {} : { detail: parent }),
		url: pathToFileURL(path).href,
	};
}

export function describeSource(
	source: string,
	datasources: readonly DatasourceCatalogEntry[],
	folders: readonly FolderState[],
	cwd: string,
): SourceRef {
	if (/^https?:\/\//iu.test(source)) return webRef(source);
	const sessionMatch = /^grep:(.+)$/u.exec(source);
	if (sessionMatch !== null) {
		const sessions = datasources.find((entry) => entry.type === "coding-agent-sessions");
		return {
			kind: "datasource",
			title: sessions === undefined ? formatPlatformLabel("wombat") : datasourceTitle(sessions),
			detail: display(sessionMatch[1] ?? ""),
		};
	}
	const [root = "", ...rest] = source.replaceAll("\\", "/").split("/").filter(Boolean);
	const detail = archiveDetail(rest);
	if (root === PAST_CHATS_METHOD_PREFIX)
		return { kind: "chat", title: formatPlatformLabel(root), ...(detail === undefined ? {} : { detail }) };
	const datasource = datasources.find((entry) => entry.datasourceId === root || entry.name === root);
	if (datasource !== undefined)
		return {
			kind: "datasource",
			title: datasourceTitle(datasource),
			...(detail === undefined ? {} : { detail }),
		};
	return fileRef(source, folders, cwd);
}

function withoutStagedPath(line: string, source: string): string {
	if (!line.startsWith("files/")) return line;
	const stagedName = `/${display(basename(source))}.md`;
	const end = `${line} `.indexOf(`${stagedName} `);
	return end === -1 ? line : line.slice(end + stagedName.length).trim();
}

export function excerptText(excerpt: string, source: string): string {
	const [first = "", ...rest] = excerpt.split(/\r\n|\r|\n/u).map(display);
	return [withoutStagedPath(first, source), ...rest]
		.map((line) => line.replace(/^#{1,6}(?:\s+|$)/u, ""))
		.filter((line) => line !== "")
		.join("\n");
}

function clock(seconds: number): string {
	const total = Math.max(0, Math.floor(seconds));
	const minutes = Math.floor(total / 60) % 60;
	const hours = Math.floor(total / 3600);
	const tail = String(total % 60).padStart(2, "0");
	return hours > 0 ? `${hours}:${String(minutes).padStart(2, "0")}:${tail}` : `${minutes}:${tail}`;
}

function ranges(
	locations: readonly SourceLocation[],
	bounds: (location: SourceLocation) => readonly [number | undefined, number | undefined],
	format: (value: number) => string,
	labels: readonly [one: string, many: string],
): string {
	const spans = new Map<string, boolean>();
	for (const location of locations) {
		const [start, end] = bounds(location);
		if (start === undefined) continue;
		const wide = end !== undefined && end > start;
		spans.set(wide ? `${format(start)}-${format(end)}` : format(start), wide);
	}
	if (spans.size === 0) return "";
	const shown = [...spans.keys()].slice(0, MAX_RANGES);
	const hidden = spans.size - shown.length;
	const many = spans.size > 1 || [...spans.values()].some(Boolean);
	return `${labels[many ? 1 : 0]} ${shown.join(", ")}${hidden > 0 ? `, +${hidden}` : ""}`.trim();
}

export function describeLocations(locations: readonly SourceLocation[]): string {
	const sections = [...new Set(locations.map(({ section }) => display(section ?? "")).filter((name) => name !== ""))];
	return [
		sections.length > 1 ? `${sections[0]} +${sections.length - 1}` : (sections[0] ?? ""),
		ranges(locations, ({ pageStart, pageEnd }) => [pageStart, pageEnd], String, ["page", "pages"]),
		ranges(locations, ({ lineStart, lineEnd }) => [lineStart, lineEnd], String, ["line", "lines"]),
		ranges(locations, ({ startSec, endSec }) => [startSec, endSec], clock, ["at", "at"]),
	]
		.filter((part) => part !== "")
		.join(SEPARATOR);
}
