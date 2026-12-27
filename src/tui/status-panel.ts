import { basename } from "node:path";
import type { ExtensionContext } from "@earendil-works/pi-coding-agent";
import type { AutoRAGRefreshStatus } from "../agent/agent.ts";
import type { PermissionMode } from "../agent/permission-gate.ts";
import type { RouteMode } from "../agent/route-mode.ts";
import type { EmbedderHealth } from "../embedding/embedder.ts";
import type { DatasourceCatalogEntry } from "../retrieval/selection.ts";
import type { FolderState, IndexLine, TerminalHost } from "./contract.ts";
import { showPanel } from "./panel.ts";
import { datasourceTitle, pathWithin, shortPath } from "./source-ref.ts";
import { clip, GLYPH, joinDot, oneLine, type Paint, pad, wrap } from "./style.ts";

export interface StatusModel {
	readonly model?: string;
	readonly mode: RouteMode;
	readonly permission: PermissionMode;
	readonly index: IndexLine;
	readonly outOfDate?: number | "checking" | "unavailable";
	readonly embeddings: EmbedderHealth | "checking" | "unavailable";
	readonly folders: readonly FolderState[];
	readonly datasources: readonly DatasourceCatalogEntry[];
	readonly configPath?: string;
	readonly workspacePath?: string;
}

const LABEL_WIDTH = 14;
const STALE_CODE: AutoRAGRefreshStatus["diagnostics"][number]["code"] = "stale-index";

function folderName(path: string, workspacePath: string | undefined): string {
	const inside = workspacePath === undefined ? undefined : pathWithin(path, workspacePath);
	if (inside === undefined) return shortPath(path);
	return oneLine(inside === "" ? basename(path) : inside);
}

function outOfDateText(value: NonNullable<StatusModel["outOfDate"]>, paint: Paint): string {
	if (typeof value === "string") return paint.fg("dim", value);
	if (value === 0) return paint.fg("text", "none");
	const count = paint.fg("warning", `${value} ${value === 1 ? "file" : "files"}`);
	return joinDot([count, paint.fg("accent", "/refresh")], paint);
}

function embeddingLines(health: StatusModel["embeddings"], paint: Paint): string[] {
	if (typeof health === "string") return [paint.fg("dim", health)];
	if (health.backend === "none") return [`${paint.fg("warning", GLYPH.missing)} off`];
	const state = health.alive ? "running" : "not running";
	const glyph = health.alive ? paint.fg("success", GLYPH.ready) : paint.fg("error", GLYPH.failed);
	const detail = health.alive ? "" : oneLine(health.detail ?? "");
	return [`${glyph} ${state} (${health.backend})`, ...(detail === "" ? [] : [paint.fg("muted", detail)])];
}

export function statusBody(model: StatusModel, width: number, paint: Paint): string[] {
	const labelWidth = Math.min(LABEL_WIDTH, Math.floor(width / 3));
	const section = (label: string, lines: readonly string[]): string[] =>
		lines
			.flatMap((line) => wrap(line, width - labelWidth))
			.map((line, index) => paint.fg("muted", pad(index === 0 ? label : "", labelWidth)) + line);
	const optional = (label: string, path: string | undefined): string[] =>
		path === undefined ? [] : section(label, [shortPath(path)]);
	const { index } = model;
	const indexText = joinDot(
		[
			`${paint.fg(index.tone, index.glyph)} ${index.text}`,
			index.action === undefined ? "" : paint.fg("accent", index.action),
		],
		paint,
	);
	const missingModel = joinDot(
		[`${paint.fg("warning", GLYPH.missing)} not connected`, paint.fg("accent", "/login")],
		paint,
	);
	const folders = model.folders.map((folder) => {
		const name = folderName(folder.path, model.workspacePath);
		return folder.available ? name : `${name}  ${paint.fg("warning", `${GLYPH.missing} missing`)}`;
	});
	const datasources = model.datasources.map((entry) =>
		joinDot([datasourceTitle(entry), paint.fg("muted", entry.status)], paint),
	);
	return [
		...section("Model", [model.model === undefined ? missingModel : oneLine(model.model)]),
		...section("Mode", [model.mode]),
		...section("Access", [model.permission === "full" ? paint.fg("warning", "full access") : "read-only"]),
		"",
		...section("Index", [indexText]),
		...(model.outOfDate === undefined ? [] : section("Out of date", [outOfDateText(model.outOfDate, paint)])),
		...section("Embeddings", embeddingLines(model.embeddings, paint)),
		"",
		...section("Folders", folders.length > 0 ? folders : [paint.fg("dim", "none")]),
		...section("Data", datasources.length > 0 ? datasources : [paint.fg("dim", "none")]),
		"",
		...optional("Config", model.configPath),
		...optional("Workspace", model.workspacePath),
	].map((line) => clip(line, width));
}

function connectedModel(ctx: ExtensionContext, reported: string | null | undefined): string | undefined {
	const { model } = ctx;
	if (model === undefined) return reported ?? undefined;
	if (!ctx.modelRegistry.hasConfiguredAuth(model)) return undefined;
	return reported ?? `${model.provider}/${model.id}`;
}

function staleFiles(status: AutoRAGRefreshStatus): number | undefined {
	const count = status.diagnostics.filter((diagnostic) => diagnostic.code === STALE_CODE).length;
	return count === 0 && status.stale ? undefined : count;
}

export function showStatusPanel(ctx: ExtensionContext, host: TerminalHost, indexLine: () => IndexLine): Promise<void> {
	let outOfDate: StatusModel["outOfDate"] = "checking";
	let embeddings: StatusModel["embeddings"] = "checking";
	let runtime: { model?: string | null; configPath?: string; workspacePath?: string } = {};
	const load = (redraw: () => void): void => {
		host
			.runtimeState()
			.then((state) => {
				runtime = {
					model: state.model,
					workspacePath: state.workspacePath,
					...(state.configPath === null ? {} : { configPath: state.configPath }),
				};
			})
			.catch(() => undefined)
			.finally(redraw);
		host
			.refreshStatus()
			.then((status) => {
				outOfDate = staleFiles(status);
			})
			.catch(() => {
				outOfDate = "unavailable";
			})
			.finally(redraw);
		host
			.embeddingHealth()
			.then((health) => {
				embeddings = health;
			})
			.catch(() => {
				embeddings = "unavailable";
			})
			.finally(redraw);
	};
	const read = (): StatusModel => {
		const model = connectedModel(ctx, runtime.model);
		return {
			...(model === undefined ? {} : { model }),
			mode: host.routeModes.mode,
			permission: host.permissions.mode,
			index: indexLine(),
			...(outOfDate === undefined ? {} : { outOfDate }),
			embeddings,
			folders: host.folders(),
			datasources: host.datasources(),
			...(runtime.configPath === undefined ? {} : { configPath: runtime.configPath }),
			workspacePath: runtime.workspacePath ?? host.cwd,
		};
	};
	return showPanel(
		ctx,
		(width) => ({ title: "Status", body: statusBody(read(), width, ctx.ui.theme), hint: "↑↓ scroll · esc close" }),
		{},
		load,
	);
}
