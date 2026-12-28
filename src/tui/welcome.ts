import { type Component, visibleWidth } from "@earendil-works/pi-tui";
import type { FolderState, IndexLine } from "./contract.ts";
import { plainText, shortModelName } from "./footer.ts";
import { clip, FRAME_MAX_WIDTH, frame, GLYPH, isBlankRow, joinDot, type Paint, pad } from "./style.ts";
import type { LogoInk } from "./theme.ts";

const LOGOS: readonly (readonly string[])[] = [
	[
		" █████╗ ██╗   ██╗████████╗ ██████╗ ██████╗  █████╗  ██████╗ ",
		"██╔══██╗██║   ██║╚══██╔══╝██╔═══██╗██╔══██╗██╔══██╗██╔════╝ ",
		"███████║██║   ██║   ██║   ██║   ██║██████╔╝███████║██║  ███╗",
		"██╔══██║██║   ██║   ██║   ██║   ██║██╔══██╗██╔══██║██║   ██║",
		"██║  ██║╚██████╔╝   ██║   ╚██████╔╝██║  ██║██║  ██║╚██████╔╝",
		"╚═╝  ╚═╝ ╚═════╝    ╚═╝    ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝ ",
	],
	[
		"   ___       __       ___  ___  _____",
		"  / _ |__ __/ /____  / _ \\/ _ |/ ___/",
		" / __ / // / __/ _ \\/ , _/ __ / (_ / ",
		"/_/ |_\\_,_/\\__/\\___/_/|_/_/ |_\\___/  ",
	],
].map((rows) => rows.map((row) => row.trimEnd()));

const LARGE_LOGO_ROWS = 24;
const TWO_COLUMN_WIDTH = 84;
const FULL_FORM_ROWS = 20;
const LABEL_WIDTH = 9;

export interface WelcomeModel {
	readonly version: string;
	readonly cwdName: string;
	readonly configured: boolean;
	readonly model?: string;
	readonly provider?: string;
	readonly folders: readonly FolderState[];
	readonly datasources: readonly string[];
	readonly index: IndexLine;
	readonly locale: "ko" | "en";
}

interface NamedFolder {
	readonly name: string;
	readonly available: boolean;
}

function lastSegments(path: string, count: number): string {
	const segments = path.split(/[\\/]+/u).filter((segment) => segment !== "");
	return plainText(segments.slice(-count).join("/")) || plainText(path);
}

function nameFolders(folders: readonly FolderState[]): NamedFolder[] {
	const names = folders.map((folder) => lastSegments(folder.path, 1));
	return folders.map((folder, index) => {
		const shared = names.filter((name) => name === names[index]).length > 1;
		return { name: lastSegments(folder.path, shared ? 2 : 1), available: folder.available };
	});
}

function fitList(names: readonly string[], width: number): string {
	for (let shown = names.length; shown > 0; shown -= 1) {
		const hidden = names.length - shown;
		const line = [...names.slice(0, shown), ...(hidden === 0 ? [] : [`+${hidden}`])].join(", ");
		if (visibleWidth(line) <= width) return line;
	}
	return clip(names.join(", "), width);
}

function missingMark(text: string, paint: Paint): string {
	return `${paint.fg("warning", GLYPH.missing)} ${paint.fg("muted", text)}`;
}

function modelValue(model: WelcomeModel, paint: Paint): string {
	if (model.model === undefined)
		return joinDot([missingMark("not connected", paint), paint.fg("accent", "/login")], paint);
	return joinDot([shortModelName(model.model), paint.fg("muted", plainText(model.provider ?? ""))], paint);
}

function unconfiguredFolder(name: string, setup: string, width: number, paint: Paint): string {
	const full = joinDot([`this folder (${name})`, setup], paint);
	if (visibleWidth(full) <= width) return full;
	const room = width - visibleWidth(joinDot(["", setup], paint)) - 3;
	return joinDot([clip(name, room), setup], paint);
}

function folderValue(model: WelcomeModel, width: number, paint: Paint): string {
	const setup = paint.fg("accent", "autorag setup");
	if (!model.configured) return unconfiguredFolder(plainText(model.cwdName), setup, width, paint);
	if (model.folders.length === 0) return joinDot([missingMark("none", paint), setup], paint);
	const folders = nameFolders(model.folders);
	const missing = folders
		.filter((folder) => !folder.available)
		.map((folder) => `${folder.name} ${missingMark("missing", paint)}`);
	const present = folders.filter((folder) => folder.available).map((folder) => folder.name);
	if (missing.length === 0) return fitList(present, width);
	const problems = joinDot(missing, paint);
	const room = width - visibleWidth(problems) - 3;
	return joinDot([present.length === 0 || room < 1 ? "" : fitList(present, room), problems], paint);
}

function indexValue({ tone, glyph, text, action }: IndexLine, paint: Paint): string {
	const state = `${paint.fg(tone, plainText(glyph))} ${plainText(text)}`;
	return joinDot([state, action === undefined ? "" : paint.fg("accent", plainText(action))], paint);
}

function stateRows(model: WelcomeModel, width: number, paint: Paint): string[] {
	const valueWidth = Math.max(1, width - LABEL_WIDTH);
	const row = (label: string, value: string): string => paint.fg("muted", pad(label, LABEL_WIDTH)) + value;
	return [
		row("Model", modelValue(model, paint)),
		row("Folders", folderValue(model, valueWidth, paint)),
		...(model.datasources.length === 0 ? [] : [row("Data", fitList(model.datasources.map(plainText), valueWidth))]),
		row("Index", indexValue(model.index, paint)),
	];
}

function examples(model: WelcomeModel): string[] {
	const folder = nameFolders(model.folders).find((candidate) => candidate.available)?.name;
	if (model.locale === "ko")
		return [`${folder ?? "이"} 폴더 내용을 요약해줘`, "마감일이 나오는 문서를 찾아줘", "최근에 바뀐 파일을 알려줘"];
	return [
		`Summarize what is in ${folder ?? "this folder"}`,
		"Which files mention a deadline?",
		"Which files changed most recently?",
	];
}

function exampleRows(model: WelcomeModel, paint: Paint): string[] {
	return [
		paint.fg("muted", "Try asking"),
		...examples(model).map((question) => `${paint.fg("accent", GLYPH.prompt)} ${question}`),
	];
}

function twoColumns(left: readonly string[], right: readonly string[], inner: number, paint: Paint): string[] {
	const leftWidth = Math.floor(inner / 2) - 4;
	return Array.from(
		{ length: Math.max(left.length, right.length) },
		(_, index) => `${pad(left[index] ?? "", leftWidth)} ${paint.fg("borderMuted", "│")} ${right[index] ?? ""}`,
	);
}

function urgentState(model: WelcomeModel, width: number, paint: Paint): string {
	if (model.model === undefined) return modelValue(model, paint);
	if (!model.configured || model.folders.some((folder) => !folder.available)) return folderValue(model, width, paint);
	return joinDot([indexValue(model.index, paint), modelValue(model, paint)], paint);
}

export function renderWelcome(model: WelcomeModel, width: number, rows: number, paint: Paint): string[] {
	const title = `${paint.bold(paint.fg("accent", "AutoRAG"))} ${paint.fg("muted", `v${plainText(model.version)}`)}`;
	const hint = clip(
		` ${joinDot(
			["/help commands and keys", "/ run a command", "! shell"].map((part) => paint.fg("dim", part)),
			paint,
		)}`,
		width,
	);
	if (rows < FULL_FORM_ROWS)
		return [clip(` ${title}`, width), clip(` ${urgentState(model, width - 1, paint)}`, width), hint];
	const inner = Math.min(width, FRAME_MAX_WIDTH) - 4;
	const split = width >= TWO_COLUMN_WIDTH;
	const state = stateRows(model, split ? Math.floor(inner / 2) - 4 : inner, paint);
	const asks = exampleRows(model, paint);
	const body = split ? twoColumns(state, asks, inner, paint) : [...state, "", ...asks];
	return [...frame({ title, body, width, paint }), hint];
}

export function renderLogo(width: number, rows: number, ink: LogoInk): string[] {
	if (rows < FULL_FORM_ROWS) return [];
	const room = Math.min(width, FRAME_MAX_WIDTH);
	const sizes = rows < LARGE_LOGO_ROWS ? LOGOS.slice(1) : LOGOS;
	const logo = sizes.find((lines) => Math.max(...lines.map(visibleWidth)) <= room);
	if (logo === undefined) return [];
	const left = " ".repeat(Math.floor((room - Math.max(...logo.map(visibleWidth))) / 2));
	return logo.map((line, row) => left + ink(line, row, logo.length));
}

export function createWelcome(
	read: () => WelcomeModel,
	rows: () => number,
	paint: () => Paint,
	ink: () => LogoInk,
	rowBelow: (width: number) => string | undefined = () => undefined,
): Component {
	return {
		render: (width) => {
			const logo = renderLogo(width, rows(), ink());
			const below = rowBelow(width);
			return [
				"",
				...(logo.length === 0 ? [] : [...logo, ""]),
				...renderWelcome(read(), width, rows(), paint()),
				...(below === undefined || isBlankRow(below) ? [] : [""]),
			];
		},
		invalidate: () => undefined,
	};
}
