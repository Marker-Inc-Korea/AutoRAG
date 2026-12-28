import { stripVTControlCharacters } from "node:util";
import { type Component, visibleWidth } from "@earendil-works/pi-tui";
import type { PermissionMode } from "../agent/permission-gate.ts";
import type { RouteMode } from "../agent/route-mode.ts";
import type { IndexLine } from "./contract.ts";
import { clip, GLYPH, joinDot, oneLine, type Paint, spread } from "./style.ts";

const MIN_GAP = 2;
const CONTEXT_GAP = 8;

export interface FooterModel {
	readonly mode: RouteMode;
	readonly permission: PermissionMode;
	readonly index: IndexLine;
	readonly embeddingsDown: boolean;
	readonly model?: string;
	readonly contextPercent?: number;
	readonly foreignStatuses: number;
}

interface Layout {
	readonly context: boolean;
	readonly healthyIndex: boolean;
	readonly readOnly: boolean;
	readonly model: boolean;
	readonly foreign: boolean;
	readonly action: boolean;
	readonly short: boolean;
}

const EVERYTHING: Layout = {
	context: true,
	healthyIndex: true,
	readOnly: true,
	model: true,
	foreign: true,
	action: true,
	short: false,
};

const DROPS: readonly Partial<Layout>[] = [
	{ context: false },
	{ healthyIndex: false },
	{ readOnly: false },
	{ model: false },
	{ action: false },
	{ foreign: false },
	{ short: true },
];

export function plainText(text: string): string {
	return oneLine(stripVTControlCharacters(text));
}

export function shortModelName(model: string): string {
	const plain = plainText(model);
	return plain.split("/").pop() || plain;
}

function indexSegment({ tone, glyph, text, action }: IndexLine, layout: Layout, paint: Paint): string {
	const mark = paint.fg(tone, plainText(glyph));
	if (tone === "success") {
		const count = plainText(text).split(` ${GLYPH.separator} `)[0] ?? "";
		return layout.healthyIndex ? `${mark} ${paint.fg("muted", count)}` : "";
	}
	if (layout.short) return `${mark} ${paint.fg("muted", "index")}`;
	const fix = layout.action && action !== undefined ? ` ${GLYPH.separator} ${plainText(action)}` : "";
	return `${mark} ${paint.fg("muted", plainText(text) + fix)}`;
}

function leftSegments(model: FooterModel, layout: Layout, paint: Paint): string[] {
	const readOnly = layout.readOnly ? paint.fg("muted", "read-only") : "";
	return [
		paint.fg(model.mode === "auto" ? "muted" : "accent", layout.short ? model.mode : `mode ${model.mode}`),
		model.permission === "full" ? paint.fg("warning", "full access") : readOnly,
		indexSegment(model.index, layout, paint),
		model.embeddingsDown ? paint.fg("warning", layout.short ? "emb off" : "embeddings off") : "",
		layout.foreign && model.foreignStatuses > 0 ? paint.fg("muted", `+${model.foreignStatuses}`) : "",
	].filter((segment) => segment !== "");
}

function rightText(model: FooterModel, layout: Layout, paint: Paint): string {
	const name = layout.model && model.model !== undefined ? shortModelName(model.model) : "";
	const context = layout.context && model.contextPercent !== undefined ? `${Math.round(model.contextPercent)}%` : "";
	return joinDot(
		[name, context].map((part) => (part === "" ? "" : paint.fg("muted", part))),
		paint,
	);
}

function layoutRow(model: FooterModel, layout: Layout, width: number, paint: Paint): string | undefined {
	const left = joinDot(leftSegments(model, layout, paint), paint);
	const right = rightText(model, layout, paint);
	const gap = layout.context && model.contextPercent !== undefined ? CONTEXT_GAP : MIN_GAP;
	const needed = visibleWidth(left) + (right === "" ? 0 : gap + visibleWidth(right));
	if (needed > width) return undefined;
	return right === "" ? left : spread(left, right, width);
}

export function renderFooter(model: FooterModel, width: number, paint: Paint): string {
	const inner = width - 2;
	let layout = EVERYTHING;
	for (const drop of [{}, ...DROPS]) {
		layout = { ...layout, ...drop };
		const row = layoutRow(model, layout, inner, paint);
		if (row !== undefined) return ` ${row}`;
	}
	return clip(` ${leftSegments(model, layout, paint).join(paint.fg("dim", GLYPH.separator))}`, width);
}

export function createFooter(read: () => FooterModel, paint: () => Paint): Component {
	return {
		render: (width) => [renderFooter(read(), width, paint())],
		invalidate: () => undefined,
	};
}
