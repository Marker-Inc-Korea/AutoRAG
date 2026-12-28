import type { ExtensionContext } from "@earendil-works/pi-coding-agent";
import { type Component, KeybindingsManager, TUI_KEYBINDINGS, visibleWidth } from "@earendil-works/pi-tui";
import type { AnswerSources } from "../../src/tui/contract.ts";
import type { SourceRef } from "../../src/tui/source-ref.ts";
import type { Paint } from "../../src/tui/style.ts";

export const KEY = {
	up: "\u001b[A",
	down: "\u001b[B",
	right: "\u001b[C",
	left: "\u001b[D",
	pageUp: "\u001b[5~",
	pageDown: "\u001b[6~",
	enter: "\r",
	escape: "\u001b",
} as const;

export const plain: Paint = {
	fg: (_color, text) => text,
	bg: (_color, text) => text,
	bold: (text) => text,
};

export interface OpenPanel {
	render(width?: number): string[];
	press(...keys: string[]): void;
	readonly closed: boolean;
}

export function createPanelContext(size: { rows: number } = { rows: 40 }) {
	const panels: OpenPanel[] = [];
	const notices: { message: string; type?: string }[] = [];
	const typed: string[] = [];
	const counts = { newSession: 0, shutdown: 0, renders: 0 };
	const ctx = {
		mode: "tui",
		hasUI: true,
		cwd: "/work",
		ui: {
			theme: plain,
			pasteToEditor: (text: string) => void typed.push(text),
			notify: (message: string, type?: string) => {
				notices.push({ message, type });
			},
			custom: (factory: (...args: unknown[]) => Component) =>
				new Promise<unknown>((resolve) => {
					let closed = false;
					const tui = {
						terminal: size,
						requestRender: () => {
							counts.renders++;
						},
					};
					const component = factory(tui, plain, new KeybindingsManager(TUI_KEYBINDINGS), (value: unknown) => {
						closed = true;
						resolve(value);
					});
					panels.push({
						render: (width = 80) => [...component.render(width)],
						press: (...keys) => {
							for (const key of keys) component.handleInput?.(key);
						},
						get closed() {
							return closed;
						},
					});
				}),
		},
		newSession: async () => {
			counts.newSession++;
			return { cancelled: false };
		},
		shutdown: () => {
			counts.shutdown++;
		},
	};
	return { ctx: ctx as unknown as ExtensionContext, panels, notices, counts, size, typed };
}

export function overflowing(rows: readonly string[], width: number): string[] {
	return rows.filter((row) => visibleWidth(row) > width);
}

export async function settle(): Promise<void> {
	for (let turn = 0; turn < 5; turn++) await Promise.resolve();
	await new Promise((resolve) => setImmediate(resolve));
}

export function answer(overrides: Partial<AnswerSources> = {}): AnswerSources {
	return {
		question: "임대차 계약의 해지 통보 기간은?",
		cited: [
			{
				number: 1,
				source: "/work/docs/lease.md",
				locations: [{ lineStart: 12, lineEnd: 18, section: "해지", excerpt: "제12조 서면으로 통보하여야 한다." }],
			},
			{ number: 2, source: "/kakao/default/chunks/482", locations: [{ excerpt: "ANSWER-TWO" }] },
		],
		checked: ["/work/docs/a.txt", "/work/docs/b.txt", "/work/docs/c.txt"],
		removed: 0,
		elapsedMs: 14_000,
		...overrides,
	};
}

export function refOf(source: string): SourceRef {
	if (source.startsWith("/kakao/")) return { kind: "datasource", title: "KakaoTalk", detail: "message 482" };
	return { kind: "file", title: source.split("/").pop() ?? source, url: `file://${source}` };
}
