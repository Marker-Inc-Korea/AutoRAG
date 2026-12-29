import { neutralise } from "./style.ts";

const PASTE = /^\u001b\[200~([\s\S]*?)\u001b\[201~$/u;

export function typedText(data: string): string | undefined {
	const text = PASTE.exec(data)?.[1] ?? data;
	if (text !== data) return text.trim() === "" ? undefined : text;
	return text.trim() === "" || /\p{Cc}/u.test(text) || neutralise(text) === "" ? undefined : text;
}
