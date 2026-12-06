import type { ExtensionAPI, ExtensionFactory, SessionEntry } from "@earendil-works/pi-coding-agent";
import { type Static, Type } from "typebox";
import { Value } from "typebox/value";

export const USER_REQUEST_ENTRY_TYPE = "autorag.user-request";

export type UserRequestKind = "request" | "steer";

export interface UserRequest {
	readonly text: string;
	readonly kind: UserRequestKind;
}

const userRequestSchema = Type.Object({
	text: Type.String({ minLength: 1 }),
	kind: Type.Union([Type.Literal("request"), Type.Literal("steer")]),
});

type SaveEntry = (request: UserRequest) => void;

export class UserRequestLog {
	private items: UserRequest[] = [];
	private save: SaveEntry | undefined;

	record(text: string, kind: UserRequestKind = "request"): void {
		if (text.trim().length === 0) return;
		const request: UserRequest = { text, kind };
		this.items.push(request);
		this.save?.(request);
	}

	entries(): readonly UserRequest[] {
		return this.items;
	}

	reset(): void {
		this.items = [];
	}

	restore(requests: readonly UserRequest[]): void {
		this.items = [...requests];
	}

	attach(save: SaveEntry): () => void {
		this.save = save;
		return () => {
			if (this.save === save) this.save = undefined;
		};
	}
}

type SavedRequest = Static<typeof userRequestSchema>;

function savedRequests(session: { getBranch(): SessionEntry[] }): UserRequest[] {
	const out: UserRequest[] = [];
	for (const entry of session.getBranch()) {
		if (entry.type !== "custom" || entry.customType !== USER_REQUEST_ENTRY_TYPE) continue;
		if (!Value.Check(userRequestSchema, entry.data)) continue;
		const saved: SavedRequest = entry.data;
		out.push({ text: saved.text, kind: saved.kind });
	}
	return out;
}

export function createUserRequestPersistence(log: UserRequestLog): ExtensionFactory {
	return (pi: ExtensionAPI) => {
		const restore = (_event: unknown, ctx: { sessionManager: { getBranch(): SessionEntry[] } }): void => {
			log.restore(savedRequests(ctx.sessionManager));
		};
		let detach: (() => void) | undefined;
		pi.on("session_start", (event, ctx) => {
			restore(event, ctx);
			detach?.();
			detach = log.attach((request) =>
				pi.appendEntry(USER_REQUEST_ENTRY_TYPE, { text: request.text, kind: request.kind }),
			);
		});
		pi.on("session_tree", restore);
		pi.on("session_shutdown", () => {
			detach?.();
			detach = undefined;
		});
	};
}

const CORRECTION_LABEL = "(correction while the agent was working) ";

function pluralMessages(count: number): string {
	return `${count} earlier message${count === 1 ? "" : "s"} omitted`;
}

export function cutMiddle(text: string, max: number): string {
	if (text.length <= max) return text;
	const marker = (omitted: number) => ` [...${omitted} characters omitted...] `;
	const keep = max - marker(text.length).length;
	if (keep <= 0) return text.slice(0, max);
	const head = Math.ceil(keep / 2);
	const tail = keep - head;
	return `${text.slice(0, head)}${marker(text.length - keep)}${tail === 0 ? "" : text.slice(-tail)}`;
}

export function renderUserRequests(requests: readonly UserRequest[], maxChars: number): string {
	if (requests.length === 0) return "(no user message available)";
	const lines = requests.map(
		(request, index) => `[${index + 1}] ${request.kind === "steer" ? CORRECTION_LABEL : ""}${request.text}`,
	);
	const whole = lines.join("\n");
	if (whole.length <= maxChars) return whole;

	const first = lines[0] as string;
	const rest = lines.slice(1);
	const marker = (omitted: number) => `[${pluralMessages(omitted)}]`;
	for (let keep = rest.length; keep >= 1; keep--) {
		const tail = rest.slice(rest.length - keep);
		const omitted = rest.length - keep;
		const text = [first, ...(omitted > 0 ? [marker(omitted)] : []), ...tail].join("\n");
		if (text.length <= maxChars) return text;
	}
	if (rest.length === 0) return cutMiddle(first, maxChars);
	const omitted = rest.length - 1;
	const gap = omitted > 0 ? `\n${marker(omitted)}\n` : "\n";
	const room = Math.max(0, maxChars - gap.length);
	const half = Math.floor(room / 2);
	return `${cutMiddle(first, half)}${gap}${cutMiddle(rest[rest.length - 1] as string, room - half)}`;
}
