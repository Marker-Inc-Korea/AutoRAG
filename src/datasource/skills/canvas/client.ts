export interface CanvasCourse {
	id: number;
	name: string;
	syllabus_body?: string;
	apply_assignment_group_weights?: boolean;
}

export interface CanvasFile {
	id: number;
	display_name: string;
	url?: string;
	size?: number;
	hidden_for_user?: boolean;
	locked_for_user?: boolean;
}

export interface CanvasConfig {
	baseUrl?: string;
	courseIds?: readonly (number | string)[];
	tokenEnv?: string;
}

export function errorText(error: unknown): string {
	return error instanceof Error ? error.message : String(error);
}

export class CanvasHttpError extends Error {
	readonly status: number;
	constructor(response: Response, path: string) {
		super(`Canvas HTTP ${response.status} ${path}`);
		this.status = response.status;
	}
}
export class CanvasClient {
	readonly origin: string;
	private readonly selected?: string[];
	private readonly token: string;
	private readonly signal?: AbortSignal;
	constructor(config: CanvasConfig, signal?: AbortSignal) {
		this.signal = signal;
		const base = new URL(config.baseUrl ?? "");
		if (
			base.username ||
			base.password ||
			base.pathname !== "/" ||
			base.search ||
			base.hash ||
			!(
				base.protocol === "https:" ||
				(base.protocol === "http:" && ["localhost", "127.0.0.1", "[::1]"].includes(base.hostname))
			)
		)
			throw new Error("Canvas requires an HTTPS origin or HTTP loopback");
		this.origin = base.origin;
		if (config.courseIds !== undefined) {
			if (
				!Array.isArray(config.courseIds) ||
				!config.courseIds.length ||
				!config.courseIds.every((id) => /^[1-9]\d*$/.test(String(id)))
			)
				throw new Error("Invalid connector.courseIds");
			this.selected = [...new Set(config.courseIds.map(String))];
		}
		const key = config.tokenEnv ?? "CANVAS_TOKEN";
		this.token = process.env[key] ?? "";
		if (!this.token) throw new Error(`Set the local token environment variable ${key}`);
	}

	async courseIds(): Promise<string[]> {
		if (this.selected) return this.selected;
		const ids = new Set<string>();
		for await (const course of this.list<CanvasCourse>(
			"/api/v1/courses?enrollment_type=student&enrollment_state=active",
		)) {
			if (!/^[1-9]\d*$/.test(String(course.id))) throw new Error("Invalid enrolled course ID");
			ids.add(String(course.id));
		}
		return [...ids];
	}

	private request(url: URL, authenticated: boolean): Promise<Response> {
		const timeout = AbortSignal.timeout(20000);
		return fetch(url, {
			headers: authenticated ? { Authorization: `Bearer ${this.token}` } : {},
			redirect: "manual",
			signal: this.signal ? AbortSignal.any([this.signal, timeout]) : timeout,
		});
	}

	private async api(path: string): Promise<Response> {
		const url = new URL(path, this.origin);
		if (url.origin !== this.origin || !url.pathname.startsWith("/api/v1/") || url.username || url.password)
			throw new Error("Invalid Canvas API link");
		const response = await this.request(url, true);
		if (!response.ok) throw new CanvasHttpError(response, url.pathname);
		return response;
	}

	async get<T>(path: string): Promise<T> {
		return (await this.api(path)).json() as Promise<T>;
	}

	async *list<T>(path: string): AsyncGenerator<T> {
		let next = new URL(path, this.origin);
		next.searchParams.set("per_page", "100");
		const seen = new Set<string>();
		const endpoint = next.pathname;
		for (;;) {
			if (seen.has(next.href)) throw new Error("Canvas repeated a pagination link");
			seen.add(next.href);
			const response = await this.api(next.href);
			const rows: unknown = await response.json();
			if (!Array.isArray(rows)) throw new Error("Invalid Canvas list");
			yield* rows as T[];
			const link = response.headers.get("link")?.match(/<([^>]+)>\s*;\s*rel="?next"?(?:\s*[,;]|$)/i)?.[1];
			if (!link) return;
			next = new URL(link, next);
			if (next.pathname !== endpoint) throw new Error("Canvas pagination left the selected endpoint");
		}
	}

	async download(file: CanvasFile): Promise<Uint8Array> {
		const limit = 32 * 1024 * 1024;
		if (!file.url || (file.size ?? 0) > limit) throw new Error("Missing download or file exceeds 32 MiB");
		let url = new URL(file.url, this.origin);
		for (let hop = 0; hop < 6; hop++) {
			if (url.username || url.password || (url.protocol !== "https:" && url.origin !== this.origin))
				throw new Error("Invalid download target");
			const response = await this.request(url, url.origin === this.origin);
			if ([301, 302, 303, 307, 308].includes(response.status)) {
				const location = response.headers.get("location");
				await response.body?.cancel();
				if (!location) break;
				url = new URL(location, url);
				continue;
			}
			if (!response.ok || !response.body) throw new Error(`Download HTTP ${response.status}`);
			const reader = response.body.getReader();
			const chunks: Uint8Array[] = [];
			let size = 0;
			for (;;) {
				const { done, value } = await reader.read();
				if (done) break;
				size += value.length;
				if (size > limit) {
					await reader.cancel();
					throw new Error("File exceeds 32 MiB");
				}
				chunks.push(value);
			}
			return Buffer.concat(chunks, size);
		}
		throw new Error("Invalid download redirect chain");
	}
}
