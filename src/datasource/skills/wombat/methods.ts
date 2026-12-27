import { publishedAtFrom } from "../../../retrieval/time-window.ts";
import type {
	RetrievalMethod,
	RetrievalMethodDescriptor,
	RetrievalOptions,
	RetrievalResult,
} from "../../../retrieval/types.ts";
import { datasourceCliError } from "../../errors.ts";
import { datasourceSourcePath, matchesDatasourceScope } from "../../scope.ts";
import type { WombatSearchClient } from "./client.ts";
import type { WombatSearchHit, WombatSearchMode } from "./types.ts";

export const WOMBAT_MODES: readonly WombatSearchMode[] = ["keyword", "semantic", "hybrid"];

const METHOD_TYPE: Readonly<Record<WombatSearchMode, "bm25" | "vector" | "hybrid">> = {
	keyword: "bm25",
	semantic: "vector",
	hybrid: "hybrid",
};

export class WombatMethod implements RetrievalMethod {
	private readonly client: WombatSearchClient;
	private readonly mode: WombatSearchMode;
	private readonly instanceId: string;
	private readonly tags: readonly string[];
	private readonly agents: readonly string[] | undefined;

	constructor(
		client: WombatSearchClient,
		mode: WombatSearchMode,
		instanceId: string,
		tags: readonly string[],
		agents?: readonly string[],
	) {
		this.client = client;
		this.mode = mode;
		this.instanceId = instanceId;
		this.tags = tags;
		this.agents = agents;
	}

	describe(): RetrievalMethodDescriptor {
		return {
			name: `wombat-${this.mode}`,
			type: METHOD_TYPE[this.mode],
			description: `${this.mode} retrieval over coding-agent session conversations via the external wombat CLI`,
			status: "active",
			capabilities: ["coding-agent", this.mode, "scoped", "external-cli", "path-opaque-sources"],
			datasourceId: "wombat",
			tags: this.tags,
		};
	}

	async retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		if (!query.trim()) return [];
		const topK = options.topK ?? 20;
		const agents = this.effectiveAgents(options.filters?.agents);
		if (agents !== undefined && agents.length === 0) return [];
		const result = await this.client.search(this.mode, query, {
			topK,
			...(agents === undefined ? {} : { agents }),
			signal: options.signal,
		});
		if (!result.ok) throw datasourceCliError("wombat", `search --mode ${this.mode}`, result);
		return result.hits
			.filter((hit) => {
				if (agents !== undefined && !agents.includes(hit.agent)) return false;
				return matchesDatasourceScope(datasourceSourcePath("wombat", this.instanceId, hit.chunkId), options.scope);
			})
			.map((hit) => ({
				id: `wombat:${this.instanceId}:${hit.chunkId}`,
				content: `${sessionLabel(hit)}\n${hit.snippet}`,
				source: datasourceSourcePath("wombat", this.instanceId, hit.chunkId),
				score: hit.score,
				metadata: {
					method: `wombat-${this.mode}`,
					datasourceId: "wombat",
					instanceId: this.instanceId,
					mode: this.mode,
					chunkId: hit.chunkId,
					agent: hit.agent,
					sessionId: hit.sessionId,
					sessionKey: hit.catalogKey,
					title: hit.title,
					cwd: hit.cwd,
					sessionPath: hit.sourcePath,
					startTurn: hit.startTurn,
					endTurn: hit.endTurn,
					startedAt: hit.startedAt,
					endedAt: hit.endedAt,
					...publishedAtFrom(hit.startedAt),
				},
			}))
			.slice(0, topK);
	}

	private effectiveAgents(chosen: readonly string[] | undefined): readonly string[] | undefined {
		if (chosen === undefined || chosen.length === 0) return this.agents;
		return this.agents === undefined ? chosen : chosen.filter((agent) => this.agents?.includes(agent) === true);
	}
}

function oneLine(value: string): string {
	return value.replace(/\s+/gu, " ").trim();
}

function formatHitTimestamp(value: string | undefined): string | undefined {
	if (value === undefined) return undefined;
	const trimmed = oneLine(value);
	if (trimmed.length === 0) return undefined;
	const isoMatch = /^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2})(?::\d{2}(?:\.\d+)?)?(Z|[+-]\d{2}:\d{2})?$/u.exec(trimmed);
	if (isoMatch) {
		const [, date, time, tz] = isoMatch;
		const zone = tz === "Z" ? " UTC" : tz ? ` ${tz}` : "";
		return `${date} ${time}${zone}`;
	}
	return trimmed;
}

function sessionLabel(hit: WombatSearchHit): string {
	const turns =
		hit.startTurn === undefined
			? undefined
			: hit.endTurn === undefined || hit.endTurn === hit.startTurn
				? `turn ${hit.startTurn}`
				: `turns ${hit.startTurn}-${hit.endTurn}`;
	const parts = [
		oneLine(hit.catalogKey),
		turns,
		formatHitTimestamp(hit.startedAt),
		hit.title.length === 0 ? undefined : oneLine(hit.title),
		hit.cwd === undefined ? undefined : oneLine(hit.cwd),
	].filter((part): part is string => part !== undefined && part.length > 0);
	return `[${parts.join(" | ")}]`;
}
