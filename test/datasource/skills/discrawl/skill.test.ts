import { describe, expect, it, vi } from "vitest";
import { AliasedDatasourceSkill } from "../../../../src/datasource/aliased-skill.ts";
import { DescribedDatasourceSkill } from "../../../../src/datasource/described-skill.ts";
import { indexWithRetry } from "../../../../src/datasource/retry.ts";
import { discordDescriptor } from "../../../../src/datasource/sidecar/descriptors.ts";
import type { DiscordAttachmentSyncer } from "../../../../src/datasource/skills/discrawl/attachments.ts";
import { DiscrawlSkill, type DiscrawlSkillClient } from "../../../../src/datasource/skills/discrawl/skill.ts";
import type {
	DiscrawlDoctorResult,
	DiscrawlEmbedResult,
	DiscrawlSearchHit,
	DiscrawlSearchResult,
	DiscrawlSyncResult,
} from "../../../../src/datasource/skills/discrawl/types.ts";
import { DEFAULT_DISCRAWL_EMBEDDING_MODEL } from "../../../../src/datasource/skills/discrawl/types.ts";

function okDoctor(overrides: Partial<Record<string, unknown>> = {}): DiscrawlDoctorResult {
	return {
		ok: true,
		stdout: "",
		stderr: "",
		code: 0,
		data: {
			ready: true,
			configOk: true,
			databaseOk: true,
			ftsOk: true,
			embeddingsOk: true,
			...overrides,
		} as DiscrawlDoctorResult extends { data: infer D } ? D : never,
	};
}

function okSync(messages: number): DiscrawlSyncResult {
	return { ok: true, stdout: "", stderr: "", code: 0, data: { messages, guilds: 1, channels: 2 } };
}

function okEmbed(failed = 0): DiscrawlEmbedResult {
	return {
		ok: true,
		stdout: "",
		stderr: "",
		code: 0,
		data: { processed: 10, succeeded: 10 - failed, failed, remainingBacklog: 0 },
	};
}

function okSearch(hits: readonly DiscrawlSearchHit[]): DiscrawlSearchResult {
	return { ok: true, hits, data: { hits }, stdout: "", stderr: "", code: 0 };
}

class StubClient {
	public doctorResult: DiscrawlDoctorResult = okDoctor();
	public syncResult: DiscrawlSyncResult = okSync(5);
	public embedResult: DiscrawlEmbedResult = okEmbed();
	public searchResult: DiscrawlSearchResult = okSearch([]);
	public searchCalls: { mode: string; query: string }[] = [];
	public embedCalled = false;
	public embedRebuild = false;
	public prepareResult = false;

	async doctor(): Promise<DiscrawlDoctorResult> {
		return this.doctorResult;
	}
	async sync(): Promise<DiscrawlSyncResult> {
		return this.syncResult;
	}
	async embed(_limit?: number, rebuild = false): Promise<DiscrawlEmbedResult> {
		this.embedCalled = true;
		this.embedRebuild = rebuild;
		return this.embedResult;
	}
	async prepareEmbeddings(): Promise<boolean> {
		return this.prepareResult;
	}
	async search(mode: string, query: string): Promise<DiscrawlSearchResult> {
		this.searchCalls.push({ mode, query });
		return this.searchResult;
	}
}

function asClient(stub: StubClient): DiscrawlSkillClient {
	return stub as unknown as DiscrawlSkillClient;
}

function indexClient() {
	return {
		doctor: vi.fn<DiscrawlSkillClient["doctor"]>().mockResolvedValue(okDoctor()),
		sync: vi.fn<DiscrawlSkillClient["sync"]>().mockResolvedValue(okSync(5)),
		embed: vi.fn<DiscrawlSkillClient["embed"]>().mockResolvedValue(okEmbed()),
		search: vi.fn<DiscrawlSkillClient["search"]>().mockRejectedValue(new Error("Indexing must not search")),
		status: vi
			.fn<NonNullable<DiscrawlSkillClient["status"]>>()
			.mockRejectedValue(new Error("Indexing must not discover the sidecar archive")),
	} satisfies DiscrawlSkillClient;
}

const HITS: readonly DiscrawlSearchHit[] = [
	{
		messageId: "1513467741523415161",
		content: "공금 장부 잔액은 27,136원입니다",
		score: 0.87,
		channelName: "general",
		guildId: "1512354544628011068",
		authorName: "리누스형",
		timestamp: "2026-08-11T10:50:30Z",
	},
];

describe("DiscrawlSkill descriptor", () => {
	it("publishes discord id, archive type, and external-cli capabilities", () => {
		const descriptor = new DiscrawlSkill({ client: asClient(new StubClient()) }).describe();
		expect(descriptor).toMatchObject({
			id: "discord",
			name: "discord",
			type: "discord-archive",
			instanceId: "default",
			requiresExternalCli: true,
		});
		expect(descriptor.capabilities).toEqual(expect.arrayContaining(["fts5", "semantic", "hybrid", "incremental"]));
	});

	it("honors a custom instance id and tags", () => {
		const descriptor = new DiscrawlSkill({
			client: asClient(new StubClient()),
			instanceId: "guild-1",
			tags: ["discord", "internal"],
		}).describe();
		expect(descriptor).toMatchObject({ instanceId: "guild-1", tags: ["discord", "internal"] });
	});
});

describe("DiscrawlSkill index", () => {
	it("runs doctor then sync then embed and reports synced message count", async () => {
		const stub = new StubClient();
		const result = await new DiscrawlSkill({ client: asClient(stub) }).index();
		expect(result).toMatchObject({ ok: true, skill: "discord", chunkCount: 5 });
		expect(stub.embedCalled).toBe(true);
	});

	it("forwards the refresh signal to native stages without opening the enabled sidecar", async () => {
		const client = indexClient();
		const signal = new AbortController().signal;
		const skill = new DiscrawlSkill({
			client,
			embedLimit: 7,
			sidecar: { descriptor: discordDescriptor, sidecarDbPath: "unused-sidecar.sqlite" },
		});
		try {
			await expect(skill.index({ signal })).resolves.toMatchObject({ ok: true, chunkCount: 5 });
			expect(client.doctor.mock.calls).toEqual([[signal]]);
			expect(client.sync.mock.calls).toEqual([[signal]]);
			expect(client.embed.mock.calls).toEqual([[7, false, signal]]);
			expect(client.status).not.toHaveBeenCalled();
			expect(client.search).not.toHaveBeenCalled();
		} finally {
			skill.close();
		}
	});

	it("preserves a sync cancellation through datasource wrappers without retrying or embedding", async () => {
		const client = indexClient();
		const controller = new AbortController();
		const reason = new Error("refresh cancelled by caller");
		client.sync.mockImplementation(async () => {
			controller.abort(reason);
			return { ok: false, reason: "aborted", stdout: "", stderr: "discrawl process stopped", code: null };
		});
		const skill = new DiscrawlSkill({
			client,
			sidecar: { descriptor: discordDescriptor, sidecarDbPath: "unused-sidecar.sqlite" },
		});
		const wrapped = new DescribedDatasourceSkill(
			new AliasedDatasourceSkill(skill, { alias: "work-discord" }),
			"Work Discord",
		);
		const sleep = vi.fn<(ms: number) => Promise<void>>().mockResolvedValue(undefined);
		try {
			await expect(indexWithRetry(wrapped, { sleep }, controller.signal)).rejects.toBe(reason);
			expect(client.doctor.mock.calls).toEqual([[controller.signal]]);
			expect(client.sync.mock.calls).toEqual([[controller.signal]]);
			expect(client.embed).not.toHaveBeenCalled();
			expect(client.status).not.toHaveBeenCalled();
			expect(client.search).not.toHaveBeenCalled();
			expect(sleep).not.toHaveBeenCalled();
		} finally {
			skill.close();
		}
	});

	it("skips embed and warns when embeddings are not configured", async () => {
		const stub = new StubClient();
		stub.doctorResult = okDoctor({ embeddingsOk: false });
		const result = await new DiscrawlSkill({ client: asClient(stub) }).index();
		expect(result.ok).toBe(true);
		expect(stub.embedCalled).toBe(false);
		expect(result.diagnostics.some((d) => d.message.includes("embeddings are not configured"))).toBe(true);
	});

	it("fails when the archive database is not ready", async () => {
		const stub = new StubClient();
		stub.doctorResult = okDoctor({ databaseOk: false });
		expect(await new DiscrawlSkill({ client: asClient(stub) }).index()).toMatchObject({
			ok: false,
			code: "datasource-unavailable",
		});

		stub.doctorResult = okDoctor({ databaseOk: false, metadata: { database: "error" } });
		expect(await new DiscrawlSkill({ client: asClient(stub) }).index()).toMatchObject({
			ok: false,
			code: "datasource-unavailable",
		});
	});

	it("bootstraps via sync when doctor reports database=not found", async () => {
		const client = indexClient();
		client.doctor.mockResolvedValue(
			okDoctor({
				ready: false,
				databaseOk: false,
				ftsOk: false,
				embeddingsOk: true,
				metadata: { database: "not found", desktop_cache: "ok" },
			}),
		);
		const result = await new DiscrawlSkill({ client }).index();
		expect(result).toMatchObject({ ok: true, skill: "discord", chunkCount: 5 });
		expect(client.sync).toHaveBeenCalledTimes(1);
		expect(client.embed).toHaveBeenCalledTimes(1);
	});

	it("surfaces sync failure when bootstrapping from database=not found fails", async () => {
		const client = indexClient();
		client.doctor.mockResolvedValue(
			okDoctor({
				ready: false,
				databaseOk: false,
				ftsOk: false,
				metadata: { database: "not found", desktop_cache: "ok" },
			}),
		);
		client.sync.mockResolvedValue({
			ok: false,
			reason: "nonzero-exit",
			stdout: "",
			stderr: "wiretap failed",
			code: 1,
		});
		const result = await new DiscrawlSkill({ client }).index();
		expect(result).toMatchObject({ ok: false, code: "datasource-index-failed" });
		expect(client.sync).toHaveBeenCalledTimes(1);
		expect(client.embed).not.toHaveBeenCalled();
	});

	it("maps a missing binary to datasource-unavailable instead of throwing", async () => {
		const stub = new StubClient();
		stub.doctorResult = { ok: false, reason: "binary-missing", stdout: "", stderr: "", code: null };
		expect(await new DiscrawlSkill({ client: asClient(stub) }).index()).toMatchObject({
			ok: false,
			code: "datasource-unavailable",
		});
	});

	it("maps a rejected user token to permission-denied", async () => {
		const stub = new StubClient();
		stub.doctorResult = {
			ok: false,
			reason: "user-token-rejected",
			stdout: "",
			stderr: "",
			code: null,
			violatingKey: "DISCORD_USER_TOKEN",
		};
		expect(await new DiscrawlSkill({ client: asClient(stub) }).index()).toMatchObject({
			ok: false,
			code: "datasource-permission-denied",
		});
	});

	it("warns when an English-only embedding model is configured", async () => {
		const stub = new StubClient();
		const result = await new DiscrawlSkill({
			client: asClient(stub),
			embeddingModel: "nomic-embed-text",
		}).index();
		expect(result.ok).toBe(true);
		const warning = result.diagnostics.find((d) => d.message.includes("English-only"));
		expect(warning).toBeDefined();
		expect(warning?.message).toContain(DEFAULT_DISCRAWL_EMBEDDING_MODEL);
	});

	it("warns for the actual English-only model reported by doctor", async () => {
		const stub = new StubClient();
		stub.doctorResult = okDoctor({ embeddingModel: "nomic-embed-text" });
		const result = await new DiscrawlSkill({ client: asClient(stub) }).index();

		expect(result.ok).toBe(true);
		expect(result.diagnostics.some((d) => d.message.includes('"nomic-embed-text" is English-only'))).toBe(true);
	});

	it("does not warn for a multilingual embedding model", async () => {
		const result = await new DiscrawlSkill({
			client: asClient(new StubClient()),
			embeddingModel: "qwen3-embedding-0.6b",
		}).index();
		expect(result.diagnostics.some((d) => d.message.includes("English-only"))).toBe(false);
	});

	it("reports an empty sync as an info diagnostic", async () => {
		const stub = new StubClient();
		stub.syncResult = okSync(0);
		const result = await new DiscrawlSkill({ client: asClient(stub) }).index();
		expect(result.ok).toBe(true);
		expect(result.diagnostics.some((d) => d.code === "datasource-empty")).toBe(true);
	});

	it("rebuilds native embeddings after a runtime identity change", async () => {
		const stub = new StubClient();
		stub.prepareResult = true;
		const result = await new DiscrawlSkill({ client: asClient(stub) }).index();
		expect(result.ok).toBe(true);
		expect(stub.embedRebuild).toBe(true);
	});

	it("degrades a failed embed pass to a warning without failing the index", async () => {
		const stub = new StubClient();
		stub.embedResult = { ok: false, reason: "nonzero-exit", stdout: "", stderr: "", code: 1 };
		const result = await new DiscrawlSkill({ client: asClient(stub) }).index();
		expect(result.ok).toBe(true);
		expect(result.diagnostics.some((d) => d.message.includes("discrawl embed failed"))).toBe(true);
	});

	it("downloads attachments after a successful import and reports the counts", async () => {
		const calls: boolean[] = [];
		const attachments: DiscordAttachmentSyncer = {
			root: "/attachments",
			sync: async (options) => {
				calls.push(options.download);
				return {
					ok: true,
					root: "/attachments",
					statusPath: "/attachments/download-status.json",
					summary: {
						total: 3,
						downloaded: 2,
						notDownloaded: 0,
						changed: 0,
						missing: 0,
						failed: 1,
						skipped: 0,
						downloadable: 1,
						expired: 0,
					},
					run: { attempted: 3, fetched: 2, failed: 1, skipped: 0, bytes: 42 },
					records: [],
				};
			},
		};
		const result = await new DiscrawlSkill({ client: asClient(new StubClient()), attachments }).index();
		expect(calls).toEqual([true]);
		expect(result.ok).toBe(true);
		const diagnostic = result.diagnostics.find((d) => d.message.startsWith("attachments:"));
		expect(diagnostic).toMatchObject({ severity: "warning" });
		expect(diagnostic?.message).toContain("fetched=2 failed=1");
		expect(diagnostic?.message).not.toContain("/attachments");
	});

	it("keeps the index ok when the attachment download throws", async () => {
		const attachments: DiscordAttachmentSyncer = {
			root: "/attachments",
			sync: async () => {
				throw new Error("disk full");
			},
		};
		const result = await new DiscrawlSkill({ client: asClient(new StubClient()), attachments }).index();
		expect(result).toMatchObject({ ok: true, chunkCount: 5 });
		expect(result.diagnostics.some((d) => d.message === "attachment download failed: disk full")).toBe(true);
	});

	it("does not download attachments when the import failed", async () => {
		const stub = new StubClient();
		stub.syncResult = { ok: false, reason: "nonzero-exit", stdout: "", stderr: "", code: 1 };
		let called = false;
		const attachments: DiscordAttachmentSyncer = {
			root: "/attachments",
			sync: async () => {
				called = true;
				throw new Error("unreachable");
			},
		};
		expect((await new DiscrawlSkill({ client: asClient(stub), attachments }).index()).ok).toBe(false);
		expect(called).toBe(false);
	});
});

describe("DiscrawlSkill retrieval methods", () => {
	it("registers only the hybrid method by default", () => {
		const names = new DiscrawlSkill({ client: asClient(new StubClient()) })
			.retrievalMethods()
			.map((m) => m.describe().name);
		expect(names).toEqual(["discord-hybrid"]);
	});

	it("honors an explicit fts default mode by running that mode alone", () => {
		const names = new DiscrawlSkill({ client: asClient(new StubClient()), defaultMode: "fts" })
			.retrievalMethods()
			.map((m) => m.describe().name);
		expect(names).toEqual(["discord-fts"]);
	});

	it("honors an explicit semantic default mode by running that mode alone", () => {
		const names = new DiscrawlSkill({ client: asClient(new StubClient()), defaultMode: "semantic" })
			.retrievalMethods()
			.map((m) => m.describe().name);
		expect(names).toEqual(["discord-semantic"]);
	});

	it("issues exactly one discrawl search per query, falling back to fts inside the hybrid call", async () => {
		const stub = new StubClient();
		stub.searchResult = okSearch(HITS);
		const methods = new DiscrawlSkill({ client: asClient(stub), instanceId: "guild-1" }).retrievalMethods();
		await Promise.all(methods.map((m) => m.retrieve("공금", { topK: 5 })));
		expect(stub.searchCalls).toHaveLength(1);
	});

	it("maps hits to traceable /discord sources with guild and channel metadata", async () => {
		const stub = new StubClient();
		stub.searchResult = okSearch(HITS);
		const skill = new DiscrawlSkill({ client: asClient(stub), instanceId: "guild-1" });
		const [hybrid] = skill.retrievalMethods();
		const results = await hybrid?.retrieve("공금 잔액", { topK: 5 });
		expect(results?.[0]?.source).toBe("/discord/guild-1/chunks/1513467741523415161");
		expect(results?.[0]?.metadata).toMatchObject({
			datasourceId: "discord",
			channelName: "general",
			authorName: "리누스형",
			mode: "hybrid",
			publishedAt: Date.UTC(2026, 7, 11, 10, 50, 30),
		});
	});

	it("falls back to FTS with a machine-readable semantic diagnostic", async () => {
		const stub = new StubClient();
		stub.searchResult = { ok: false, reason: "nonzero-exit", stdout: "", stderr: "", code: 1 };
		const original = stub.search.bind(stub);
		stub.search = async (mode: string, query: string) => {
			if (mode === "fts") return okSearch(HITS);
			return original(mode, query);
		};
		const [hybrid] = new DiscrawlSkill({ client: asClient(stub) }).retrievalMethods();
		const results = await hybrid?.retrieve("anything", { topK: 5 });
		expect(results).toHaveLength(1);
		expect(results[0]?.id).toBe("discord:default:1513467741523415161");
		expect(results[0]?.metadata.diagnostic).toBe("semantic-unavailable");
	});

	it("surfaces the CLI failure after the hybrid fallback also fails", async () => {
		const stub = new StubClient();
		stub.searchResult = { ok: false, reason: "nonzero-exit", stdout: "", stderr: "discrawl: db locked", code: 1 };
		const [hybrid] = new DiscrawlSkill({ client: asClient(stub) }).retrievalMethods();
		await expect(hybrid?.retrieve("anything", { topK: 5 })).rejects.toThrow(
			"discord search --mode fts failed (nonzero-exit, exit code 1): discrawl: db locked",
		);
	});

	it("skips the CLI entirely for an empty query", async () => {
		const stub = new StubClient();
		const [hybrid] = new DiscrawlSkill({ client: asClient(stub) }).retrievalMethods();
		await expect(hybrid?.retrieve("   ", { topK: 5 })).resolves.toEqual([]);
		expect(stub.searchCalls).toHaveLength(0);
	});

	it("drops hits outside the requested scope", async () => {
		const stub = new StubClient();
		stub.searchResult = okSearch(HITS);
		const [hybrid] = new DiscrawlSkill({ client: asClient(stub), instanceId: "guild-1" }).retrievalMethods();
		const results = await hybrid?.retrieve("공금", { topK: 5, scope: "/discord/other-guild" });
		expect(results).toEqual([]);
	});

	it("keeps hits inside an allowed scope", async () => {
		const stub = new StubClient();
		stub.searchResult = okSearch(HITS);
		const [hybrid] = new DiscrawlSkill({ client: asClient(stub), instanceId: "guild-1" }).retrievalMethods();
		const results = await hybrid?.retrieve("공금", { topK: 5, scope: "/discord/guild-1/**" });
		expect(results).toHaveLength(1);
	});
});
describe("DiscrawlSkill manifest", () => {
	it("keeps hybrid default, FTS caveat, and time-based commands documented", () => {
		const manifest = new DiscrawlSkill({ client: asClient(new StubClient()) }).skillManifest();
		expect(manifest.content).toContain("discrawl --json messages --since <RFC3339>");
		expect(manifest.content).toContain("discrawl --json messages --since 1970-01-01T00:00:00Z --last 20");
		expect(manifest.content).toContain("discrawl --json messages --hours 24");
		expect(manifest.content).toContain("--dm");
		expect(manifest.content).not.toContain("/Users/");
	});
});
