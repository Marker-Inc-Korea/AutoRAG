import { randomUUID } from "node:crypto";
import {
	existsSync,
	mkdirSync,
	mkdtempSync,
	readFileSync,
	realpathSync,
	rmSync,
	symlinkSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { type FauxResponseStep, fauxAssistantMessage, fauxToolCall } from "@earendil-works/pi-ai";
import { registerFauxProvider } from "@earendil-works/pi-ai/compat";
import type { AgentSession, ExtensionFactory } from "@earendil-works/pi-coding-agent";
import { type JevBackend, MockBackend } from "jev-use";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AutoRAGAgent, type AutoRAGAgentOptions, type AutoRAGInteractiveOptions } from "../../src/agent/agent.ts";
import { CITATION_QUESTION_ID_PREFIX } from "../../src/agent/citation-relevance.ts";
import { resolveSessionPath } from "../../src/agent/pi-session.ts";
import { DECOMPOSE_QUESTION_ID, QUERY_ROUTE_QUESTION_ID, type QueryRoute } from "../../src/agent/query-routing.ts";
import { RetrievalMemory } from "../../src/memory/memory.ts";
import { MinSyncVectorMethod } from "../../src/minsync/method.ts";
import {
	type AnswerSources,
	ERROR_TYPE,
	type TerminalHost,
	type TerminalUi,
	TURN_CONTEXT_TYPE,
} from "../../src/tui/contract.ts";
import { citationsRelevant } from "../helpers/citations-relevant.ts";
import { inertUi } from "../helpers/inert-ui.ts";

let root: string;
let docs: string;
let agentDir: string;

beforeEach(() => {
	root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-terminal-session-")));
	docs = join(root, "docs");
	agentDir = join(root, "agent");
	mkdirSync(docs);
	mkdirSync(agentDir);
	writeFileSync(join(docs, "lease.md"), "# lease\n\nnotice period is two months\n");
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

type Seen = { readonly role: string; readonly text: string }[];

function textOf(content: unknown): string {
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	return content.map((part: { text?: string }) => part.text ?? "").join("");
}

function seeing(seen: Seen[], answer = "answer"): FauxResponseStep {
	return (context) => {
		seen.push(
			context.messages
				.filter((message) => message.role !== "system")
				.map((message) => ({ role: message.role, text: textOf(message.content) })),
		);
		return fauxAssistantMessage(answer, { stopReason: "stop" });
	};
}

function routedTo(route: QueryRoute): JevBackend {
	return citationsRelevant(
		new MockBackend({
			[QUERY_ROUTE_QUESTION_ID]: {
				answer: route,
				distribution: { local: 0.05, organize: 0.05, extra: 0.05, [route]: 0.85 },
				confidence: 0.9,
			},
			[DECOMPOSE_QUESTION_ID]: { answer: 0.1 },
		}),
	);
}

function holding(questionId: string) {
	let release = (): void => undefined;
	let entered = (): void => undefined;
	const waiting = new Promise<void>((resolve) => {
		entered = resolve;
	});
	const gate = new Promise<void>((resolve) => {
		release = resolve;
	});
	const inner = routedTo("extra");
	const held: JevBackend = {
		name: "held",
		judge: async (request) => {
			if (request.questions.some((question) => question.id?.startsWith(questionId))) {
				entered();
				await gate;
			}
			return inner.judge(request);
		},
	};
	return { held, waiting, release: () => release() };
}

interface Recorded {
	host?: TerminalHost;
	readonly sources: AnswerSources[];
	readonly interrupted: (string | undefined)[];
	readonly failures: (string | undefined)[];
	readonly access: string[];
	globalKeys: boolean;
	grantAccess: boolean;
	failSources: boolean;
}

function recorder(): Recorded {
	return {
		sources: [],
		interrupted: [],
		failures: [],
		access: [],
		globalKeys: true,
		grantAccess: false,
		failSources: false,
	};
}

function stubTerminal(recorded: Recorded, extensions: readonly ExtensionFactory[] = []) {
	return (host: TerminalHost): TerminalUi => {
		recorded.host = host;
		return {
			extensions,
			select: async () => undefined,
			acceptsGlobalKeys: () => recorded.globalKeys,
			describeFailure: (error, question) => {
				recorded.failures.push(question);
				return { title: "failed", raw: String(error), ...(question === undefined ? {} : { question }) };
			},
			showSources: (sources) => {
				recorded.sources.push(sources);
				if (recorded.failSources) throw new Error("broken view");
			},
			showInterrupted: (question) => void recorded.interrupted.push(question),
			requestWriteAccess: async (reason) => {
				recorded.access.push(reason);
				if (recorded.grantAccess) host.permissions.set("full");
				return recorded.grantAccess;
			},
			refreshTitle: () => undefined,
		};
	};
}

async function start(
	steps: FauxResponseStep[],
	route: QueryRoute | JevBackend,
	interactive?: AutoRAGInteractiveOptions,
	extra: Partial<AutoRAGAgentOptions> = {},
) {
	const registration = registerFauxProvider({ api: `faux-terminal-${randomUUID()}`, models: [{ id: "tui-model" }] });
	registration.setResponses(steps);
	const model = registration.getModel();
	const agent = new AutoRAGAgent({
		model,
		apiKey: "test-key",
		searchPaths: [docs],
		workspacePath: root,
		memoryPath: join(root, "memory.json"),
		minSync: { autoInstall: false },
		lightfind: false,
		pastChatsMemory: false,
		memoryEmbedder: false,
		webSearch: false,
		piAgentDir: agentDir,
		piSessionDir: join(root, "sessions"),
		jev: { backend: typeof route === "string" ? routedTo(route) : route },
		...extra,
	});
	const hosted = await agent.createPiInteractiveRuntime(interactive);
	const keys = new Set<(data: string) => { consume?: boolean } | undefined>();
	const statuses = new Set<string>();
	const bind = (session: typeof hosted.runtime.session) =>
		session.bindExtensions({
			uiContext: {
				...inertUi(),
				setStatus: (key: string) => void statuses.add(key),
				onTerminalInput: (handler: (data: string) => { consume?: boolean } | undefined) => {
					keys.add(handler);
					return () => keys.delete(handler);
				},
			},
		});
	hosted.runtime.setRebindSession(bind);
	await bind(hosted.runtime.session);
	return {
		agent,
		hosted,
		statuses,
		session: hosted.runtime.session,
		press: (data: string) => [...keys].some((handler) => handler(data)?.consume === true),
		ask: async (question: string) => {
			await hosted.runtime.session.prompt(question);
			await agent.waitForIdle();
		},
		dispose: async () => {
			await hosted.dispose();
			registration.unregister();
		},
	};
}

const FOLLOW_UP_KEY = process.platform === "win32" ? "\u0011" : "\u001b\r";

type Started = Awaited<ReturnType<typeof start>>;

function transcript(session: Started["session"]) {
	return session.messages
		.filter((message) => message.role !== "system")
		.map((message) => ({
			role: message.role,
			type: message.role === "custom" ? message.customType : undefined,
			text: "content" in message ? textOf(message.content) : "",
		}));
}

describe("terminal mode of the interactive session", () => {
	it.each(["local", "extra"] as const)("keeps the typed question apart from the %s prompt", async (route) => {
		const seen: Seen[] = [];
		const recorded = recorder();
		const tui = await start([seeing(seen)], route, { terminal: stubTerminal(recorded) });
		try {
			await tui.ask("임대차 해지 통보 기간은?");
			const [question, context, answer] = transcript(tui.session);
			expect(question).toMatchObject({ role: "user", text: "임대차 해지 통보 기간은?" });
			expect(context).toMatchObject({ role: "custom", type: TURN_CONTEXT_TYPE });
			expect(context?.text).toContain("임대차 해지 통보 기간은?");
			expect(answer?.role).toBe("assistant");
			expect(seen[0]?.map((message) => message.role)).toEqual(["user", "user"]);
			expect(seen[0]?.map((message) => message.text)).toEqual([question?.text, context?.text]);
		} finally {
			await tui.dispose();
		}
	});

	it("places the memory context before the question and the generated context last", async () => {
		const memoryPath = join(root, "memory.json");
		const memory = new RetrievalMemory({ storagePath: memoryPath });
		memory.load();
		memory.recordJudgedEvidence([
			{
				id: "seed",
				sessionId: "seed-session",
				conversationId: "earlier-conversation",
				question: "lease notice period overview",
				searchQuery: "lease notice period overview",
				method: "search_all_documents",
				source: join(docs, "lease.md"),
				stableEvidenceId: "file:seed",
				resultNumber: 1,
				title: "memory-marker",
				excerpt: "memory-marker excerpt",
				probability: 0.9,
				createdAt: 1_000,
			},
		]);
		memory.save();
		const seen: Seen[] = [];
		const tui = await start([seeing(seen)], "extra", { terminal: stubTerminal(recorder()) });
		try {
			await tui.ask("lease notice period");
			const texts = seen[0]?.map((message) => message.text) ?? [];
			expect(texts).toHaveLength(3);
			expect(texts[0]).toContain("memory-marker");
			expect(texts[1]).toBe("lease notice period");
			expect(seen[0]?.at(-1)?.role).toBe("user");
		} finally {
			await tui.dispose();
		}
	});

	it("sends a follow-up turn as typed, even when it looks like a bridge message", async () => {
		const seen: Seen[] = [];
		const tui = await start([seeing(seen), seeing(seen), seeing(seen)], "extra", {
			terminal: stubTerminal(recorder()),
		});
		try {
			await tui.ask("first");
			await tui.ask("[telegram] what does this prefix mean?");
			await tui.ask("Message from the landlord: summarise");
			expect(
				transcript(tui.session)
					.filter((message) => message.role === "user")
					.map((message) => message.text),
			).toEqual(["first", "[telegram] what does this prefix mean?", "Message from the landlord: summarise"]);
			expect(seen).toHaveLength(3);
			expect(seen[1]?.at(-1)?.text).toBe("[telegram] what does this prefix mean?");
		} finally {
			await tui.dispose();
		}
	});

	it("sends generated continuations as hidden context", async () => {
		const seen: Seen[] = [];
		const tui = await start(
			[fauxAssistantMessage("cut", { stopReason: "length" }), seeing(seen, "complete")],
			"extra",
			{ terminal: stubTerminal(recorder()) },
		);
		try {
			await tui.ask("q");
			const saved = tui.session.sessionManager
				.getEntries()
				.filter((entry) => entry.type === "message" || entry.type === "custom_message")
				.map((entry) => (entry.type === "message" ? entry.message.role : entry.customType))
				.filter((role) => role !== "system");
			expect(saved).toEqual(["user", TURN_CONTEXT_TYPE, "assistant", TURN_CONTEXT_TYPE, "assistant"]);
			expect(seen[0]?.at(-1)?.role).toBe("user");
		} finally {
			await tui.dispose();
		}
	});

	it("changes nothing when no terminal is given", async () => {
		const seen: Seen[] = [];
		const tui = await start([seeing(seen), seeing(seen)], "extra");
		try {
			await tui.ask("plain question");
			await tui.ask("second question");
			expect(transcript(tui.session).map((message) => message.role)).toEqual([
				"user",
				"assistant",
				"user",
				"assistant",
			]);
			const [first] = transcript(tui.session);
			expect(first?.text).toBe(tui.agent.buildExtraPrompt("plain question"));
			expect(seen.map((messages) => messages.at(-1)?.text)).toEqual([first?.text, "second question"]);
			expect(tui.session.settingsManager.getHideThinkingBlock()).toBe(false);
			expect(tui.session.settingsManager.getQuietStartup()).toBe(false);
		} finally {
			await tui.dispose();
		}
	});

	it("loads the terminal extensions first and only in terminal mode", async () => {
		const probe: ExtensionFactory = (pi) => pi.registerCommand("probe", { handler: async () => undefined });
		const names = (tui: Started) =>
			tui.session.resourceLoader
				.getExtensions()
				.extensions.filter((extension) => extension.path.startsWith("<inline"))
				.map((extension) => [...extension.commands.keys()].join(","));
		const plain = await start([], "extra");
		const plainNames = names(plain);
		await plain.dispose();
		const again = await start([], "extra", {});
		expect(names(again)).toEqual(plainNames);
		await again.dispose();
		const tui = await start([], "extra", { terminal: stubTerminal(recorder(), [probe]) });
		expect(names(tui)[0]).toBe("probe");
		await tui.dispose();
	});

	it("keeps an unchanged error message without a terminal and adds details with one", async () => {
		let down = true;
		const working = routedTo("extra");
		const failing: JevBackend = {
			name: "failing",
			judge: async (request) => {
				if (down) throw new Error("decision backend down");
				return working.judge(request);
			},
		};
		const plain = await start([], failing);
		await plain.ask("q");
		const plainError = plain.session.messages.find((message) => message.role === "custom");
		expect(plainError).toMatchObject({ customType: ERROR_TYPE, display: true });
		expect(plainError).toHaveProperty("details", undefined);
		await plain.dispose();

		const recorded = recorder();
		const seen: Seen[] = [];
		const tui = await start([seeing(seen)], failing, { terminal: stubTerminal(recorded) });
		await tui.ask("lost question");
		expect(recorded.failures).toEqual(["lost question"]);
		const error = tui.session.messages.find((message) => message.role === "custom");
		expect(error).toMatchObject({ customType: ERROR_TYPE, details: { title: "failed", question: "lost question" } });
		down = false;
		await tui.ask("next");
		expect(seen[0]).toHaveLength(2);
		await tui.dispose();
	});

	it("reports the cited and the checked sources of an answer", async () => {
		const recorded = recorder();
		const lease = join(docs, "lease.md");
		const other = join(docs, "other.md");
		writeFileSync(other, "other");
		const steps: FauxResponseStep[] = [
			fauxAssistantMessage([fauxToolCall("read", { path: other })], { stopReason: "toolUse" }),
			fauxAssistantMessage(`Two months [file:${lease}].`, { stopReason: "stop" }),
			fauxAssistantMessage("No source.", { stopReason: "stop" }),
		];
		const tui = await start(steps, "extra", { terminal: stubTerminal(recorded) });
		recorded.failSources = true;
		try {
			await tui.ask("notice?");
			await tui.ask("again?");
			expect(recorded.sources).toHaveLength(2);
			const [first, second] = recorded.sources;
			expect(first).toMatchObject({ question: "notice?", removed: 0, checked: [other] });
			expect(first?.cited.map(({ number, source }) => ({ number, source }))).toEqual([{ number: 1, source: lease }]);
			expect(first?.cited[0]?.locations[0]?.excerpt.length).toBeGreaterThan(0);
			expect(first?.elapsedMs).toBeGreaterThanOrEqual(0);
			expect(second).toMatchObject({ cited: [], checked: [] });
			expect(recorded.failures).toEqual([]);
		} finally {
			await tui.dispose();
		}
	});

	it("keeps the lines of a cited passage apart", async () => {
		const recorded = recorder();
		const terms = join(docs, "terms.md");
		writeFileSync(terms, "# Terms\nfirst: 1\n\nsecond: 2\n");
		const tui = await start([fauxAssistantMessage(`Both [file:${terms}].`, { stopReason: "stop" })], "extra", {
			terminal: stubTerminal(recorded),
		});
		try {
			await tui.ask("terms?");
			const excerpt = recorded.sources[0]?.cited[0]?.locations[0]?.excerpt ?? "";
			expect(excerpt.split("\n").filter((line) => line !== "")).toEqual(["# Terms", "first: 1", "second: 2"]);
		} finally {
			await tui.dispose();
		}
	});

	it("asks for write access once before organizing", async () => {
		const recorded = recorder();
		recorded.grantAccess = true;
		const seen: Seen[] = [];
		const tui = await start(
			[seeing(seen)],
			"organize",
			{ terminal: stubTerminal(recorded) },
			{ permissionMode: "readonly" },
		);
		await tui.ask("rename the notes");
		expect(recorded.access).toEqual(["rename the notes"]);
		expect(tui.agent.permissionControl.mode).toBe("full");
		expect(seen).toHaveLength(1);
		await tui.dispose();
	});

	it("tells the model the current permission mode when files may be changed", async () => {
		const modeOf = (messages: Seen | undefined) =>
			/<permission_mode>(\w+)<\/permission_mode>/u.exec(messages?.at(-1)?.text ?? "")?.[1];
		const seen: Seen[] = [];
		const recorded = recorder();
		recorded.grantAccess = true;
		const tui = await start(
			[seeing(seen)],
			"organize",
			{ terminal: stubTerminal(recorded) },
			{ permissionMode: "readonly" },
		);
		await tui.ask("rename the notes");
		expect(modeOf(seen[0])).toBe("full");
		await tui.dispose();
		const reader = await start(
			[seeing(seen)],
			"extra",
			{ terminal: stubTerminal(recorder()) },
			{ permissionMode: "readonly" },
		);
		await reader.ask("what is new");
		expect(modeOf(seen[1])).toBeUndefined();
		await reader.dispose();
	});

	it("ends an organize request without a model turn when write access is declined", async () => {
		const recorded = recorder();
		const seen: Seen[] = [];
		const tui = await start(
			[seeing(seen)],
			"organize",
			{ terminal: stubTerminal(recorded) },
			{ permissionMode: "readonly" },
		);
		await tui.ask("rename again");
		expect(recorded.access).toEqual(["rename again"]);
		expect(tui.agent.permissionControl.mode).toBe("readonly");
		expect(seen).toEqual([]);
		expect(transcript(tui.session)).toEqual([]);
		expect(recorded.interrupted).toEqual(["rename again"]);
		expect(recorded.sources).toEqual([]);
		expect(recorded.failures).toEqual([]);
		await tui.dispose();
	});

	it("asks once per question for a blocked tool and blocks after a decline", async () => {
		const recorded = recorder();
		const target = join(docs, "new.md");
		const write: FauxResponseStep = fauxAssistantMessage([fauxToolCall("write", { path: target, content: "x" })], {
			stopReason: "toolUse",
		});
		const tui = await start(
			[write, write, fauxAssistantMessage("no", { stopReason: "stop" })],
			"extra",
			{ terminal: stubTerminal(recorded) },
			{ permissionMode: "readonly" },
		);
		await tui.ask("save it");
		expect(recorded.access).toHaveLength(1);
		expect(existsSync(target)).toBe(false);
		await tui.dispose();
	});

	it("blocks a write after the user accepted and then returned to read-only", async () => {
		const recorded = recorder();
		recorded.grantAccess = true;
		const target = join(docs, "new.md");
		const tui = await start(
			[
				() => {
					recorded.host?.permissions.set("readonly");
					return fauxAssistantMessage([fauxToolCall("write", { path: target, content: "x" })], {
						stopReason: "toolUse",
					});
				},
				fauxAssistantMessage("done", { stopReason: "stop" }),
			],
			"organize",
			{ terminal: stubTerminal(recorded) },
			{ permissionMode: "readonly" },
		);
		await tui.ask("create a note");
		expect(tui.agent.permissionControl.mode).toBe("readonly");
		expect(tui.session.messages.some((message) => message.role === "toolResult" && message.isError)).toBe(true);
		expect(existsSync(target)).toBe(false);
		await tui.dispose();
	});

	it("leaves out a file whose read failed", async () => {
		const recorded = recorder();
		const read = (offset: number) =>
			fauxAssistantMessage([fauxToolCall("read", { path: join(docs, "lease.md"), offset })], {
				stopReason: "toolUse",
			});
		const answer = fauxAssistantMessage("I could not read it.", { stopReason: "stop" });
		const tui = await start([read(9_999), answer, read(1), answer], "extra", { terminal: stubTerminal(recorded) });
		await tui.ask("notice?");
		await tui.ask("again?");
		expect(recorded.sources.map(({ checked }) => checked)).toEqual([[], [join(docs, "lease.md")]]);
		await tui.dispose();
	});

	it("never presents an excluded or outside file as a source", async () => {
		const recorded = recorder();
		const hidden = join(docs, "private", "secret.md");
		const outside = join(root, "outside.md");
		const link = join(docs, "link.md");
		mkdirSync(join(docs, "private"));
		writeFileSync(hidden, "notice secret");
		writeFileSync(outside, "notice outside");
		symlinkSync(outside, link);
		const reads = [hidden, link].map((path) => fauxToolCall("read", { path }));
		const tui = await start(
			[
				fauxAssistantMessage(reads, { stopReason: "toolUse" }),
				fauxAssistantMessage(`Kept [file:${hidden}] and [file:${outside}] and [file:${link}].`, {
					stopReason: "stop",
				}),
			],
			"extra",
			{ terminal: stubTerminal(recorded) },
			{ excludePaths: [join(docs, "private")] },
		);
		try {
			await tui.ask("notice?");
			expect(recorded.sources).toHaveLength(1);
			expect(recorded.sources[0]).toMatchObject({ cited: [], checked: [], unresolved: 3 });
			const { isCitableFile } = recorded.host ?? {};
			expect([hidden, outside, link, join(docs, "lease.md")].map((path) => isCitableFile?.(path))).toEqual([
				false,
				false,
				false,
				true,
			]);
		} finally {
			await tui.dispose();
		}
	});

	it("counts unrelated passages, unresolved markers and rejected sources apart", async () => {
		const recorded = recorder();
		const lease = join(docs, "lease.md");
		const other = join(docs, "other.md");
		writeFileSync(other, "cats");
		const inner = routedTo("extra");
		const judge: JevBackend = {
			name: "strict",
			judge: async (request) => {
				const response = await inner.judge(request);
				if (!request.questions.some((question) => question.id?.startsWith(CITATION_QUESTION_ID_PREFIX)))
					return response;
				return {
					...response,
					answers: request.questions.map((question) => ({
						answer: JSON.stringify(question).includes("two months") ? 0.01 : 0.9,
					})),
				};
			},
		};
		const answer =
			`Two months [file:${lease}].\n\nCats [file:${other}].\n\n` +
			`Invented [e99], \`[e98]\` and [file:/nowhere/x.md].\n\nUse \`list[0]\`.\n\n\`\`\`\nrow[1]\n\`\`\``;
		const tui = await start([fauxAssistantMessage(answer, { stopReason: "stop" })], judge, {
			terminal: stubTerminal(recorded),
		});
		await tui.ask("notice?");
		expect(recorded.sources[0]).toMatchObject({ removed: 1, unresolved: 3, rejected: [lease] });
		expect(recorded.sources[0]?.cited.map(({ source }) => source)).toEqual([other]);
		await tui.dispose();
	});

	it("reports a stop before the model turn with the undelivered question", async () => {
		const recorded = recorder();
		const { held, waiting, release } = holding(QUERY_ROUTE_QUESTION_ID);
		const tui = await start([], held, { terminal: stubTerminal(recorded) });
		try {
			await tui.session.prompt("stop me");
			await waiting;
			expect(recorded.host?.searchRunning()).toBe(true);
			recorded.globalKeys = false;
			expect(tui.press("\u001b")).toBe(false);
			recorded.globalKeys = true;
			tui.press(FOLLOW_UP_KEY);
			await tui.session.prompt("queued");
			expect(recorded.host?.queuedQuestions()).toEqual(["queued"]);
			expect(recorded.host?.takeQueuedQuestions()).toEqual(["queued"]);
			expect(recorded.host?.queuedQuestions()).toEqual([]);
			expect(tui.press("\u001b")).toBe(true);
			release();
			await recorded.host?.whenIdle();
			expect(recorded.interrupted).toEqual(["stop me"]);
			expect(recorded.failures).toEqual([]);
			expect(recorded.host?.searchRunning()).toBe(false);
		} finally {
			await tui.dispose();
		}
	});

	it("frames a steer but never a question that repeats its text", async () => {
		const recorded = recorder();
		const seen: Seen[] = [];
		const { held, waiting, release } = holding(QUERY_ROUTE_QUESTION_ID);
		const tui = await start([seeing(seen), seeing(seen), seeing(seen)], held, { terminal: stubTerminal(recorded) });
		const steer = "only the June lease";
		try {
			await tui.session.prompt("first");
			await waiting;
			await tui.session.prompt(steer);
			release();
			await tui.agent.waitForIdle();
			const users = () => seen.at(-1)?.filter((message) => message.role === "user") ?? [];
			const framed = users().filter((message) => message.text !== steer && message.text.includes(steer));
			expect(framed).toHaveLength(1);
			await tui.ask(steer);
			expect(users().at(-1)?.text).toBe(steer);
			expect(users().filter((message) => message.text === framed[0]?.text)).toHaveLength(1);
			await tui.hosted.runtime.newSession();
			await tui.hosted.runtime.session.prompt(steer);
			await tui.agent.waitForIdle();
			expect(users()[0]?.text).toBe(steer);
			expect(users()).toHaveLength(2);
		} finally {
			await tui.dispose();
		}
	});

	it.each(["new", "resume"] as const)("discards a search the user leaves with /%s", async (reason) => {
		const recorded = recorder();
		const seen: Seen[] = [];
		const { held, waiting, release } = holding(QUERY_ROUTE_QUESTION_ID);
		const sessionPath = join(root, "sessions", "earlier.jsonl");
		const tui = await start([seeing(seen)], held, { terminal: stubTerminal(recorded) });
		try {
			await tui.session.prompt("old question");
			await waiting;
			await tui.session.prompt("old steer");
			tui.press(FOLLOW_UP_KEY);
			await tui.session.prompt("old follow-up");
			if (reason === "new") await tui.hosted.runtime.newSession();
			else {
				const file = tui.session.sessionManager.getHeader();
				writeFileSync(sessionPath, `${JSON.stringify({ ...file, id: randomUUID() })}\n`);
				await tui.hosted.runtime.switchSession(sessionPath);
			}
			const next = tui.hosted.runtime.session;
			await next.prompt("new question");
			release();
			await tui.agent.waitForIdle();
			expect(seen).toHaveLength(1);
			expect(JSON.stringify(seen)).not.toMatch(/old (?:question|steer|follow-up)/u);
			expect(next.messages.filter((message) => message.role === "user")).toHaveLength(1);
			expect(JSON.stringify(next.sessionManager.getEntries())).not.toMatch(/old (?:question|steer|follow-up)/u);
			expect(recorded.sources.map(({ question }) => question)).toEqual(["new question"]);
			expect(recorded.interrupted).toEqual([]);
			expect(recorded.failures).toEqual([]);
		} finally {
			await tui.dispose();
		}
	});

	it("publishes nothing when the user forks while citations are judged", async () => {
		const recorded = recorder();
		const { held, waiting, release } = holding(CITATION_QUESTION_ID_PREFIX);
		const lease = join(docs, "lease.md");
		const tui = await start([fauxAssistantMessage(`Two months [file:${lease}].`, { stopReason: "stop" })], held, {
			terminal: stubTerminal(recorded),
		});
		try {
			await tui.session.prompt("old question");
			await waiting;
			const entry = tui.session.sessionManager
				.getEntries()
				.find((candidate) => candidate.type === "message" && candidate.message.role === "user");
			await tui.hosted.runtime.fork(entry?.id ?? "");
			release();
			await tui.agent.waitForIdle();
			expect(recorded.sources).toEqual([]);
			expect(recorded.failures).toEqual([]);
			expect(recorded.host?.numbers.nextNumber).toBe(1);
			expect(JSON.stringify(tui.hosted.runtime.session.sessionManager.getEntries())).not.toContain(lease);
		} finally {
			await tui.dispose();
		}
	});

	it("leaves a stop during streaming to pi", async () => {
		const recorded = recorder();
		const tui = await start(
			[
				async (_context, options) => {
					recorded.host?.interrupt();
					await new Promise<void>((resolve) => {
						if (options?.signal?.aborted === true) resolve();
						else options?.signal?.addEventListener("abort", () => resolve(), { once: true });
					});
					return fauxAssistantMessage("late", { stopReason: "stop" });
				},
			],
			"extra",
			{ terminal: stubTerminal(recorded) },
		);
		await tui.ask("q");
		expect(recorded.interrupted).toEqual([]);
		expect(recorded.failures).toEqual([]);
		await tui.dispose();
	});
});

describe("terminal host", () => {
	it("compares the user's documents without AutoRAG's own copies", async () => {
		const calls: (readonly string[])[] = [];
		const run = async (args: readonly string[]): Promise<string> => {
			calls.push(args);
			return args[0] === "--version"
				? "dupey 99.0.0"
				: JSON.stringify({ dir: args[1], files: [], families: [], errors: [] });
		};
		const recorded = recorder();
		const tui = await start([], "extra", { terminal: stubTerminal(recorded) }, { dupey: { run } });
		expect((await recorded.host?.duplicates())?.scans).toHaveLength(1);
		const args = calls.find(([command]) => command === "scan") ?? [];
		const excluded = args.flatMap((arg, index) => (args[index - 1] === "--exclude-dir" ? [arg] : []));
		expect(excluded).toEqual(expect.arrayContaining([".autorag", ".minsync"]));
		await tui.dispose();
	});

	it("finds nothing in excluded folders", async () => {
		const recorded = recorder();
		const hidden = join(docs, "private", "secret.md");
		const ready = vi.spyOn(MinSyncVectorMethod.prototype, "isReady").mockReturnValue(true);
		const retrieve = vi.spyOn(MinSyncVectorMethod.prototype, "retrieve").mockResolvedValue(
			[hidden, join(docs, "lease.md")].map((source) => ({
				id: source,
				source,
				content: "notice",
				score: 1,
				metadata: {},
			})),
		);
		const tui = await start(
			[],
			"extra",
			{ terminal: stubTerminal(recorded) },
			{ excludePaths: [join(docs, "private")] },
		);
		try {
			const found = await recorded.host?.find("notice", new AbortController().signal);
			expect(retrieve).toHaveBeenCalled();
			expect(found?.results.map(({ source }) => source)).toEqual([join(docs, "lease.md")]);
		} finally {
			ready.mockRestore();
			retrieve.mockRestore();
			await tui.dispose();
		}
	});

	it("exposes folders, index and runtime state", async () => {
		const recorded = recorder();
		const opened: string[] = [];
		const missing = join(root, "archive");
		const tui = await start(
			[],
			"extra",
			{ terminal: stubTerminal(recorded), openTarget: (url) => void opened.push(url) },
			{ unavailableSearchPaths: [missing], welcomeVersion: "9.9.9" },
		);
		const host = recorded.host;
		if (host === undefined) throw new Error("expected a terminal host");
		expect(host).toMatchObject({ version: "9.9.9", cwd: root, configured: false });
		expect(host.folders()).toEqual([
			{ path: docs, available: true },
			{ path: missing, available: false },
		]);
		expect(host.readIndex()).toMatchObject({ progress: undefined, ownerAlive: false, indexBuilt: false });
		expect((await host.runtimeState()).workspacePath).toBe(root);
		expect(host.settings).toBe(tui.session.settingsManager);
		host.openTarget("https://example.com/");
		expect(opened).toEqual(["https://example.com/"]);
		await expect(host.refresh({})).rejects.toThrow(missing);
		await expect(tui.agent.refresh()).rejects.toThrow(missing);
		expect(tui.agent.startAutoRefresh(1)).toBeUndefined();
		await tui.dispose();
	});
});

describe("missing search engine", () => {
	it.each([
		[{ autoInstall: true }, false],
		[{ autoInstall: false }, true],
		[{ autoInstall: true, binaryPath: "/nonexistent/minsync" }, true],
	])("counts as missing only when a refresh cannot install it: %j", (options, expected) => {
		const method = new MinSyncVectorMethod({ root: join(root, ".autorag", "minsync"), ...options });
		method.isBinaryMissing = () => true;
		expect(method.needsManualInstall()).toBe(expected);
		method.isBinaryMissing = () => false;
		expect(method.needsManualInstall()).toBe(false);
	});
});

describe("terminal settings", () => {
	const saved = { quietStartup: false, hideThinkingBlock: false, theme: "light", tuiMode: "fullscreen" };

	it("hides startup details and thinking until the user chooses, also after a reload", async () => {
		const tui = await start([], "extra", { terminal: stubTerminal(recorder()) });
		const settings = tui.session.settingsManager;
		const state = () => [settings.getQuietStartup(), settings.getHideThinkingBlock()];
		expect(state()).toEqual([true, true]);
		await settings.reload();
		expect(state()).toEqual([true, true]);
		expect(settings.getGlobalSettings().hideThinkingBlock).toBeUndefined();
		settings.setHideThinkingBlock(false);
		await settings.flush();
		await settings.reload();
		expect(state()).toEqual([true, false]);
		await tui.dispose();
	});

	it("offers the yellow themes and follows the terminal's appearance until the user chooses", async () => {
		const names = ({ session }: { session: AgentSession }) =>
			session.resourceLoader.getThemes().themes.map(({ name }) => name);
		const plain = await start([], "extra");
		expect(names(plain)).toEqual([]);
		expect(plain.session.settingsManager.getThemeSetting()).toBeUndefined();
		await plain.dispose();
		const tui = await start([], "extra", { terminal: stubTerminal(recorder()) });
		const settings = tui.session.settingsManager;
		expect(names(tui)).toEqual(["dark", "light"]);
		expect(settings.getThemeSetting()).toBe("light/dark");
		expect(settings.getGlobalSettings().theme).toBeUndefined();
		settings.setTheme("system");
		expect(settings.getThemeSetting()).toBe("system");
		await settings.flush();
		await tui.dispose();
	});

	it("keeps the defaults when pi saves another setting", async () => {
		const tui = await start([], "extra", { terminal: stubTerminal(recorder()) });
		const settings = tui.session.settingsManager;
		settings.setLastChangelogVersion("9.9.9");
		expect([settings.getQuietStartup(), settings.getHideThinkingBlock()]).toEqual([true, true]);
		await settings.flush();
		await tui.dispose();
	});

	it("leaves the status line to the terminal footer", async () => {
		const plain = await start([], "extra");
		expect(plain.statuses.size).toBeGreaterThan(0);
		await plain.dispose();
		const tui = await start([], "extra", { terminal: stubTerminal(recorder()) });
		expect([...tui.statuses]).toEqual([]);
		await tui.dispose();
	});

	it("keeps saved choices", async () => {
		writeFileSync(join(agentDir, "settings.json"), JSON.stringify(saved));
		const tui = await start([], "extra", { terminal: stubTerminal(recorder()) });
		const settings = tui.session.settingsManager;
		expect(settings.getQuietStartup()).toBe(false);
		expect(settings.getHideThinkingBlock()).toBe(false);
		expect(JSON.parse(readFileSync(join(agentDir, "settings.json"), "utf8"))).toEqual(saved);
		await tui.dispose();
	});
});

describe("reopening a session", () => {
	it("opens a session by id and continues the most recent one", async () => {
		const sessionDir = join(root, "sessions");
		const seen: Seen[] = [];
		const first = await start([seeing(seen)], "extra", { terminal: stubTerminal(recorder()) });
		await first.ask("remember me");
		const id = first.session.sessionId;
		await first.dispose();

		const sessionPath = await resolveSessionPath(id, root, sessionDir);
		expect(sessionPath).toBe(first.session.sessionFile);
		expect(await resolveSessionPath(id.slice(0, 13), root, sessionDir)).toBe(sessionPath);
		await expect(resolveSessionPath("nope", root, sessionDir)).rejects.toThrow("nope");

		for (const options of [{ sessionPath }, { continueRecent: true }]) {
			const reopened = await start([], "extra", { terminal: stubTerminal(recorder()), ...options });
			expect(reopened.session.sessionId).toBe(id);
			expect(transcript(reopened.session)[0]?.text).toBe("remember me");
			await reopened.dispose();
		}
	});
});
