import { type ChildProcess, spawn, spawnSync } from "node:child_process";
import { createInterface, type Interface } from "node:readline";
import { abortReason } from "../process/abort-reason.ts";
import { trackLiveChild, untrackLiveChild } from "../process/lifecycle.ts";
import { portableSpawnCommand } from "../process/portable-spawn.ts";
import { terminateProcessTree } from "../process/terminate-tree.ts";
import { isWindowsDllNotFoundExitCode, minSyncWindowsRuntimeMissingError } from "./errors.ts";

export type MinSyncStageAction = "process" | "retry" | "skip" | "delete" | "preserve";

export type MinSyncStageVerify = "fast" | "digest";

export interface MinSyncStageCapabilities {
	readonly protocol: number;
	readonly features: readonly string[];
}

export interface MinSyncStageItem {
	readonly key: string;
	readonly version: string;
}

export interface MinSyncStageOpenInput {
	readonly stage: string;
	readonly source_id: string;
	readonly fingerprint: string;
	readonly output_root: string;
	readonly items: readonly MinSyncStageItem[];
	readonly unknown?: readonly string[];
	readonly full?: boolean;
	readonly verify?: MinSyncStageVerify;
	readonly retry_fingerprint?: string;
	readonly retry_failed?: boolean;
	readonly wait?: boolean;
}

export interface MinSyncStageCounts {
	readonly process: number;
	readonly retry: number;
	readonly skip: number;
	readonly resumed: number;
	readonly delete: number;
	readonly preserve: number;
}

export interface MinSyncStageDecision {
	readonly key: string;
	readonly action: MinSyncStageAction;
	readonly version?: string;
	readonly deferred?: boolean;
	readonly error?: string;
}

export interface MinSyncStageOpenReport {
	readonly run_token: string;
	readonly resumed: boolean;
	readonly counts: MinSyncStageCounts;
	readonly decisions: readonly MinSyncStageDecision[];
}

export interface MinSyncStageOutput {
	readonly path: string;
	readonly size?: number;
	readonly digest?: string;
}

export interface MinSyncStageCommit extends MinSyncStageItem {
	readonly output: MinSyncStageOutput;
}

export interface MinSyncStageRecordedOutput {
	readonly path: string;
	readonly size: number;
	readonly digest: string;
}

export interface MinSyncStageFinishReport {
	readonly committed: number;
	readonly deleted: number;
	readonly failed: number;
	readonly pending: number;
}

export interface MinSyncStageFailOptions {
	readonly defer?: boolean;
	readonly discard_output?: boolean;
}

export interface MinSyncStageInspectInput {
	readonly stage: string;
	readonly source_id: string;
	readonly output_root: string;
	readonly verify?: MinSyncStageVerify;
}

export interface MinSyncStageInspectOutput {
	readonly path: string;
	readonly size: number;
	readonly digest: string;
	readonly mtime_ns: string;
}

export interface MinSyncStageInspectItem {
	readonly key: string;
	readonly version: string;
	readonly fingerprint: string;
	readonly output: MinSyncStageInspectOutput;
	readonly updated_at: string;
}

export interface MinSyncStageInspectFailure {
	readonly key: string;
	readonly version: string | null;
	readonly error: string;
	readonly deferred: boolean;
}

export interface MinSyncStageInspectSkip {
	readonly key: string;
	readonly version: string;
	readonly reason: string;
	readonly fingerprint: string;
}

export interface MinSyncStageInspectKnown {
	readonly key: string;
	readonly version: string | null;
}

export interface MinSyncStageInspectReport {
	readonly items: readonly MinSyncStageInspectItem[];
	readonly failed: readonly MinSyncStageInspectFailure[];
	readonly skipped: readonly MinSyncStageInspectSkip[];
	readonly known: readonly MinSyncStageInspectKnown[];
}

export interface MinSyncStagePlanReport {
	readonly counts: MinSyncStageCounts;
	readonly decisions: readonly MinSyncStageDecision[];
}

interface MinSyncStageExit {
	readonly code: number | null;
	readonly signal: NodeJS.Signals | null;
}

export class MinSyncStageError extends Error {
	readonly code: string;
	readonly op: string | undefined;
	readonly stderr: string;
	readonly exitCode: number | null;

	constructor(
		code: string,
		message: string,
		details: { readonly op?: string; readonly stderr?: string; readonly exitCode?: number | null } = {},
	) {
		super(message);
		this.name = "MinSyncStageError";
		this.code = code;
		this.op = details.op;
		this.stderr = details.stderr ?? "";
		this.exitCode = details.exitCode ?? null;
	}
}

const TERMINATE_GRACE_MS = 5_000;

const STDERR_LIMIT = 8 * 1024;

const LINE_ECHO_LIMIT = 200;

const REQUIRED_STAGE_PROTOCOL = 2;

const REQUIRED_STAGE_FEATURES = [
	"retry_fingerprint",
	"retry_failed",
	"deferred_failure",
	"discard_output",
	"deliberate_skip",
	"plan",
	"inspect",
] as const;

const EXTENDED_PROTOCOL_REQUIREMENT =
	"Reading and writing durable parsing outcomes needs a MinSync whose `stage` command answers `capabilities`, `inspect`, `plan` and `skip`.";

interface PendingRequest {
	readonly op: string;
	readonly resolve: (line: string) => void;
	readonly reject: (error: Error) => void;
}

interface MinSyncStageRequest {
	readonly op: string;
	readonly [key: string]: unknown;
}

export class MinSyncStageSession {
	private readonly child: ChildProcess;
	private readonly lines: Interface;
	private readonly signal: AbortSignal | undefined;
	private readonly exitPromise: Promise<MinSyncStageExit>;
	private readonly settleExit: (exit: MinSyncStageExit) => void;
	private readonly abortHandler = (): void => {
		const signal = this.signal;
		if (signal === undefined) return;
		this.terminate();
		this.failSession(abortReason(signal));
	};
	private stderrTail = "";
	private stderrTruncated = false;
	private pending: PendingRequest | null = null;
	private closedReason: Error | null = null;
	private exit: MinSyncStageExit | null = null;
	private tail: Promise<unknown> = Promise.resolve();
	private closing: Promise<void> | null = null;
	private batchSupported = false;
	get supportsCommitMany(): boolean {
		return this.batchSupported;
	}
	private handshake: Promise<void> | null = null;
	private escalation: NodeJS.Timeout | undefined;
	private stdinFailureTimer: NodeJS.Timeout | undefined;

	constructor(binaryPath: string, stateDir: string, cwd: string, signal?: AbortSignal) {
		this.signal = signal;
		const portable = portableSpawnCommand(binaryPath, ["stage", "--state-dir", stateDir]);
		this.child = spawn(portable.command, [...portable.args], {
			cwd,
			detached: process.platform !== "win32",
			stdio: ["pipe", "pipe", "pipe"],
			windowsHide: true,
		});
		trackLiveChild(this.child);
		let settleExit: (exit: MinSyncStageExit) => void = () => {};
		this.exitPromise = new Promise<MinSyncStageExit>((resolve) => {
			settleExit = resolve;
		});
		this.settleExit = settleExit;
		this.child.stderr?.setEncoding("utf8");
		this.child.stderr?.on("data", (chunk: string) => this.appendStderr(chunk));
		this.lines = createInterface({ input: this.child.stdout!, crlfDelay: Number.POSITIVE_INFINITY });
		this.lines.on("line", (line) => this.onLine(line));
		this.child.on("error", (error) => {
			this.failSession(
				new MinSyncStageError("spawn_failed", `Running \`${binaryPath} stage\` failed: ${error.message}`, {
					stderr: this.stderrText(),
				}),
			);
		});
		this.child.stdin?.on("error", (error) => {
			this.deferStdinFailure(`MinSync stage stdin failed: ${error.message}`, this.pending?.op);
		});
		this.child.on("close", (code, exitSignal) => this.onExit(code, exitSignal));
		if (signal?.aborted) {
			this.abortHandler();
			return;
		}
		signal?.addEventListener("abort", this.abortHandler, { once: true });
	}

	async open(input: MinSyncStageOpenInput): Promise<MinSyncStageOpenReport> {
		return this.enqueue(async () => {
			await this.capabilities();
			const response = await this.exchange({ op: "open", ...openRequest(input) });
			return readOpenReport(response);
		});
	}
	verifyProtocol(): Promise<void> {
		return this.enqueue(() => this.capabilities());
	}

	private capabilities(): Promise<void> {
		this.handshake ??= this.checkCapabilities();
		return this.handshake;
	}

	private async checkCapabilities(): Promise<void> {
		let answer: Record<string, unknown>;
		try {
			answer = await this.exchange({ op: "capabilities" });
		} catch (error) {
			if (error instanceof MinSyncStageError && error.code === "invalid_request") {
				throw unsupportedProtocol("capabilities", error.message, error.stderr);
			}
			throw error;
		}
		const capabilities = readCapabilities(answer);
		this.batchSupported = capabilities.features.includes("commit_many");
		const missing = REQUIRED_STAGE_FEATURES.filter((feature) => !capabilities.features.includes(feature));
		if (capabilities.protocol >= REQUIRED_STAGE_PROTOCOL && missing.length === 0) return;
		throw new MinSyncStageError("unsupported_protocol", describeCapabilities(capabilities, missing), {
			op: "capabilities",
		});
	}

	async plan(input: MinSyncStageOpenInput): Promise<MinSyncStagePlanReport> {
		const response = await this.send({ op: "plan", ...openRequest(input) });
		return readPlanReport(response);
	}

	async inspect(input: MinSyncStageInspectInput): Promise<MinSyncStageInspectReport> {
		const response = await this.send({
			op: "inspect",
			stage: input.stage,
			source_id: input.source_id,
			output_root: input.output_root,
			verify: input.verify,
		});
		return readInspectReport(response);
	}

	async commitMany(items: readonly MinSyncStageCommit[]): Promise<void> {
		if (items.length === 0) return;
		if (!this.batchSupported || items.length === 1) {
			for (const { key, version, output } of items) await this.commit(key, version, output);
			return;
		}
		const { outputs } = await this.send({ op: "commit_many", items });
		if (!Array.isArray(outputs) || outputs.length !== items.length)
			throw invalid("Wrong number of committed outputs.", "commit_many");
		for (const [index, item] of items.entries()) {
			const recorded = readRecordedOutput(outputs[index], "commit_many");
			const expected = item.output;
			if (
				recorded.path !== expected.path ||
				(expected.size !== undefined && recorded.size !== expected.size) ||
				(expected.digest !== undefined && recorded.digest !== expected.digest)
			)
				throw invalid("Mismatched committed output.", "commit_many");
		}
	}

	async commit(key: string, version: string, output: MinSyncStageOutput): Promise<MinSyncStageRecordedOutput> {
		const response = await this.send({
			op: "commit",
			key,
			version,
			output: { path: output.path, size: output.size, digest: output.digest },
		});
		return readRecordedOutput(response.output);
	}

	async fail(key: string, version: string, error: string, options: MinSyncStageFailOptions = {}): Promise<void> {
		await this.send({
			op: "fail",
			key,
			version,
			error,
			defer: options.defer,
			discard_output: options.discard_output,
		});
	}

	async skip(key: string, version: string, reason: string): Promise<void> {
		await this.send({ op: "skip", key, version, reason });
	}

	async delete(key: string): Promise<boolean> {
		const response = await this.send({ op: "delete", key });
		return response.output_removed === true;
	}

	async finish(): Promise<MinSyncStageFinishReport> {
		const response = await this.send({ op: "finish" });
		const report = readFinishReport(response);
		const exit = await this.exitPromise;
		if (exit.code !== 0) {
			const cause = exit.signal === null ? `exit code ${exit.code ?? "unknown"}` : `signal ${exit.signal}`;
			throw new MinSyncStageError("process_failed", `MinSync stage ended with ${cause} instead of exit code 0.`, {
				op: "finish",
				stderr: this.stderrText(),
			});
		}
		return report;
	}

	async close(): Promise<void> {
		this.closing ??= this.reap();
		return this.closing;
	}

	private async reap(): Promise<void> {
		const stdin = this.child.stdin;
		try {
			if (stdin !== null && !stdin.destroyed) stdin.end();
		} catch {}
		if (this.exit !== null) return;
		const terminateTimer = setTimeout(() => terminateProcessTree(this.child, "SIGTERM"), TERMINATE_GRACE_MS);
		const killTimer = setTimeout(() => terminateProcessTree(this.child, "SIGKILL"), TERMINATE_GRACE_MS * 2);
		try {
			await this.exitPromise;
		} finally {
			clearTimeout(terminateTimer);
			clearTimeout(killTimer);
		}
	}

	private send(request: MinSyncStageRequest): Promise<Record<string, unknown>> {
		return this.enqueue(() => this.exchange(request));
	}

	private enqueue<T>(work: () => Promise<T>): Promise<T> {
		const result = this.tail.then(work);
		this.tail = result.then(
			() => undefined,
			() => undefined,
		);
		return result;
	}

	private async exchange(request: MinSyncStageRequest): Promise<Record<string, unknown>> {
		const closed = this.closedReason;
		if (closed !== null) throw closed;
		const { signal } = this;
		if (signal?.aborted) throw abortReason(signal);
		const line = await this.write(request);
		const response = parseResponse(line, request.op, this.stderrText());
		if (response.ok === true) return response;
		const stderr = this.stderrText();
		const refused = refusal(response, request.op, stderr);
		const unsupported = unsupportedOp(response, request.op, refused, stderr);
		throw unsupported ?? refused;
	}

	private write(request: MinSyncStageRequest): Promise<string> {
		return new Promise<string>((resolve, reject) => {
			const stdin = this.child.stdin;
			if (stdin === null || stdin.destroyed || !stdin.writable) {
				if (this.closedReason !== null) {
					reject(this.closedReason);
					return;
				}
				this.pending = { op: request.op, resolve, reject };
				this.deferStdinFailure("MinSync stage stdin is closed.", request.op);
				return;
			}
			this.pending = { op: request.op, resolve, reject };
			try {
				stdin.write(`${JSON.stringify(request)}\n`, (error) => {
					if (error === null || error === undefined) return;
					this.deferStdinFailure(`Writing to MinSync stage failed: ${error.message}`, request.op);
				});
			} catch (error) {
				this.deferStdinFailure(
					`Writing to MinSync stage failed: ${error instanceof Error ? error.message : String(error)}`,
					request.op,
				);
			}
		});
	}

	private deferStdinFailure(baseMessage: string, op: string | undefined): void {
		if (this.closedReason !== null) return;
		if (this.exit !== null) {
			const stderr = this.stderrText();
			this.failSession(
				new MinSyncStageError("eof", formatStageEofMessage(baseMessage, stderr), {
					op,
					stderr,
					exitCode: this.exit.code,
				}),
			);
			return;
		}
		if (this.stdinFailureTimer !== undefined) return;
		this.stdinFailureTimer = setTimeout(() => {
			this.stdinFailureTimer = undefined;
			const stderr = this.stderrText();
			this.failSession(
				new MinSyncStageError("eof", formatStageEofMessage(baseMessage, stderr), {
					op: op ?? this.pending?.op,
					stderr,
					exitCode: this.exit?.code,
				}),
			);
		}, 1_000);
		this.stdinFailureTimer.unref?.();
	}

	private onLine(line: string): void {
		clearTimeout(this.stdinFailureTimer);
		this.stdinFailureTimer = undefined;
		const pending = this.pending;
		if (pending === null) return;
		this.pending = null;
		pending.resolve(line);
	}

	private onExit(code: number | null, signal: NodeJS.Signals | null): void {
		clearTimeout(this.escalation);
		this.escalation = undefined;
		clearTimeout(this.stdinFailureTimer);
		this.stdinFailureTimer = undefined;
		this.signal?.removeEventListener("abort", this.abortHandler);
		untrackLiveChild(this.child);
		this.exit = { code, signal };
		const pending = this.pending;
		const cause = signal === null ? `exit code ${code ?? "unknown"}` : `signal ${signal}`;
		const stderr = this.stderrText();
		const baseMessage =
			pending === null
				? `MinSync stage session ended (${cause}).`
				: `MinSync stage ended (${cause}) before answering \`${pending.op}\`.`;
		const message = isWindowsDllNotFoundExitCode(code)
			? minSyncWindowsRuntimeMissingError(baseMessage).message
			: formatStageEofMessage(baseMessage, stderr);
		this.settleExit(this.exit);
		this.failSession(
			new MinSyncStageError("eof", message, {
				op: pending?.op,
				stderr,
				exitCode: code,
			}),
		);
	}

	private terminate(): void {
		terminateProcessTree(this.child, "SIGTERM");
		this.escalation ??= setTimeout(() => terminateProcessTree(this.child, "SIGKILL"), TERMINATE_GRACE_MS);
	}

	private failSession(error: Error): void {
		clearTimeout(this.stdinFailureTimer);
		this.stdinFailureTimer = undefined;
		if (this.closedReason === null) this.closedReason = error;
		const pending = this.pending;
		if (pending === null) return;
		this.pending = null;
		pending.reject(error);
	}

	private appendStderr(chunk: string): void {
		const combined = this.stderrTail + chunk;
		if (combined.length <= STDERR_LIMIT) {
			this.stderrTail = combined;
			return;
		}
		this.stderrTail = combined.slice(combined.length - STDERR_LIMIT);
		this.stderrTruncated = true;
	}

	private stderrText(): string {
		const text = this.stderrTail.trim();
		if (text.length === 0) return "";
		return this.stderrTruncated ? `…${text}` : text;
	}
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

const STAGE_MESSAGE_STDERR_LIMIT = 512;

function formatStageEofMessage(base: string, stderr: string): string {
	if (stderr.length === 0) return base;
	const tail =
		stderr.length <= STAGE_MESSAGE_STDERR_LIMIT
			? stderr
			: `…${stderr.slice(stderr.length - STAGE_MESSAGE_STDERR_LIMIT)}`;
	return `${base} stderr: ${tail}`;
}

function head(line: string): string {
	return line.length <= LINE_ECHO_LIMIT ? line : `${line.slice(0, LINE_ECHO_LIMIT)}…`;
}

function invalid(message: string, op: string): MinSyncStageError {
	return new MinSyncStageError("invalid_response", message, { op });
}

function parseResponse(line: string, op: string, stderr: string): Record<string, unknown> {
	let value: unknown;
	try {
		value = JSON.parse(line);
	} catch {
		throw new MinSyncStageError(
			"invalid_response",
			`MinSync stage wrote a line that is not JSON while answering \`${op}\`: ${head(line)}`,
			{ op, stderr },
		);
	}
	if (!isRecord(value)) {
		throw new MinSyncStageError("invalid_response", `MinSync stage answered \`${op}\` with ${head(line)}`, {
			op,
			stderr,
		});
	}
	return value;
}

function refusal(response: Record<string, unknown>, op: string, stderr: string): MinSyncStageError {
	const error = isRecord(response.error) ? response.error : {};
	const code = typeof error.code === "string" ? error.code : "internal";
	const detail =
		typeof error.message === "string" && error.message.length > 0
			? error.message
			: `MinSync stage refused \`${op}\`.`;
	return new MinSyncStageError(code, detail, { op, stderr });
}

function unsupportedOp(
	response: Record<string, unknown>,
	op: string,
	error: MinSyncStageError,
	stderr: string,
): MinSyncStageError | null {
	if (error.code !== "invalid_request" || response.op === op) return null;
	return unsupportedProtocol(op, error.message, stderr);
}

function unsupportedProtocol(op: string, detail: string, stderr: string): MinSyncStageError {
	return new MinSyncStageError(
		"unsupported_protocol",
		`MinSync refused \`${op}\` as an invalid request (${detail}). ${EXTENDED_PROTOCOL_REQUIREMENT}`,
		{ op, stderr },
	);
}

function readCapabilities(response: Record<string, unknown>): MinSyncStageCapabilities {
	const { protocol, features } = response;
	if (typeof protocol !== "number" || !Number.isInteger(protocol)) {
		throw invalid("The `capabilities` response carried no `protocol` number.", "capabilities");
	}
	if (!Array.isArray(features)) {
		throw invalid("The `capabilities` response carried no `features` list.", "capabilities");
	}
	const names: string[] = [];
	for (const feature of features) {
		if (typeof feature !== "string") {
			throw invalid("The `capabilities` response carried a non-text feature.", "capabilities");
		}
		names.push(feature);
	}
	return { protocol, features: names };
}

function describeCapabilities(capabilities: MinSyncStageCapabilities, missing: readonly string[]): string {
	const reported = capabilities.features.length === 0 ? "no features" : capabilities.features.join(", ");
	const shortfall = missing.length === 0 ? "its protocol is too old" : `it is missing ${missing.join(", ")}`;
	return `MinSync reports stage protocol ${capabilities.protocol} with ${reported}: ${shortfall}, while a run needs protocol ${REQUIRED_STAGE_PROTOCOL} with ${REQUIRED_STAGE_FEATURES.join(", ")}. ${EXTENDED_PROTOCOL_REQUIREMENT}`;
}

function isAction(value: unknown): value is MinSyncStageAction {
	switch (value) {
		case "process":
		case "retry":
		case "skip":
		case "delete":
		case "preserve":
			return true;
		default:
			return false;
	}
}

function readCount(source: Record<string, unknown>, name: string, op: string): number {
	const count = source[name];
	if (typeof count !== "number") throw invalid(`The \`${op}\` response carried no \`${name}\`.`, op);
	return count;
}

function readCounts(value: unknown, op: string): MinSyncStageCounts {
	if (!isRecord(value)) throw invalid(`The \`${op}\` response carried no \`counts\` object.`, op);
	return {
		process: readCount(value, "process", op),
		retry: readCount(value, "retry", op),
		skip: readCount(value, "skip", op),
		resumed: readCount(value, "resumed", op),
		delete: readCount(value, "delete", op),
		preserve: readCount(value, "preserve", op),
	};
}

function readDecision(value: unknown, op: string): MinSyncStageDecision {
	if (!isRecord(value)) throw invalid(`The \`${op}\` response carried a decision that is not an object.`, op);
	const { key, action, version, deferred, error } = value;
	if (typeof key !== "string") throw invalid(`The \`${op}\` response carried a decision without a \`key\`.`, op);
	if (!isAction(action)) throw invalid(`The decision for \`${key}\` carried an unknown action.`, op);
	if (deferred !== undefined && typeof deferred !== "boolean") {
		throw invalid(`The decision for \`${key}\` carried a non-boolean \`deferred\`.`, op);
	}
	if (error !== undefined && typeof error !== "string") {
		throw invalid(`The decision for \`${key}\` carried a non-text \`error\`.`, op);
	}
	const decision: { key: string; action: MinSyncStageAction; version?: string; deferred?: boolean; error?: string } = {
		key,
		action,
	};
	if (typeof version === "string") decision.version = version;
	if (typeof deferred === "boolean") decision.deferred = deferred;
	if (typeof error === "string") decision.error = error;
	return decision;
}

function readOpenReport(response: Record<string, unknown>): MinSyncStageOpenReport {
	const runToken = response.run_token;
	if (typeof runToken !== "string" || runToken.length === 0) {
		throw invalid("The `open` response carried no `run_token`.", "open");
	}
	if (typeof response.resumed !== "boolean") throw invalid("The `open` response carried no `resumed` flag.", "open");
	const { resumed, decisions } = response;
	if (!Array.isArray(decisions)) throw invalid("The `open` response carried no `decisions` list.", "open");
	return {
		run_token: runToken,
		resumed,
		counts: readCounts(response.counts, "open"),
		decisions: decisions.map((decision) => readDecision(decision, "open")),
	};
}

function openRequest(input: MinSyncStageOpenInput): Record<string, unknown> {
	return {
		stage: input.stage,
		source_id: input.source_id,
		fingerprint: input.fingerprint,
		output_root: input.output_root,
		items: input.items.map((item) => ({ key: item.key, version: item.version })),
		unknown: input.unknown,
		full: input.full,
		verify: input.verify,
		retry_fingerprint: input.retry_fingerprint,
		retry_failed: input.retry_failed,
		wait: input.wait,
	};
}

function readPlanReport(response: Record<string, unknown>): MinSyncStagePlanReport {
	const { decisions } = response;
	if (!Array.isArray(decisions)) throw invalid("The `plan` response carried no `decisions` list.", "plan");
	return {
		counts: readCounts(response.counts, "plan"),
		decisions: decisions.map((decision) => readDecision(decision, "plan")),
	};
}

function readInspectItem(value: unknown): MinSyncStageInspectItem {
	const op = "inspect";
	if (!isRecord(value)) throw invalid("The `inspect` response carried an item that is not an object.", op);
	const { key, version, fingerprint, output, updated_at } = value;
	if (typeof key !== "string") throw invalid("An `inspect` item carried no `key`.", op);
	if (typeof version !== "string") throw invalid(`The \`inspect\` item for \`${key}\` carried no \`version\`.`, op);
	if (typeof fingerprint !== "string")
		throw invalid(`The \`inspect\` item for \`${key}\` carried no \`fingerprint\`.`, op);
	if (typeof updated_at !== "string")
		throw invalid(`The \`inspect\` item for \`${key}\` carried no \`updated_at\`.`, op);
	if (!isRecord(output)) throw invalid(`The \`inspect\` item for \`${key}\` carried no \`output\`.`, op);
	const { path, size, digest, mtime_ns } = output;
	if (typeof path !== "string" || typeof size !== "number" || typeof digest !== "string") {
		throw invalid(`The \`inspect\` item for \`${key}\` carried an incomplete \`output\`.`, op);
	}
	if (typeof mtime_ns !== "string") {
		throw invalid(`The \`inspect\` item for \`${key}\` carried a non-text \`output.mtime_ns\`.`, op);
	}
	return { key, version, fingerprint, updated_at, output: { path, size, digest, mtime_ns } };
}

function readInspectFailure(value: unknown): MinSyncStageInspectFailure {
	const op = "inspect";
	if (!isRecord(value)) throw invalid("The `inspect` response carried a failure that is not an object.", op);
	const { key, version, error, deferred } = value;
	if (typeof key !== "string") throw invalid("An `inspect` failure carried no `key`.", op);
	if (typeof error !== "string") throw invalid(`The \`inspect\` failure for \`${key}\` carried no \`error\`.`, op);
	if (typeof deferred !== "boolean")
		throw invalid(`The \`inspect\` failure for \`${key}\` carried no \`deferred\` flag.`, op);
	if (version !== null && version !== undefined && typeof version !== "string") {
		throw invalid(`The \`inspect\` failure for \`${key}\` carried a non-text \`version\`.`, op);
	}
	return { key, version: typeof version === "string" ? version : null, error, deferred };
}

function readInspectSkip(value: unknown): MinSyncStageInspectSkip {
	const op = "inspect";
	if (!isRecord(value)) throw invalid("The `inspect` response carried a skip that is not an object.", op);
	const { key, version, reason, fingerprint } = value;
	if (typeof key !== "string") throw invalid("An `inspect` skip carried no `key`.", op);
	if (typeof version !== "string") throw invalid(`The \`inspect\` skip for \`${key}\` carried no \`version\`.`, op);
	if (typeof reason !== "string") throw invalid(`The \`inspect\` skip for \`${key}\` carried no \`reason\`.`, op);
	if (typeof fingerprint !== "string")
		throw invalid(`The \`inspect\` skip for \`${key}\` carried no \`fingerprint\`.`, op);
	return { key, version, reason, fingerprint };
}

function readInspectKnown(value: unknown): MinSyncStageInspectKnown {
	const op = "inspect";
	if (!isRecord(value)) throw invalid("The `inspect` response carried a known entry that is not an object.", op);
	const { key, version } = value;
	if (typeof key !== "string") throw invalid("A `known` entry carried no `key`.", op);
	if (version !== null && version !== undefined && typeof version !== "string") {
		throw invalid(`The \`known\` entry for \`${key}\` carried a non-text \`version\`.`, op);
	}
	return { key, version: typeof version === "string" ? version : null };
}

function readInspectReport(response: Record<string, unknown>): MinSyncStageInspectReport {
	const { items, failed, skipped, known } = response;
	if (!Array.isArray(items)) throw invalid("The `inspect` response carried no `items` list.", "inspect");
	if (!Array.isArray(failed)) throw invalid("The `inspect` response carried no `failed` list.", "inspect");
	if (!Array.isArray(skipped)) throw invalid("The `inspect` response carried no `skipped` list.", "inspect");
	if (!Array.isArray(known)) throw invalid("The `inspect` response carried no `known` list.", "inspect");
	return {
		items: items.map(readInspectItem),
		failed: failed.map(readInspectFailure),
		skipped: skipped.map(readInspectSkip),
		known: known.map(readInspectKnown),
	};
}

function readRecordedOutput(value: unknown, op = "commit"): MinSyncStageRecordedOutput {
	if (!isRecord(value)) throw invalid(`The \`${op}\` response carried no \`output\`.`, op);
	const { path, size, digest } = value;
	if (typeof path !== "string" || typeof size !== "number" || typeof digest !== "string") {
		throw invalid(`The \`${op}\` response carried an incomplete \`output\`.`, op);
	}
	return { path, size, digest };
}

function readFinishReport(response: Record<string, unknown>): MinSyncStageFinishReport {
	return {
		committed: readCount(response, "committed", "finish"),
		deleted: readCount(response, "deleted", "finish"),
		failed: readCount(response, "failed", "finish"),
		pending: readCount(response, "pending", "finish"),
	};
}

const INSPECT_MAX_BUFFER = 2 ** 31 - 1;

export function readMinSyncStage(
	binaryPath: string,
	stateDir: string,
	cwd: string,
	input: MinSyncStageInspectInput,
): MinSyncStageInspectReport {
	const portable = portableSpawnCommand(binaryPath, ["stage", "--state-dir", stateDir]);
	const request = JSON.stringify({
		op: "inspect",
		stage: input.stage,
		source_id: input.source_id,
		output_root: input.output_root,
		verify: input.verify,
	});
	const result = spawnSync(portable.command, [...portable.args], {
		cwd,
		input: `${request}\n`,
		encoding: "utf8",
		maxBuffer: INSPECT_MAX_BUFFER,
		stdio: ["pipe", "pipe", "pipe"],
		windowsHide: true,
	});
	const stderr = (result.stderr ?? "").slice(-STDERR_LIMIT).trim();
	if (result.signal === null && (result.status === 0 || result.status === 1)) {
		const answer = readInspectLine(result.stdout ?? "", stderr);
		if (answer !== null) return answer;
	}
	const failure = describeSpawnFailure(result);
	const message = isWindowsDllNotFoundExitCode(result.status)
		? minSyncWindowsRuntimeMissingError(failure.message).message
		: `${failure.message} ${EXTENDED_PROTOCOL_REQUIREMENT}`;
	throw new MinSyncStageError(failure.code, message, {
		op: "inspect",
		stderr,
		exitCode: result.status,
	});
}

export function readMinSyncStageAsync(
	binaryPath: string,
	stateDir: string,
	cwd: string,
	input: MinSyncStageInspectInput,
): Promise<MinSyncStageInspectReport> {
	const portable = portableSpawnCommand(binaryPath, ["stage", "--state-dir", stateDir]);
	const request = JSON.stringify({
		op: "inspect",
		stage: input.stage,
		source_id: input.source_id,
		output_root: input.output_root,
		verify: input.verify,
	});
	return new Promise((resolve, reject) => {
		const child = spawn(portable.command, [...portable.args], {
			cwd,
			stdio: ["pipe", "pipe", "pipe"],
			windowsHide: true,
		});
		trackLiveChild(child);
		const stdoutChunks: string[] = [];
		let stderr = "";
		let spawnError: Error | undefined;
		child.stdout.setEncoding("utf8");
		child.stderr.setEncoding("utf8");
		child.stdout.on("data", (chunk: string) => {
			stdoutChunks.push(chunk);
		});
		child.stderr.on("data", (chunk: string) => {
			stderr = (stderr + chunk).slice(-STDERR_LIMIT);
		});
		child.on("error", (error) => {
			spawnError = error;
		});
		child.on("close", (status, signal) => {
			untrackLiveChild(child);
			const trimmedStderr = stderr.trim();
			if (spawnError === undefined && signal === null && (status === 0 || status === 1)) {
				try {
					const answer = readInspectLine(stdoutChunks.join(""), trimmedStderr);
					if (answer !== null) {
						resolve(answer);
						return;
					}
				} catch (error) {
					reject(error);
					return;
				}
			}
			const failure = describeSpawnFailure({ error: spawnError, status, signal });
			const message = isWindowsDllNotFoundExitCode(status)
				? minSyncWindowsRuntimeMissingError(failure.message).message
				: `${failure.message} ${EXTENDED_PROTOCOL_REQUIREMENT}`;
			reject(
				new MinSyncStageError(failure.code, message, {
					op: "inspect",
					stderr: trimmedStderr,
					exitCode: status,
				}),
			);
		});
		child.stdin.on("error", () => {});
		child.stdin.end(`${request}\n`);
	});
}

function readInspectLine(stdout: string, stderr: string): MinSyncStageInspectReport | null {
	for (const line of stdout.split("\n")) {
		const text = line.trim();
		if (text.length === 0) continue;
		let value: unknown;
		try {
			value = JSON.parse(text);
		} catch {
			continue;
		}
		if (!isRecord(value)) continue;
		if (value.op === "inspect" && value.ok === true) return readInspectReport(value);
		if (value.ok === false) {
			const refused = refusal(value, "inspect", stderr);
			throw unsupportedOp(value, "inspect", refused, stderr) ?? refused;
		}
	}
	return null;
}

function describeSpawnFailure(result: {
	readonly status: number | null;
	readonly signal: NodeJS.Signals | null;
	readonly error?: Error | undefined;
}): { readonly code: string; readonly message: string } {
	if (result.error !== undefined) {
		return { code: "spawn_failed", message: `Running \`minsync stage\` failed: ${result.error.message}.` };
	}
	if (result.signal !== null) {
		return {
			code: "process_failed",
			message: `MinSync stage was killed by signal ${result.signal} before answering \`inspect\`.`,
		};
	}
	if (result.status !== null && result.status !== 0 && result.status !== 1) {
		return {
			code: "process_failed",
			message: `MinSync stage exited with code ${result.status} before answering \`inspect\`.`,
		};
	}
	return { code: "unsupported_protocol", message: "MinSync stage answered nothing to `inspect`." };
}
