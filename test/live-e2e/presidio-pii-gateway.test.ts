import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { createAutoRAGLite } from "../../src/core.ts";
import { loadMirrorIndex } from "../../src/mirror/index.ts";
import { createPiiVault } from "../../src/privacy/pii/index.ts";
import { createOutboundGateway } from "../../src/relay/outbound-gateway.ts";

const CLI_ENTRY = resolve(import.meta.dirname, "../../dist/cli/index.js");
const LIVE = process.env.AUTORAG_LIVE_E2E === "1" && existsSync(CLI_ENTRY);

function runCli(args: readonly string[], env: NodeJS.ProcessEnv, cwd: string): string {
	const result = spawnSync(process.execPath, [CLI_ENTRY, ...args], {
		cwd,
		env,
		encoding: "utf8",
		timeout: 120_000,
	});
	if (result.status !== 0) {
		throw new Error(`CLI failed (status=${result.status})\nstdout:\n${result.stdout}\nstderr:\n${result.stderr}`);
	}
	return result.stdout;
}

describe.skipIf(!LIVE)("Presidio PII engine live e2e over CLI, AutoRAGLite, and outbound gateway", () => {
	const roots: string[] = [];

	function makeTempDir(prefix: string): string {
		const dir = mkdtempSync(join(tmpdir(), prefix));
		roots.push(dir);
		return dir;
	}

	afterEach(() => {
		for (const dir of roots.splice(0)) {
			rmSync(dir, { recursive: true, force: true });
		}
	});

	it("redacts real parsed corpus documents through outbound gateway REST and MCP with reversible vault support", async () => {
		const root = makeTempDir("autorag-presidio-e2e-");
		const home = join(root, ".autorag-home");
		const configPath = join(home, "config.json");
		const docsDir = join(root, "docs");
		mkdirSync(home, { recursive: true });
		mkdirSync(docsDir, { recursive: true });

		const docContent = [
			"# HR Verification Record",
			"성명: 홍길동",
			"이메일: kim@corp.kr",
			"Phone: 010-1234-5678 / 회사 (02) 555-1234",
			"사업자등록번호: 220-81-62517",
			"법인등록번호: 130111-0006246",
			"입금계좌: 우리은행 1002-123-456789 / 카카오뱅크 3333-01-1234567",
			"가짜사업자: 123-45-67890",
			"운전면허번호: 11-22-123456-78",
			"여권번호: M123A4567",
			"외국인등록번호: 900101-5234561",
			"차량번호: 123허4567",
			"건강보험증번호: 1-2345678901",
			"사건번호: 2024가합12345",
			"주소: 서울 강남구 역삼동 123-45",
			"BTC: 1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa",
			"전각전화: ０１０－１２３４－５６７８",
			"Uncontextualized code: M123A4567 and 11-22-123456-78",
		].join("\n");
		writeFileSync(join(docsDir, "hr-record.md"), `${docContent}\n`, "utf8");

		const env: NodeJS.ProcessEnv = {
			...process.env,
			AUTORAG_HOME: home,
			AUTORAG_CONFIG: configPath,
		};
		delete env.OPENAI_API_KEY;
		delete env.AUTORAG_OPENAI_API_KEY;

		runCli(["init", "--search-paths", docsDir, "--force"], env, root);
		runCli(["refresh", "--method", "parsed", "--json"], env, root);

		const lite = createAutoRAGLite({ flags: { config: configPath }, env, cwd: root });
		const vault = createPiiVault();
		const gateway = createOutboundGateway({
			lite,
			tokens: [
				{ id: "redacted", label: "redacted", token: "tok-redacted" },
				{ id: "vaulted", label: "vaulted", token: "tok-vaulted", redactOptions: { vault } },
				{ id: "full", label: "full", token: "tok-full", mode: "full-access" },
			],
		});

		const readRedacted = await gateway({
			method: "POST",
			path: "/api/read",
			headers: { authorization: "Bearer tok-redacted", "content-type": "application/json" },
			body: JSON.stringify({ path: "hr-record.md" }),
		});
		expect(readRedacted.status).toBe(200);
		const redactedText = (JSON.parse(readRedacted.body) as { text: string }).text;
		expect(redactedText).toContain("성명: [KR_PERSON]");
		expect(redactedText).toContain("이메일: [EMAIL]");
		expect(redactedText).toContain("Phone: [KR_PHONE] / 회사 [KR_PHONE]");
		expect(redactedText).toContain("사업자등록번호: [KR_BRN]");
		expect(redactedText).toContain("법인등록번호: [KR_CRN]");
		expect(redactedText).toContain("입금계좌: 우리은행 [BANK_ACCOUNT] / 카카오뱅크 [BANK_ACCOUNT]");
		expect(redactedText).toContain("가짜사업자: 123-45-67890");
		expect(redactedText).toContain("운전면허번호: [KR_DRIVER_LICENSE]");
		expect(redactedText).toContain("여권번호: [KR_PASSPORT]");
		expect(redactedText).toContain("외국인등록번호: [KR_FRN]");
		expect(redactedText).toContain("차량번호: [KR_VEHICLE]");
		expect(redactedText).toContain("건강보험증번호: [KR_MEDICAL_INSURANCE]");
		expect(redactedText).toContain("사건번호: [KR_COURT_CASE]");
		expect(redactedText).toContain("주소: [KR_ADDRESS]");
		expect(redactedText).toContain("BTC: [CRYPTO]");
		expect(redactedText).toContain("전각전화: [KR_PHONE]");
		expect(redactedText).toContain("Uncontextualized code: M123A4567 and 11-22-123456-78");

		const readVaulted = await gateway({
			method: "POST",
			path: "/api/read",
			headers: { authorization: "Bearer tok-vaulted", "content-type": "application/json" },
			body: JSON.stringify({ path: "hr-record.md" }),
		});
		expect(readVaulted.status).toBe(200);
		const vaultedText = (JSON.parse(readVaulted.body) as { text: string }).text;
		expect(vaultedText).toContain("[EMAIL_1]");
		expect(vaultedText).toContain("[KR_PHONE_1]");
		expect(vault.deanonymize(vaultedText)).toBe(`${docContent}\n`);

		const readFull = await gateway({
			method: "POST",
			path: "/api/read",
			headers: { authorization: "Bearer tok-full", "content-type": "application/json" },
			body: JSON.stringify({ path: "hr-record.md" }),
		});
		expect(readFull.status).toBe(200);
		expect((JSON.parse(readFull.body) as { text: string }).text).toBe(`${docContent}\n`);

		const mcpRes = await gateway({
			method: "POST",
			path: "/mcp",
			headers: {
				authorization: "Bearer tok-redacted",
				"content-type": "application/json",
				accept: "application/json, text/event-stream",
			},
			body: JSON.stringify({
				jsonrpc: "2.0",
				id: 1,
				method: "tools/call",
				params: { name: "autorag.read", arguments: { path: join(docsDir, "hr-record.md") } },
			}),
		});
		expect(mcpRes.status).toBe(200);
		expect(mcpRes.headers["x-dazzi-access-mode"]).toBe("pii-redacted");
		expect(Number(mcpRes.headers["x-dazzi-pii-redacted-count"])).toBeGreaterThanOrEqual(7);
		expect(mcpRes.body).not.toContain("kim@corp.kr");
		expect(mcpRes.body).not.toContain("010-1234-5678");
		expect(mcpRes.body).not.toContain("220-81-62517");
		expect(mcpRes.body).not.toContain("1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa");
		expect(mcpRes.body).toContain("123-45-67890");
	});

	it("enforces three-tier privacy.piiMode dynamically on outbound boundaries while keeping local parsed mirrors intact", async () => {
		const root = makeTempDir("autorag-pii-3tier-e2e-");
		const home = join(root, ".autorag-home");
		const configPath = join(home, "config.json");
		const docsDir = join(root, "docs");
		mkdirSync(home, { recursive: true });
		mkdirSync(docsDir, { recursive: true });

		const doc =
			"성명: 홍길동\n주민등록번호: 900101-1234568\n입금계좌: 우리은행 1002-123-456789\n이메일: kim@corp.kr\n";
		const profilePath = join(docsDir, "profile.txt");
		writeFileSync(profilePath, doc, "utf8");

		const baseEnv: NodeJS.ProcessEnv = { ...process.env, AUTORAG_HOME: home, AUTORAG_CONFIG: configPath };
		delete baseEnv.OPENAI_API_KEY;
		delete baseEnv.AUTORAG_OPENAI_API_KEY;
		delete baseEnv.AUTORAG_PII_MODE;

		runCli(["init", "--search-paths", docsDir, "--force"], baseEnv, root);
		runCli(["refresh", "--method", "parsed", "--json"], baseEnv, root);

		const lite = createAutoRAGLite({ flags: { config: configPath }, env: baseEnv, cwd: root });
		const entry = Object.values(loadMirrorIndex(lite.config.workspacePath).entries).find((item) =>
			item.virtualPath.endsWith("profile.txt"),
		);
		expect(entry).toBeDefined();
		const mirrorFile = entry!.outputPath;
		expect(readFileSync(mirrorFile, "utf8")).toContain("홍길동");

		const allEnv: NodeJS.ProcessEnv = { ...baseEnv, AUTORAG_PII_MODE: "all" };
		const secondRefresh = JSON.parse(runCli(["refresh", "--method", "parsed", "--json"], allEnv, root)) as {
			parsed?: { written?: number };
		};
		expect(secondRefresh.parsed?.written ?? 0).toBe(0);
		expect(readFileSync(mirrorFile, "utf8")).toContain("홍길동");
		expect(readFileSync(mirrorFile, "utf8")).toContain("900101-1234568");

		const prevPiiMode = process.env.AUTORAG_PII_MODE;
		try {
			const gateway = createOutboundGateway({
				lite,
				tokens: [{ id: "full", label: "local-mcp-passthrough", token: "tok-full", mode: "full-access" }],
			});
			const mcpCall = () =>
				gateway({
					method: "POST",
					path: "/mcp",
					headers: {
						authorization: "Bearer tok-full",
						"content-type": "application/json",
						accept: "application/json, text/event-stream",
					},
					body: JSON.stringify({
						jsonrpc: "2.0",
						id: 1,
						method: "tools/call",
						params: { name: "autorag.read", arguments: { path: profilePath } },
					}),
				});

			process.env.AUTORAG_PII_MODE = "remote";
			const remoteRes = await mcpCall();
			expect(remoteRes.body).toContain("홍길동");
			expect(remoteRes.body).toContain("900101-1234568");

			process.env.AUTORAG_PII_MODE = "all";
			const allRes = await mcpCall();
			expect(allRes.body).toContain("[KR_PERSON]");
			expect(allRes.body).toContain("[KR_RRN]");
			expect(allRes.body).toContain("[BANK_ACCOUNT]");
			expect(allRes.body).toContain("[EMAIL]");
			expect(allRes.body).not.toContain("홍길동");
			expect(allRes.body).not.toContain("900101-1234568");
		} finally {
			if (prevPiiMode === undefined) delete process.env.AUTORAG_PII_MODE;
			else process.env.AUTORAG_PII_MODE = prevPiiMode;
		}
	});
});
