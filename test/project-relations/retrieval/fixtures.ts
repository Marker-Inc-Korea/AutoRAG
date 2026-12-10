import { existsSync, mkdtempSync, readdirSync, realpathSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ParsedMirrorIndex } from "../../../src/mirror/index-store.ts";
import type {
	RegisterResourceInput,
	RelationsRepository,
	ResolveProjectScopeInput,
} from "../../../src/project-relations/ports.ts";
import type { RetrievalPort } from "../../../src/project-relations/retrieval/index.ts";
import type {
	Project,
	ProjectScope,
	ProjectSnapshot,
	Resource,
	ScopeEntry,
} from "../../../src/project-relations/types.ts";
import type { RetrievalOptions, RetrievalResult } from "../../../src/retrieval/types.ts";

export function makeWorkspace(): string {
	return mkdtempSync(join(tmpdir(), "relations-retrieval-"));
}

export function writeFixture(dir: string, name: string, content: string): string {
	const path = join(dir, name);
	writeFileSync(path, content);
	return path;
}

export class FakeRepository implements RelationsRepository {
	readonly registered: RegisterResourceInput[] = [];
	readonly scopeInputs: ResolveProjectScopeInput[] = [];
	readonly resources = new Map<string, Resource>();
	project: Project | undefined;
	scopeEntries: (resources: Map<string, Resource>) => ScopeEntry[] = () => [];

	async registerResource(input: RegisterResourceInput): Promise<Resource> {
		this.registered.push(input);
		const existing = this.resources.get(input.locator);
		if (existing !== undefined && existing.sourceKind !== input.sourceKind) {
			throw new Error(`conflicting source kind for ${input.locator}`);
		}
		const resource: Resource = {
			resourceId: existing?.resourceId ?? `res-${this.resources.size + 1}`,
			...input,
		};
		this.resources.set(input.locator, resource);
		return resource;
	}

	async listResources(): Promise<readonly Resource[]> {
		return [...this.resources.values()];
	}

	async saveProject(project: Project): Promise<void> {
		this.project = project;
	}

	async listProjects(): Promise<readonly Project[]> {
		return this.project === undefined ? [] : [this.project];
	}

	async readProjectSnapshot(projectId: string): Promise<ProjectSnapshot> {
		if (this.project === undefined || this.project.projectId !== projectId) {
			throw new Error(`unknown project ${projectId}`);
		}
		return { project: this.project, resources: [...this.resources.values()], autoDecisions: [], overrides: [] };
	}

	async saveAutoDecisions(): Promise<{ readonly savedCount: number }> {
		throw new Error("not used by retrieval");
	}

	async setOverride(): Promise<never> {
		throw new Error("not used by retrieval");
	}

	async resolveProjectScope(input: ResolveProjectScopeInput): Promise<ProjectScope> {
		this.scopeInputs.push(input);
		return {
			projectId: input.projectId,
			contextVersion: input.contextVersion,
			entries: this.scopeEntries(this.resources),
			diagnostics: [],
		};
	}

	byLocator(locator: string): Resource {
		const resource = this.resources.get(locator);
		if (resource === undefined) throw new Error(`not registered: ${locator}`);
		return resource;
	}
}

export class FakeEngine implements RetrievalPort {
	readonly calls: { query: string; options: RetrievalOptions | undefined }[] = [];
	private readonly responses: readonly (readonly RetrievalResult[])[];

	constructor(responses: readonly (readonly RetrievalResult[])[]) {
		this.responses = responses;
	}

	async retrieve(query: string, options?: RetrievalOptions) {
		const results = this.responses[this.calls.length] ?? [];
		this.calls.push({ query, options });
		return { results: [...results], diagnostics: [], unsearched: [] };
	}
}

export function mirrorOf(workspace: string, extraNames: readonly string[] = []): () => ParsedMirrorIndex {
	return () => {
		const names = [...readdirSync(workspace), ...extraNames];
		return {
			version: 1,
			entries: Object.fromEntries(
				names.map((name) => [
					`/corpus/${name}`,
					{
						virtualPath: `/corpus/${name}`,
						sourcePath: join(workspace, name),
						outputPath: `/mirror/${name}.md`,
						parserName: "fixture",
						sourceMtimeNs: 0,
						sourceSizeBytes: 0,
						updatedAt: "2026-12-10T00:00:00.000Z",
					},
				]),
			),
		};
	};
}

export function fileHit(path: string, chunk: string, content: string, score = 1): RetrievalResult {
	return {
		id: `minsync:/corpus/${chunk}`,
		content,
		source: existsSync(path) ? realpathSync(path) : path,
		score,
		metadata: { method: "minsync", virtualPath: `/corpus/${chunk.split(":")[0]}` },
	};
}

export function datasourceHit(identity: string, content: string): RetrievalResult {
	return { id: identity, content, source: identity, score: 1, metadata: { method: "mailcrawl" } };
}

export const KICKOFF_EML = [
	"Message-ID: <kickoff-001@acme.example>",
	"From: Kim Minji <minji@acme.example>",
	"To: Lee Jun <jun@studio.example>",
	"Subject: =?UTF-8?B?W0FDTUVdIOusvOulmCDrjIDsi5zrs7Trk5wg7LCp7IiYIEFDTUUtREFTSC0yMDI2?=",
	"Date: Mon, 02 Mar 2026 09:00:00 +0900",
	"MIME-Version: 1.0",
	'Content-Type: multipart/mixed; boundary="outer"',
	"",
	"--outer",
	"Content-Type: text/plain; charset=utf-8",
	"",
	"안녕하세요.",
	"",
	"고객사: ACME 물류",
	"기간: 2026-03-02 ~ 2026-04-30",
	"첨부한 요구사항정의서_v1.docx 를 검토 부탁드립니다.",
	"--outer",
	'Content-Type: multipart/mixed; boundary="inner"',
	"",
	"--inner",
	"Content-Type: application/pdf",
	'Content-Disposition: attachment; filename="견적서_ACME_v2.pdf"',
	"Content-Transfer-Encoding: base64",
	"",
	"JVBERi0xLjQK",
	"--inner",
	"Content-Type: application/vnd.openxmlformats-officedocument.wordprocessingml.document",
	"Content-Disposition: attachment; filename*=UTF-8''%EC%9D%BC%EC%A0%95%ED%91%9C.docx",
	"Content-Transfer-Encoding: base64",
	"",
	"UEsDBAo=",
	"--inner--",
	"--outer--",
	"",
].join("\r\n");

export const REPLY_EML = [
	"Message-ID: <reply-002@studio.example>",
	"In-Reply-To: <kickoff-001@acme.example>",
	"References: <kickoff-001@acme.example>",
	"From: Lee Jun <jun@studio.example>",
	"To: Kim Minji <minji@acme.example>",
	"Subject: Re: ACME-DASH-2026 착수",
	"Date: Tue, 03 Mar 2026 10:30:00 +0900",
	"Content-Type: text/plain; charset=utf-8",
	"",
	"검토 후 회신드립니다. 화면설계서_v3.pdf 도 함께 보겠습니다.",
	"",
].join("\r\n");

export const KAKAO_PC = [
	"ACME 협업방 님과 카카오톡 대화",
	"저장한 날짜 : 2026-03-10 18:00:00",
	"",
	"--------------- 2026년 3월 2일 월요일 ---------------",
	"[김민지] [오전 9:10] ACME-DASH-2026 착수합니다",
	"[이준] [오전 9:12] 견적서_ACME_v2.pdf 확인했어요",
	"두 번째 줄도 같은 메시지입니다",
	"[김민지] [오후 4:40] 다른 건 BETA-CRM-07 일정 공유드려요",
	"--------------- 2026년 3월 3일 화요일 ---------------",
	"[이준] [오후 1:05] 기간: 2026-03-03 ~ 2026-03-20",
	"",
].join("\n");

export const KAKAO_MOBILE = [
	"2026. 3. 2. 오전 9:10, 김민지 : 회의록_0302.docx 올렸습니다",
	"2026. 3. 2. 오전 9:15: 이준님이 들어왔습니다.",
	"2026. 3. 2. 오후 2:00, 이준 : 넵",
	"",
].join("\n");
