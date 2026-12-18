<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <strong>한국어</strong>
</p>

<p align="center">
  <img src="assets/autorag-agent-social-preview.png" alt="AutoRAG — Give your AI agent eyes for your files, emails & chats" width="100%" />
</p>

<p align="center">
  <strong>한글(HWP/HWPX), PDF, PPT, Word, 음성·영상, 카카오톡, 슬랙, Gmail, 코딩 세션까지 — Docker 없이 100% 로컬 검색.</strong><br/>
  단독 실행은 물론 <strong>Claude Code, Claude Duet, OpenCode, Codex, Cursor, Gemini CLI, Hermes</strong> 등 거의 모든 AI 에이전트와 MCP 클라이언트에 바로 연결됩니다.
</p>

<p align="center">
  <a href="https://www.npmjs.com/package/@autorag/librarian"><img src="https://img.shields.io/npm/v/@autorag/librarian.svg?style=flat-square&color=111216&labelColor=F3EB71" alt="npm version" /></a>
  <a href="https://github.com/Marker-Inc-Korea/AutoRAG/stargazers"><img src="https://img.shields.io/github/stars/Marker-Inc-Korea/AutoRAG?style=flat-square&logo=github&color=111216&labelColor=F3EB71" alt="GitHub stars" /></a>
  <a href="https://github.com/Marker-Inc-Korea/AutoRAG/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Marker-Inc-Korea/AutoRAG/ci.yml?branch=main&label=CI&style=flat-square&color=111216" alt="CI Status" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-111216.svg?style=flat-square" alt="License: Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/platforms-macOS%20%7C%20Linux%20%7C%20Windows-111216.svg?style=flat-square" alt="Platforms: macOS | Linux | Windows" />
  <a href="https://autorag-docs.nomadamas.org"><img src="https://img.shields.io/badge/docs-autorag--docs.nomadamas.org-111216.svg?style=flat-square" alt="Documentation" /></a>
</p>

<p align="center">
  <a href="#overview">개요</a> &nbsp;·&nbsp;
  <a href="#quick-start">빠른 시작</a> &nbsp;·&nbsp;
  <a href="#hippocamp-benchmark">벤치마크</a> &nbsp;·&nbsp;
  <a href="#why-autorag">왜 AutoRAG인가</a> &nbsp;·&nbsp;
  <a href="#under-the-hood">동작 원리</a> &nbsp;·&nbsp;
  <a href="#desktop-app-dazzi">데스크톱 앱 (Dazzi)</a> &nbsp;·&nbsp;
  <a href="legacy/README.md">Legacy v1</a>
</p>

---

<a id="overview"></a>
## 개요

코딩 에이전트는 코드베이스를 보고, 웹 검색은 인터넷을 봅니다. **AutoRAG는 그 밖에 내 컴퓨터에 쌓인 모든 한글(HWP), 오피스 문서, 카카오톡, 이메일, 채팅에 AI 에이전트의 눈을 달아줍니다.** 파일을 클라우드에 올리거나 Docker를 띄울 필요 없이, 지금 있는 폴더 그대로 로컬에서 검색합니다.

- **한글(HWP/HWPX) & 최종본 자동 판별:** *"계약서 초안(`임대차계약서_v2.hwp`)이랑 최종본 PDF 사이에 환불·해지 조항이 어떻게 바뀌었어?"* → 중복 파일 중 실제 최신본을 판별해 정확한 페이지를 인용합니다.
- **카카오톡 + 슬랙 + 파일 교차 검색:** *"작년 4분기 단가표 PPT랑 카카오톡·슬랙에서 할인율 합의했던 대화 찾아줘."* → 로컬 발표자료, 카카오톡 대화방, 슬랙, 이메일을 한 번에 뒤집니다.
- **회의 녹음 & 영상:** *"`고객사_보안미팅.mp3`에서 엔터프라이즈 보안 요건 얘기 나온 부분 찾아줘."* → 로컬 멀티모달 검색으로 정확한 시점을 짚어줍니다.
- **과거 코딩 세션 + 디스코드:** *"지난주 화요일 Claude Code 세션에서 인증 로직 뭐 바꿨는지, 디스코드에서 누가 언급했는지 찾아줘."* → 과거 AI 코딩 세션 기록과 팀 채팅을 함께 검색합니다.

### 지원하는 파일 & 데이터 소스

<p align="center">
  <img src="assets/autorag-agent-datasources.png" alt="Searches everywhere your work lives, in place: PDF & Office, Audio & Video, Gmail & Mail, Google Drive, iCloud Drive, Dropbox, Slack, Discord, Telegram, WhatsApp, KakaoTalk, Teams & iMessage, Coding Sessions, Notion, Obsidian, GitHub, Browser, RSS & Notes" width="100%" />
</p>

| 분류 | 지원 포맷 &amp; 플랫폼 |
|---|---|
| **한글 &amp; 문서** | **`.hwp`, `.hwpx`** (중첩 표까지 네이티브 파싱, 한컴오피스·Java 불필요), `.pdf`, `.docx` |
| **메신저** | **카카오톡** *(macOS)*, 슬랙(Slack), 디스코드(Discord), Teams, 텔레그램, WhatsApp, iMessage *(macOS)*, Lark / Feishu |
| **발표자료 &amp; 스프레드시트** | `.pptx`, `.xlsx`, `.xlsm`, `.xlsb`, `.xls`, `.ods`, `.csv`, `.tsv`, `.eml` |
| **메일 &amp; 클라우드 드라이브** | Gmail / IMAP 메일, Google Drive, iCloud Drive, Dropbox |
| **음성 &amp; 영상** | `.mp3`, `.m4a`, `.wav`, `.flac`, `.ogg`, `.mp4`, `.mov`, `.mkv`, `.webm` |
| **텍스트, 코드 &amp; 이미지** | `.md`, `.txt`, 소스 코드, `.png`, `.jpg`, `.webp` |
| **지식베이스 &amp; 코딩 세션** | Notion, Obsidian, Apple 메모 *(macOS)*, GitHub / Gists, 브라우저 방문 기록, RSS, 코딩 에이전트 세션 기록 |

소스별 상세 연동 방법과 macOS Finder 태그 도구는 [데이터소스 설정 가이드](docs/datasources/overview.md)를 참고하세요.

---

<a id="quick-start"></a>
## 빠른 시작

**macOS, Linux, Windows** (`RAM >= 8 GB`, Node `>= 24` 또는 Bun `>= 1.2`)에서 동작합니다. **Docker 불필요, 클라우드 업로드 없음.** Ollama / llama.cpp로 100% 오프라인 실행하거나 보유한 API 키(BYOK)를 연결할 수 있습니다.

### 1. 거의 모든 AI 에이전트에 1개 프롬프트로 연결

**Claude Code, Claude Duet, OpenCode, Codex, Cursor, Gemini CLI, Hermes** 및 모든 MCP 호환 클라이언트를 지원합니다. 아래 프롬프트를 에이전트에 붙여넣으면 [`skills/autorag-lite-setup/SKILL.md`](skills/autorag-lite-setup/SKILL.md)를 따라 원하는 폴더만 인덱싱하고 **AutoRAG Lite MCP 서버**를 자동 등록합니다.

```text
Install and register the AutoRAG Lite MCP server for this agent by following
https://raw.githubusercontent.com/Marker-Inc-Korea/AutoRAG/main/skills/autorag-lite-setup/SKILL.md
Ask me which folders to index, build the index, then verify with a real search.
Never move, rename, edit, or delete my documents.
```

<details>
<summary>자율 검색 에이전트 전체 설치를 원하시나요?</summary>

**전체 에이전트 설정** ([`autorag-setup`](skills/autorag-setup/SKILL.md)):

```text
Install and configure AutoRAG Agent on this computer by following
https://raw.githubusercontent.com/Marker-Inc-Korea/AutoRAG/main/skills/autorag-setup/SKILL.md
Ask me which folders to index and how to sign in to a model before you change anything.
When it is set up, run a test search and show me the result.
Never move, rename, edit, or delete my documents while setting up.
```

</details>

### 2. 터미널에서 단독 실행

```bash
bun install -g @autorag/librarian   # 또는: npm install -g @autorag/librarian

# 기존 폴더를 이동 없이 제자리에서 인덱싱 (Docker 없음, $0 로컬 임베딩)
autorag lite init --search-paths "$HOME/Documents" --workspace "$HOME/.autorag/workspace"
autorag refresh --json

# 하이브리드 검색 (SPLADE + 로컬 벡터 + 리랭커)
autorag lite retrieve "환불 승인 기준" --top-k 5 --json

# 또는 인터랙티브 TUI / MCP 서버 실행
autorag tui
autorag-mcp
```

---

<a id="hippocamp-benchmark"></a>
## HippoCamp 벤치마크

**42.4 GB** 규모의 실제 로컬 파일(`.pdf`, `.docx`, `.pptx`, `.xlsx`, `.mp3`, `.mp4`)을 다루는 **HippoCamp 벤치마크** 평가 결과입니다. 모든 시스템이 동일한 LLM(`qwen4-35b`)을 사용했으며, AutoRAG의 로컬 인덱싱 비용은 `$0`입니다.

<p align="center">
  <img src="assets/autorag-benchmark-speed-cost.png" alt="HippoCamp 속도와 비용: AutoRAG 중앙값 18.8초(3.6배 빠름), 총 비용 $1.36(2.2배 저렴) vs Claude Code 67.2초, $3.04" width="100%" />
</p>

<p align="center">
  <img src="assets/autorag-benchmark-accuracy.png" alt="HippoCamp 전체 정확도: AutoRAG 82.6%, Claude Code 80.6%, PageIndex 52.7%, RAG-Anything 46.0%" width="100%" />
</p>

| 시스템 | 중앙값 지연시간 (P50) | 상위 90% 지연시간 (P90) | 총 비용 | 정확도 |
|---|---:|---:|---:|---:|
| **AutoRAG** | **18.8s** (`3.6×` 빠름) | **71s** (`6.2×` 빠름) | **\$1.36** (`2.2×` 저렴) | **82.6%** |
| **Claude Code** | 67.2s | 7.4m | \$3.04 | 80.6% |
| **PageIndex** | 18.5s | 51.7s | \$5.91 | 52.7% |
| **RAG-Anything** | 15.7s | 25.9s | \$0.60 | 46.0% |

---

<a id="why-autorag"></a>
## 왜 AutoRAG인가?

| 기존에 많이 쓰는 방식 | 실제 파일·이메일·채팅에서 막히는 지점 |
|---|---|
| **`ripgrep`** (`rg`) | 코드와 텍스트에는 초고속이지만 `.hwp`, `.docx`, `.pptx`, `.pdf`, `.xlsx`, 음성·영상, 카카오톡·메일, 의미 기반 검색은 불가능합니다. |
| **`Claude Code` / `OpenCode`** | 코드베이스 전용으로 설계되어 대용량 바이너리·오피스·음성 폴더를 탐색할 때 느리고 비용이 급증합니다 (HippoCamp 기준 **3.6× 느리고 2.2× 비쌈**). |
| **`MarkItDown` + `Whisper`** | 단발성 파일 변환 도구로, 증분 동기화·하이브리드 인덱스·리랭킹·최신본 판별·메신저/메일 통합 검색이 없습니다. |
| **`RAGFlow` / `AnythingLLM`** | 무거운 Docker 스택과 별도 업로드가 필요해 내 폴더를 그대로 검색하거나 코딩 에이전트에 바로 붙이기 어렵습니다. |
| **AutoRAG** | **설치 한 번, 파일 이동 없음, Docker 없음.** HWP·오피스·PDF·음성·메일·카카오톡/슬랙을 로컬 미러로 미리 파싱하고 `$0` 하이브리드 검색 + 미러 `grep`을 결합해 **Claude Code보다 3.6× 빠르고 2.2× 저렴하게** 정확한 근거를 찾아옵니다. |

---

<a id="under-the-hood"></a>
## 동작 원리

대부분의 RAG 스택은 Docker 컨테이너 6개 위에 단순 `split → embed → top-k` 루프를 얹고, 대부분의 코딩 에이전트는 `ls`와 `grep`으로 폴더를 무작정 뒤집니다. AutoRAG는 **실전 로컬 검색 엔지니어링**과 전용 에이전트 루프를 결합했습니다:

1. **데이터 이주 없음, Docker 없음.** 로컬 폴더, 동기화된 클라우드 드라이브, 이메일([`mailcrawl`](docs/datasources/mailcrawl.md)), 카카오톡, 슬랙, Teams, 디스코드, 텔레그램, WhatsApp, iMessage, Notion, Obsidian, GitHub, 코딩 에이전트 세션([`wombat`](docs/datasources/wombat.md)) 등 각 소스 옆에 인덱스가 그대로 유지됩니다.
2. **사전 파싱 미러 + `grep` + `$0` 하이브리드 검색.** 문서(`.hwp`/`.hwpx`, `.pdf`, `.docx`, `.pptx`, `.xlsx` — [`kordoc`](https://github.com/chrisryugj/kordoc) 지원)와 미디어(음성·영상 시간 구간)를 [MinSync](https://github.com/Marker-Inc-Korea/minsync) + [im-not-llm](https://github.com/NomaDamas/im-not-llm)으로 증분 인덱싱합니다. **SPLADE 희소 검색**, **로컬 `EmbeddingGemma 2` 벡터**, **리랭커**, **파일명 프리페치**([`lightfind`](https://github.com/NomaDamas/lightfind)), **파싱 미러 대상 투명 `grep`**을 함께 사용합니다.
3. **쓸수록 똑똑해지는 검색 (`ranking.db`).** 후보군과 채널 순위, 노출 위치를 기록해 내 파일 환경에 맞게 하이브리드 검색을 적응시키고 LightGBM / XGBoost Learning-to-Rank 모델로 내보낼 수 있습니다 ([문서](docs/retrieval/learning-to-rank.md)).
4. **최신본·중복 문서 자동 판별 ([`dupey`](https://github.com/NomaDamas/dupey)).** `제안서_최종`, `제안서_v3`, `제안서 (1)`처럼 흩어진 사본을 묶어 낡은 버전 대신 실제 최신본을 인용합니다.
5. **OS 커널 읽기 전용 샌드박스 + 2단계 검증 답변.** 빠른 초안 답변을 스트리밍한 뒤 `EvidenceLedger`로 근거를 제자리 검증하며, 기본적으로 쓰기가 차단된 OS 샌드박스(macOS `sandbox-exec`, Linux `bwrap`, Windows Low Integrity) 안에서 실행됩니다.

---

<a id="desktop-app-dazzi"></a>
## 데스크톱 앱 (Dazzi)

[**Dazzi**](https://dazziapp.com)는 이 저장소의 Apache-2.0 엔진으로 만든 공식 macOS · Windows 데스크톱 파일 관리자입니다.

<p align="center">
  <a href="https://dazziapp.com"><img src="assets/app/hero-ko.webp" alt="Dazzi 데스크톱 앱 한국어 UI: 왼쪽 폴더 목록, 오른쪽 AutoRAG 인용 답변" width="100%" /></a>
</p>

- **인라인 인용 검색** — 파일이나 폴더를 끌어다 질문하고, 인용 번호를 클릭해 해당 구절로 바로 이동합니다.
- **모든 파일 즉시 미리보기** — 스페이스바 한 번으로 HWP, PDF, 오피스, 음성, 영상, 마크다운, 코드를 네이티브로 확인합니다.
- **중복 버전 자동 정리** — 비슷한 문서를 자동으로 묶고 최신본을 표시하며 변경점 요약을 제공합니다. [**Dazzi 다운로드 →**](https://dazziapp.com/download/)

---

## 하나의 엔진, 모든 인터페이스

| 인터페이스 | 용도 | 시작하기 |
|---|---|---|
| **MCP 서버** | Claude Code, Claude Duet, OpenCode, Codex, Cursor, Gemini CLI, Hermes에 내 파일·이메일·채팅 검색 연결 | [`autorag-mcp`](docs/agents/mcp-server.md) · [Glama 디렉토리](https://glama.ai/mcp/servers/Marker-Inc-Korea/AutoRAG) |
| **CLI &amp; Lite** | 스크립트 자동화, 인덱싱, 하이브리드 검색, 중복 스캔, LTR 내보내기 | [CLI 레퍼런스](docs/reference/cli.md) |
| **터미널 UI** | 터미널에서 바로 쓰는 대화형 검색 세션 | [`autorag tui`](docs/guide/installation.md) |
| **TypeScript SDK** | 앱에 라이브러리언이나 커스텀 `RetrievalMethod` 임베드 | [TypeScript API](docs/reference/typescript-api.md) |
| **메신저 브리지** | 텔레그램, 디스코드, WhatsApp에서 내 컴퓨터 파일에 질문 | [메신저 브리지](docs/agents/messengers.md) |
| **데스크톱 앱** | macOS · Windows 네이티브 AI 파일 관리자 | [**dazziapp.com**](https://dazziapp.com) |

[![Marker-Inc-Korea/AutoRAG MCP server](https://glama.ai/mcp/servers/Marker-Inc-Korea/AutoRAG/badges/score.svg)](https://glama.ai/mcp/servers/Marker-Inc-Korea/AutoRAG)

---

### Starred by builders from

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/stargazers/stargazer-affiliations.png" />
    <img src="assets/stargazers/stargazer-affiliations.gif" width="840" alt="Selected companies and universities from self-reported AutoRAG stargazer affiliations on GitHub. Stars are personal." />
  </picture>
</p>

> [!NOTE]
> **기존 Python AutoRAG (RAG AutoML / 파이프라인 최적화 도구)를 찾고 계신가요?**
> [`legacy/`](legacy/)에서 계속 유지보수됩니다 (`pip install AutoRAG`, 버그 수정 및 PyPI 릴리즈). [`legacy/README.md`](legacy/README.md)를 참고하세요.

## 문서 &amp; 커뮤니티

- **아키텍처 &amp; RAG:** [동작 구조](docs/contributing/architecture.md) · [인덱싱](docs/indexing/overview.md) · [검색 기법](docs/retrieval/overview.md) · [Jev 의사결정](docs/retrieval/jev.md) · [검색 메모리](docs/retrieval/memory.md) · [Learning to Rank](docs/retrieval/learning-to-rank.md) · [권한 모델](docs/agents/permissions.md)
- **레퍼런스:** [설치](docs/guide/installation.md) · [CLI](docs/reference/cli.md) · [설정](docs/reference/configuration.md) · [MCP &amp; Lite](docs/agents/mcp-server.md) · [데이터소스](docs/datasources/overview.md) · [모델](docs/guide/models.md) · [문제 해결](docs/guide/troubleshooting.md)
- **기여 &amp; 보안:** [CONTRIBUTING.md](CONTRIBUTING.md) · [MAINTAINERS](MAINTAINERS) · [AI_POLICY.md](AI_POLICY.md) · [SECURITY.md](SECURITY.md) · [SBOM &amp; 공급망](docs/contributing/supply-chain.md) · [Discussions](https://github.com/Marker-Inc-Korea/AutoRAG/discussions)

Built on [Pi](https://github.com/earendil-works/pi-mono), [MinSync](https://github.com/Marker-Inc-Korea/minsync), [im-not-llm](https://github.com/NomaDamas/im-not-llm), [lightfind](https://github.com/NomaDamas/lightfind), [dupey](https://github.com/NomaDamas/dupey), [kordoc](https://github.com/chrisryugj/kordoc), and more ([notices](docs/contributing/supply-chain.md#licenses-and-notices)).

## 라이선스

AutoRAG Agent는 [Apache-2.0](LICENSE)이며, `legacy/` 역시 [Apache-2.0](legacy/LICENSE)입니다. 서드파티 고지: [`NOTICE`](NOTICE).
