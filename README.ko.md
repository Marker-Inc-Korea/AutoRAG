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
  <strong>내 문서·이메일·채팅에 맞춰 로컬 소형 모델을 파인튜닝해 검색을 '과적합'시키는 셀프 이볼빙 로컬 RAG.</strong><br/>
  한글(HWP/HWPX), PDF, PPT, Word, 음성·영상, 카카오톡, 슬랙, 이메일, 코딩 기록까지 단독으로 쓰거나 <strong>Claude Code, Claude Duet, OpenCode, Codex, Cursor, Gemini CLI, Hermes</strong> 등 거의 모든 AI 에이전트에 바로 붙일 수 있어요.
</p>

<p align="center">
  <a href="https://www.npmjs.com/package/@autorag/librarian"><img src="https://img.shields.io/npm/v/@autorag/librarian.svg?style=flat-square&color=111216&labelColor=F3EB71" alt="npm version" /></a>
  <a href="https://github.com/Marker-Inc-Korea/AutoRAG/stargazers"><img src="https://img.shields.io/github/stars/Marker-Inc-Korea/AutoRAG?style=flat-square&logo=github&color=111216&labelColor=F3EB71" alt="GitHub stars" /></a>
  <a href="https://github.com/Marker-Inc-Korea/AutoRAG/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Marker-Inc-Korea/AutoRAG/ci.yml?branch=main&label=CI&style=flat-square&color=111216" alt="CI Status" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-111216.svg?style=flat-square" alt="License: Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/platforms-macOS%20%7C%20Linux%20%7C%20Windows-111216.svg?style=flat-square" alt="Platforms: macOS | Linux | Windows" />
  <a href="https://autorag-docs.nomadamas.org"><img src="https://img.shields.io/badge/docs-autorag--docs.nomadamas.org-111216.svg?style=flat-square" alt="Documentation" /></a>
  <a href="https://discord.gg/P4DYXfmSAs"><img src="https://img.shields.io/badge/Discord-AutoRAG-111216.svg?style=flat-square&logo=discord&logoColor=white" alt="AutoRAG Discord" /></a>
  <a href="https://www.reddit.com/r/autorag"><img src="https://img.shields.io/badge/Reddit-r%2Fautorag-111216.svg?style=flat-square&logo=reddit&logoColor=white" alt="r/autorag Subreddit" /></a>
</p>

<p align="center">
  <a href="#overview">소개</a> &nbsp;·&nbsp;
  <a href="#corpus-overfitting">자동 과적합 (LTR · Query-LoRA)</a> &nbsp;·&nbsp;
  <a href="#quick-start">빠른 시작</a> &nbsp;·&nbsp;
  <a href="#finetuning-benchmark">벤치마크</a> &nbsp;·&nbsp;
  <a href="#why-autorag">왜 AutoRAG인가요</a> &nbsp;·&nbsp;
  <a href="#under-the-hood">어떻게 작동하나요</a> &nbsp;·&nbsp;
  <a href="#desktop-app-dazzi">데스크톱 앱 (Dazzi)</a> &nbsp;·&nbsp;
  <a href="legacy/README.md">Legacy v1</a>
</p>

---

<a id="overview"></a>
## 소개

보통의 로컬 검색 도구나 '세컨드 브레인' 앱은 누구의 컴퓨터에서나 똑같이 돌아가요. 고정된 범용 임베딩 모델과 수동으로 맞춘 랭킹 수식에 머물러, 내가 어떻게 일하는지 전혀 학습하지 못하죠. 반대로 코딩 에이전트는 한글·PPT·PDF·카카오톡·음성 파일 폴더를 `ls`와 `grep`으로 무작정 뒤지다 시간과 토큰 비용을 크게 써버려요.

**AutoRAG는 내 문서와 내 질문 방식에 검색 파이프라인 자체를 의도적으로 '과적합(overfit)'시키는 셀프 이볼빙(self-evolving) RAG예요.** PDF·한글·오피스·음성·메일·채팅·코딩 기록을 검색할수록 실제 사용 기록에서 스스로 배우고, 내 컴퓨터에서 가벼운 소형 모델을 파인튜닝해 우리만의 용어·파일 구조·질문 습관에 맞춰 검색 정확도를 계속 끌어올려요.

- **한글(HWP/HWPX) & 최신본 찾기:** *"계약서 초안(`임대차계약서_v2.hwp`)이랑 최종본 PDF 사이에 환불·해지 조항이 어떻게 바뀌었어?"* → 비슷한 사본들 중에서 진짜 최신본을 골라 해당 페이지를 바로 짚어줘요.
- **카카오톡 + 슬랙 + 파일 한 번에 찾기:** *"작년 4분기 단가표 PPT랑 카카오톡·슬랙에서 할인율 합의했던 대화 찾아줘."* → 내 컴퓨터 발표자료, 카카오톡 대화방, 슬랙, 이메일을 한 번에 뒤져요.
- **회의 녹음 & 영상 찾기:** *"`고객사_보안미팅.mp3`에서 엔터프라이즈 보안 요건 얘기 나온 부분 찾아줘."* → 음성·영상도 로컬에서 검색해 정확한 구간을 찾아줘요.
- **지난 코딩 기록 + 디스코드:** *"지난주 화요일 Claude Code에서 인증 로직 뭐 바꿨는지, 디스코드에서 누가 얘기한 것도 같이 찾아줘."* → 예전에 AI랑 작업한 코딩 기록과 팀 채팅을 함께 찾아요.

### 이런 파일과 앱을 다 찾을 수 있어요

<p align="center">
  <img src="assets/autorag-agent-datasources.png" alt="Searches everywhere your work lives, in place: PDF & Office, Audio & Video, Gmail & Mail, Google Drive, iCloud Drive, Dropbox, Slack, Discord, Telegram, WhatsApp, KakaoTalk, Teams & iMessage, Coding Sessions, Notion, Obsidian, GitHub, Browser, RSS & Notes" width="100%" />
</p>

| 분류 | 지원 포맷 &amp; 앱 |
|---|---|
| **한글 &amp; 문서** | **`.hwp`, `.hwpx`** (한컴오피스·Java 없이 중첩 표까지 그대로 읽어요), `.pdf`, `.docx` |
| **메신저** | **카카오톡** *(macOS)*, 슬랙(Slack), 디스코드(Discord), Teams, 텔레그램, WhatsApp, iMessage *(macOS)*, Lark / Feishu |
| **발표자료 &amp; 엑셀** | `.pptx`, `.xlsx`, `.xlsm`, `.xlsb`, `.xls`, `.ods`, `.csv`, `.tsv`, `.eml` |
| **메일 &amp; 클라우드 드라이브** | Gmail / IMAP 메일, Google Drive, iCloud Drive, Dropbox |
| **음성 &amp; 영상** | `.mp3`, `.m4a`, `.wav`, `.flac`, `.ogg`, `.mp4`, `.mov`, `.mkv`, `.webm` |
| **텍스트, 코드 &amp; 이미지** | `.md`, `.txt`, 소스 코드, `.png`, `.jpg`, `.webp` |
| **메모 &amp; 코딩 기록** | Notion, Obsidian, Apple 메모 *(macOS)*, GitHub / Gists, 브라우저 방문 기록, RSS, AI 코딩 기록 |

앱별 연동 방법이나 macOS Finder 태그 기능은 [연동 가이드](docs/datasources/overview.md)에서 자세히 볼 수 있어요.

---

<a id="corpus-overfitting"></a>
## 내 문서에 맞춰 자동 '과적합'되는 검색 (소형 모델 파인튜닝)

일반적인 머신러닝에서는 과적합을 피해야 하지만, 내 파일과 업무 문서를 찾는 검색에서는 **내 코퍼스에 과적합되는 게 곧 최선**이에요. 인터넷 전체에서 평균적으로 잘 맞는 검색기가 아니라, 우리 팀의 프로젝트 코드명·약어·계약서 양식·자주 묻는 질문 방식에 딱 맞춰진 검색기가 필요하니까요.

AutoRAG는 평소 검색 기록을 로컬에서 학습 루프로 바꿔 소형 검색 모델을 파인튜닝해요:

| 단계 | 무엇을 파인튜닝하나요 | 내 노트북에서 빠르고 안전하게 도는 이유 |
|---|---|---|
| **1. 로컬 시그널 로그 (`ranking.db` + `memory.json`)** | 매 검색마다 후보 풀, dense·SPLADE·BM25·리랭커 순위, 노출 위치, Jev가 검증한 인용 근거(`0–3` 등급 라벨)를 기록 | 로컬 SQLite에만 저장(클라우드 전송 없음), 기본 활성화 |
| **2. Learning-to-Rank GBDT (`autorag ltr`)** | 다중 검색 채널 피처로 5-seed `XGBoost rank:ndcg` (LambdaMART) 랭커 학습 (`LightGBM LambdaRank` 내보내기 지원) | Python 설치 없이 **WebAssembly로 인프로세스 학습**, 최신 20% 홀드아웃 **95% 부트스트랩 신뢰구간(CI) 게이트** 통과 시에만 반영, 설정 시 백그라운드 **자동 재학습(`ltr.autoTrain`)** |
| **3. 재임베딩 없는 Query-LoRA (`autorag htmem`)** | 검증된 질문-근거 쌍으로 **쿼리 인코더에만** 가벼운 **Query-LoRA** 어댑터(상위 9개 레이어, 듀얼 스페이스 하드 네거티브 마이닝)를 파인튜닝 | 기존 MinSync LanceDB 문서 벡터를 **고정(frozen)**해 **전체 문서 재임베딩 불필요**, 검증 nDCG@10 개선(`val_gate_min_gain = 0.002`)이 없으면 자동으로 기존 임베딩으로 롤백 |

```bash
# 검색 로그로 인프로세스 WASM XGBoost LTR 랭커 학습 및 자동 재학습 켜기
autorag ltr train
autorag ltr enable && autorag ltr auto-train on

# 옵트인: 기존 문서 벡터를 재임베딩하지 않고 Query-LoRA 어댑터 파인튜닝
autorag htmem train --enable
```

자세히 보기: [Learning to Rank](docs/retrieval/learning-to-rank.md) · [Query-LoRA 적응 (`ht-mem`)](docs/retrieval/query-lora.md) · [검색 메모리](docs/retrieval/memory.md)

---

<a id="quick-start"></a>
## 빠른 시작

**macOS, Linux, Windows** (`RAM 8GB 이상`, Node `24+` 또는 Bun `1.2+`)에서 돌아가요. **Docker도, 클라우드 업로드도 필요 없어요.** Ollama / llama.cpp로 완전 오프라인으로 쓰거나, 가지고 있는 API 키를 그대로 연결하면 돼요.

### 1. 쓰고 있는 AI 에이전트에 프롬프트 한 번으로 붙이기

**Claude Code, Claude Duet, OpenCode, Codex, Cursor, Gemini CLI, Hermes** 등 거의 모든 MCP 에이전트에서 바로 쓸 수 있어요. 아래 프롬프트를 그대로 붙여넣으면 [`skills/autorag-lite-setup/SKILL.md`](skills/autorag-lite-setup/SKILL.md)를 따라 원하는 폴더만 인덱싱하고 **AutoRAG Lite MCP 서버**를 알아서 등록해 줘요.

```text
Install and register the AutoRAG Lite MCP server for this agent by following
https://raw.githubusercontent.com/Marker-Inc-Korea/AutoRAG/main/skills/autorag-lite-setup/SKILL.md
Ask me which folders to index, build the index, then verify with a real search.
Never move, rename, edit, or delete my documents.
```

<details>
<summary>에이전트 전체 기능을 직접 설치하고 싶다면?</summary>

**전체 에이전트 설정** ([`autorag-setup`](skills/autorag-setup/SKILL.md)):

```text
Install and configure AutoRAG Agent on this computer by following
https://raw.githubusercontent.com/Marker-Inc-Korea/AutoRAG/main/skills/autorag-setup/SKILL.md
Ask me which folders to index and how to sign in to a model before you change anything.
When it is set up, run a test search and show me the result.
Never move, rename, edit, or delete my documents while setting up.
```

</details>

### 2. 터미널에서 바로 쓰기

```bash
bun install -g @autorag/librarian   # 또는: npm install -g @autorag/librarian

# 파일 옮길 필요 없이 지금 폴더 그대로 인덱싱 (Docker 없음, $0 로컬 임베딩)
autorag lite init --search-paths "$HOME/Documents" --workspace "$HOME/.autorag/workspace"
autorag refresh --json

# 하이브리드 검색 (SPLADE + 로컬 벡터 + 리랭커)
autorag lite retrieve "환불 승인 기준" --top-k 5 --json

# 터미널 UI(TUI)나 MCP 서버 실행
autorag tui
autorag-mcp
```

---

<a id="finetuning-benchmark"></a>
## 소형 모델 파인튜닝 벤치마크 (LTR &amp; Query-LoRA)

엄격한 제로 리키지(zero-leakage) 분할 기준 평가 결과예요. **AutoRAG LTR**(`autorag ltr`, 인프로세스 WASM XGBoost)은 **Salesforce HERB**(학습에 전혀 등장하지 않은 8개 제품군, `n=418` 쿼리)에서, **재임베딩 없는 Query-LoRA**(`autorag htmem`, 문서 벡터 동결·재임베딩 `0초`)는 **MultiHop-RAG**, **LegalBench-RAG**, **HERB 3A / 3B**에서 평가했어요.

<p align="center">
  <img src="assets/autorag-benchmark-adaptation.png" alt="AutoRAG 소형 모델 파인튜닝 벤치마크: LTR로 HERB 종합 답변 정확도 +32.1%(23.0→30.4), 검색 nDCG@10 +3.9%~+5.1% 상승; 재임베딩 없는 Query-LoRA로 MultiHop-RAG +24.3%p(0.629→0.872), LegalBench-RAG +18.3%p(0.433→0.616), HERB 3B 2.5배(0.154→0.389), HERB 3A 2.0배(0.131→0.266) 향상" width="100%" />
</p>

- **Learning-to-Rank (`autorag ltr`):** WebAssembly 인프로세스로 **5.9초** 만에 학습하며, 여러 문서를 종합하는 HERB Content 질문 답변 정확도를 **`+32.1%`** (`23.0 → 30.4`, `p = 0.027`), 인용 근거 `nDCG@10`을 **`+5.1%`** (`p < 0.0001`) 끌어올리고 답변 포기(false abstention)를 **`-16.1%`** 줄였어요.
- **재임베딩 없는 Query-LoRA (`autorag htmem`):** 기존 문서 벡터를 그대로 둔 채(**재임베딩 `0초`**) 쿼리 인코더만 적응시켜 dense `nDCG@10`을 **`+18.3%p ~ +24.3%p`** (HERB 3A/3B 기준 **`2.0×–2.5×`**) 향상시켰으며, 전체 문서를 다시 임베딩하는 `Sym-LoRA`를 4개 중 3개(Dual 기준 4/4) 스위트에서 앞섰어요.

---

<a id="hippocamp-benchmark"></a>
## HippoCamp 벤치마크

실제 로컬 파일 **42.4GB**(`.pdf`, `.docx`, `.pptx`, `.xlsx`, `.mp3`, `.mp4`)로 평가한 **HippoCamp 벤치마크** 결과예요. 모든 도구가 같은 LLM(`qwen4-35b`)을 썼고, AutoRAG의 로컬 인덱싱 비용은 `$0`이에요.

<p align="center">
  <img src="assets/autorag-benchmark-speed-cost.png" alt="HippoCamp 속도와 비용: AutoRAG 중앙값 18.8초(3.6배 빠름), 총 비용 $1.36(2.2배 저렴) vs Claude Code 67.2초, $3.04" width="100%" />
</p>

<p align="center">
  <img src="assets/autorag-benchmark-accuracy.png" alt="HippoCamp 전체 정확도: AutoRAG 82.6%, Claude Code 80.6%, PageIndex 52.7%, RAG-Anything 46.0%" width="100%" />
</p>

| 시스템 | 응답 속도 (P50) | P90 속도 | 총 비용 | 정확도 |
|---|---:|---:|---:|---:|
| **AutoRAG** | **18.8s** (`3.6×` 빠름) | **71s** (`6.2×` 빠름) | **\$1.36** (`2.2×` 저렴) | **82.6%** |
| **Claude Code** | 67.2s | 7.4m | \$3.04 | 80.6% |
| **PageIndex** | 18.5s | 51.7s | \$5.91 | 52.7% |
| **RAG-Anything** | 15.7s | 25.9s | \$0.60 | 46.0% |

---

<a id="why-autorag"></a>
## 왜 AutoRAG인가요?

| 보통 많이 쓰는 방법 | 내 파일·이메일·채팅에서 막히는 이유 |
|---|---|
| **`ripgrep`** (`rg`) | 코드나 텍스트 파일에선 엄청 빠르지만, `.hwp`, `.docx`, `.pptx`, `.pdf`, `.xlsx`, 음성·영상, 카카오톡·이메일, 의미 검색은 못 해요. |
| **`Claude Code` / `OpenCode`** | 코드 작업용이라 용량 큰 문서·PPT·음성 폴더를 일일이 뒤지면 너무 느리고 토큰 비용이 확 올라가요 (HippoCamp 기준 **3.6배 느리고 2.2배 비쌈**). |
| **`MarkItDown` + `Whisper`** | 파일 하나씩 텍스트로 바꿔주는 도구라, 바뀐 파일 자동 반영·하이브리드 검색·최신본 판별·메신저/메일 통합 검색까지는 안 돼요. |
| **`RAGFlow` / `AnythingLLM` / 세컨드 브레인 앱** | Docker를 잔뜩 띄우거나 파일을 별도 공간으로 옮겨야 하고, 범용 임베딩·고정 랭킹만 써서 내 문서와 질문 습관에 맞춰 학습되지 않아요. |
| **AutoRAG** | **설치 한 번, 폴더 그대로, Docker 없음 — 그리고 내 문서에 맞게 스스로 학습.** HWP·오피스·PDF·음성·메일·카카오톡/슬랙을 로컬에 미리 정리하고 `$0` 하이브리드 검색 + `grep`을 돌리며, **소형 모델 파인튜닝(WASM XGBoost LTR + 재임베딩 없는 Query-LoRA)**으로 내 코퍼스에 검색을 과적합시켜 **Claude Code보다 3.6배 빠르고 2.2배 싸게** 출처까지 찾아와요. |

---

<a id="under-the-hood"></a>
## 어떻게 작동하나요?

보통 RAG 도구들은 Docker 컨테이너를 여러 개 띄워두고 단순하게 쪼개서 임베딩만 하고, 코딩 에이전트들은 `ls`랑 `grep`으로 폴더를 무작정 뒤져요. AutoRAG는 실제 내 파일 환경에 맞춰 처음부터 다시 설계했어요:

1. **파일 이동 없음, Docker 없음.** 내 폴더, 동기화된 클라우드 드라이브, 이메일([`mailcrawl`](docs/datasources/mailcrawl.md)), 카카오톡, 슬랙, Teams, 디스코드, 텔레그램, WhatsApp, iMessage, Notion, Obsidian, GitHub, 코딩 기록([`wombat`](docs/datasources/wombat.md))을 그대로 두고 옆에 인덱스만 가볍게 만들어요.
2. **미리 읽어둔 텍스트 미러 + `grep` + `$0` 하이브리드 검색.** 문서(`.hwp`/`.hwpx`, `.pdf`, `.docx`, `.pptx`, `.xlsx` — [`kordoc`](https://github.com/chrisryugj/kordoc))와 음성·영상 구간을 [MinSync](https://github.com/Marker-Inc-Korea/minsync)와 [im-not-llm](https://github.com/NomaDamas/im-not-llm)으로 바뀐 부분만 빠르게 인덱싱해요. 여기에 **SPLADE 키워드 검색**, **로컬 `EmbeddingGemma 2` 벡터**, **리랭커**, **초고속 파일명 검색**([`lightfind`](https://github.com/NomaDamas/lightfind)), 그리고 **텍스트 미러 `grep`**을 함께 돌려요.
3. **내 문서에 과적합되는 소형 모델 파인튜닝 (`LTR` + `Query-LoRA`).** 매 검색의 후보 풀, 채널 순위, 노출 위치, 검증된 인용 근거를 로컬 SQLite(`ranking.db`)에 기록해요. 이를 바탕으로 Python 없이 WebAssembly에서 `XGBoost rank:ndcg` 랭커를 학습해 95% 부트스트랩 CI 홀드아웃 게이트로 검증·자동 재학습([LTR 문서](docs/retrieval/learning-to-rank.md))하고, 원하면 기존 MinSync 벡터를 재임베딩하지 않는 **Query-LoRA**(`autorag htmem`)로 쿼리 인코더를 파인튜닝할 수 있어요([Query-LoRA 문서](docs/retrieval/query-lora.md)).
4. **`최종_진짜최종` 자동 정리 ([`dupey`](https://github.com/NomaDamas/dupey)).** `제안서_최종`, `제안서_v3`, `제안서 (1)`처럼 흩어진 사본들을 알아서 묶어주고, 예전 파일 말고 진짜 최신본을 찾아 인용해요.
5. **읽기 전용 OS 샌드박스 + 출처 재검증.** 먼저 빠르게 답을 보여준 뒤 `EvidenceLedger`로 근거를 다시 확인해요. 기본적으로 파일 수정이 막힌 OS 샌드박스(macOS `sandbox-exec`, Linux `bwrap`, Windows Low Integrity) 안에서만 돌아가서 안심하고 맡길 수 있어요.

---

<a id="desktop-app-dazzi"></a>
## 데스크톱 앱 (Dazzi)

[**Dazzi**](https://dazziapp.com)는 이 저장소의 오픈소스 엔진으로 만든 공식 macOS · Windows AI 파일 탐색기예요.

<p align="center">
  <a href="https://dazziapp.com"><img src="assets/app/hero-ko.webp" alt="Dazzi 데스크톱 앱 한국어 UI: 왼쪽 폴더 목록, 오른쪽 AutoRAG 인용 답변" width="100%" /></a>
</p>

- **출처까지 바로 확인** — 파일이나 폴더를 끌어다 질문하고, 인용 번호를 누르면 해당 부분으로 바로 이동해요.
- **스페이스바로 모든 파일 미리보기** — 한컴오피스 없이도 HWP, PDF, 오피스 문서, 음성, 영상, 마크다운, 코드를 바로 띄워 봐요.
- **중복 파일 자동 묶기** — 비슷한 버전 파일을 자동으로 정리해 최신본을 표시하고, 뭐가 바뀌었는지 요약해 줘요. [**Dazzi 다운로드 →**](https://dazziapp.com/download/)

---

## 하나의 엔진, 원하는 방식으로

| 사용 방식 | 이런 때 써요 | 바로가기 |
|---|---|---|
| **MCP 서버** | Claude Code, Claude Duet, OpenCode, Codex, Cursor, Gemini CLI, Hermes에 내 파일·이메일·채팅 검색 붙이기 | [`autorag-mcp`](docs/agents/mcp-server.md) · [Glama 디렉토리](https://glama.ai/mcp/servers/Marker-Inc-Korea/AutoRAG) |
| **CLI &amp; Lite** | 스크립트 자동화, 인덱싱, 하이브리드 검색, 중복 스캔, LTR · Query-LoRA 파인튜닝 | [CLI 레퍼런스](docs/reference/cli.md) |
| **터미널 UI** | 터미널에서 바로 대화하면서 파일 찾기 | [`autorag tui`](docs/guide/installation.md) |
| **TypeScript SDK** | 내 앱에 검색 에이전트나 커스텀 `RetrievalMethod` 직접 넣기 | [TypeScript API](docs/reference/typescript-api.md) |
| **메신저 브리지** | 텔레그램, 디스코드, WhatsApp에서 내 컴퓨터 파일에 바로 물어보기 | [메신저 브리지](docs/agents/messengers.md) |
| **데스크톱 앱** | macOS · Windows 네이티브 AI 파일 탐색기 | [**dazziapp.com**](https://dazziapp.com) |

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
> [`legacy/`](legacy/)에서 계속 유지보수하고 있어요 (`pip install AutoRAG`, 버그 수정 및 PyPI 배포). 자세한 내용은 [`legacy/README.md`](legacy/README.md)를 참고해 주세요.

## 문서 &amp; 커뮤니티

- **아키텍처 &amp; RAG:** [동작 구조](docs/contributing/architecture.md) · [인덱싱](docs/indexing/overview.md) · [검색 기법](docs/retrieval/overview.md) · [Jev 의사결정](docs/retrieval/jev.md) · [검색 메모리](docs/retrieval/memory.md) · [Learning to Rank](docs/retrieval/learning-to-rank.md) · [Query-LoRA 적응](docs/retrieval/query-lora.md) · [권한 모델](docs/agents/permissions.md)
- **레퍼런스:** [설치](docs/guide/installation.md) · [CLI](docs/reference/cli.md) · [설정](docs/reference/configuration.md) · [MCP &amp; Lite](docs/agents/mcp-server.md) · [연동 가이드](docs/datasources/overview.md) · [모델](docs/guide/models.md) · [문제 해결](docs/guide/troubleshooting.md)
- **기여 &amp; 보안:** [CONTRIBUTING.md](CONTRIBUTING.md) · [MAINTAINERS](MAINTAINERS) · [AI_POLICY.md](AI_POLICY.md) · [SECURITY.md](SECURITY.md) · [SBOM &amp; 공급망](docs/contributing/supply-chain.md) · [Discussions](https://github.com/Marker-Inc-Korea/AutoRAG/discussions) · [Discord](https://discord.gg/P4DYXfmSAs) · [r/autorag (Reddit)](https://www.reddit.com/r/autorag)

Built on [Pi](https://github.com/earendil-works/pi-mono), [MinSync](https://github.com/Marker-Inc-Korea/minsync), [im-not-llm](https://github.com/NomaDamas/im-not-llm), [lightfind](https://github.com/NomaDamas/lightfind), [dupey](https://github.com/NomaDamas/dupey), [kordoc](https://github.com/chrisryugj/kordoc), and more ([notices](docs/contributing/supply-chain.md#licenses-and-notices)).

## 라이선스

AutoRAG Agent는 [Apache-2.0](LICENSE)이고, `legacy/` 역시 [Apache-2.0](legacy/LICENSE)이에요. 서드파티 고지는 [`NOTICE`](NOTICE)에서 볼 수 있어요.
