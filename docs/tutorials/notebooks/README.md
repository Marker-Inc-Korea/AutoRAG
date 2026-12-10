# AutoRAG로 배우는 RAG: 노트북 시리즈

> 마지막 검증: AutoRAG `2.17.2` · 한국어판(`ko/`). 영어판은 준비 중입니다.

RAG를 처음 배우는 사람을 위한 Jupyter 노트북 시리즈입니다. 각 편에서 RAG의 부품 하나를 파이썬으로 작게 직접 만들어 보고, 같은 부품을 AutoRAG가 실제로 어떻게 쓰는지 나란히 확인합니다.

**이야기:** 오늘 입사한 당신은 퇴사한 전임자의 폴더를 넘겨받았습니다. 규정, 회의록, 헬프데스크 답변, 사내 안내서, 개인 메모가 Markdown·HWPX·HWP·PDF로, 한국어와 영어로 섞여 있습니다. 시리즈 내내 이 폴더를 AutoRAG로 검색하고, 근거를 붙여 답하게 만듭니다.

## 목차

| 편 | 제목 | 직접 만들어 보기 | AutoRAG에서는 | 쓰는 폴더 |
|---|---|---|---|---|
| 00 | [시작하기 전에: RAG와 AutoRAG 지도](ko/00-rag-and-autorag.ipynb) | 단어 겹침 검색 | 부품 지도, 시리즈 지도 | 전체 |
| 01 | [첫 검색: RAG 한눈에 보기](ko/01-first-search.ipynb) | — | 설치, 격리, 색인, `lite retrieve` 결과 읽기 | `policies/`, `meetings/` |
| 02 | [파싱: 파일이 텍스트가 되기까지](ko/02-parsing.ipynb) | 매직 넘버로 형식 구별, HWPX에서 글자 꺼내기 | 네 형식의 파싱 결과 비교, `section`, `parser-failed` 원인 찾기 | `travel-policy/` |
| 03 | [청킹: 문서를 조각내기](ko/03-chunking.ipynb) | 글자 수·제목·내용 기반 청커 | MinSync 청크, `maxChunkSize` 실험 | `handbook/` |
| 04 | [키워드 검색: BM25에서 SPLADE까지](ko/04-keyword-search.ipynb) | 역색인, BM25 | MinSync BM25·SPLADE와 비교 | `helpdesk/` |
| 05 | [임베딩과 하이브리드 검색](ko/05-embedding-hybrid.ipynb) | 코사인 유사도, RRF | 임베딩·하이브리드 점수 따라가기 | `helpdesk/` |
| 06 | [검색 품질 재기](ko/06-evaluation.ipynb) | Recall@k, MRR, nDCG, 부트스트랩 구간 | `lite retrieve`로 재기, 학습 순위 모델의 평가 코드 | `helpdesk/` |
| 07 | [LLM 붙이기: 근거 있는 답변](ko/07-grounded-answers.ipynb) | 근거 프롬프트, 답·인용 채점 | `autorag search`의 인용 확인, Jev 진단 | `handbook/` |
| 08 | [내 도구에 연결하기: MCP와 데이터소스](ko/08-connect-your-tools.ipynb) | 표준 라이브러리 MCP 클라이언트 | `autorag-mcp`, Obsidian 데이터소스, 인용 검사 | `policies/`, `meetings/`, `vault/` |

07편만 LLM API 키가 필요합니다. 키가 없어도 끝까지 실행되며, LLM이 필요한 셀은 안내만 하고 건너뜁니다.

## 시작하기

준비물: [Node.js](https://nodejs.org) 24 이상, [uv](https://docs.astral.sh/uv/)

```bash
cd docs/tutorials/notebooks
uv sync
uv run python tools/install_autorag.py
uv run jupyter lab
```

- `uv sync`는 이 폴더에 파이썬 환경(`.venv`)을 만듭니다. 노트북은 표준 라이브러리만 쓰고, Jupyter 도구만 설치합니다.
- `tools/install_autorag.py`는 AutoRAG CLI를 이 폴더 안(`.autorag-cli/`)에만 설치합니다. 폴더를 지우면 그대로 없어집니다. 터미널 대신 [00편](ko/00-rag-and-autorag.ipynb) 9장의 셀을 실행해도 같은 설치를 합니다.
- 이미 설치한 `autorag`를 쓰려면 환경 변수 `AUTORAG_BIN`에 경로를 넣으세요.
- VS Code로 열 때는 커널로 이 폴더의 `.venv`를 고르세요.
- 노트북의 그림은 머메이드(Mermaid) 다이어그램입니다. JupyterLab 4.1 이상은 그대로 보이고, VS Code는 [Markdown Preview Mermaid Support](https://marketplace.visualstudio.com/items?itemName=bierner.markdown-mermaid) 확장을 설치해야 보입니다.
- 07편에서 LLM을 쓰려면 이 폴더에 `.env.local`을 만들고 `OPENAI_API_KEY` 또는 `OPENROUTER_API_KEY`를 넣으세요. 이 파일은 git에 올라가지 않습니다.

## 안전 장치

AutoRAG는 기본적으로 `~/.autorag/config.json`을 설정으로 씁니다. 실습이 이 파일을 덮어쓰면 평소에 쓰던 설정이 망가집니다.
그래서 모든 노트북은 `autorag_lab.Sandbox`로 임시 폴더를 만들고, `AUTORAG_HOME`과 `AUTORAG_CONFIG`를 그 안으로 돌린 채 AutoRAG를 실행합니다. 끝나면 임시 폴더를 지우고, 실제 설정 파일의 지문(해시)이 처음과 같은지 확인합니다.

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `ko/` | 노트북 |
| `autorag_lab.py` | 모든 노트북이 함께 쓰는 도우미: 격리된 실험 공간(`Sandbox`), `autorag`·`minsync` 실행, 검색 결과 보기, 평가 세트 읽기, LLM 키 고르기 |
| `data/handover/` | 전임자 폴더. `policies/` 규정, `meetings/` 회의록, `travel-policy/` 같은 내용의 출장비 규정 4개 형식, `handbook/` 사내 생활 안내서, `helpdesk/` IT 헬프데스크 답변, `vault/` Obsidian 메모 |
| `data/eval/basic.json` | 규정·회의록 질문과 정답 문서 (질문과 문서의 언어가 다른 것이 많음) |
| `data/eval/search.json` | 헬프데스크 질문 12개, 정답 문서, 질문 종류(`exact-code`, `inflection`, `synonym`, `cross-lingual`) |
| `data/eval/handbook.json` | 안내서 질문, 정답 문장, 정답이 있는 장, 답 채점용 핵심 사실(`key`) |
| `tools/install_autorag.py` | AutoRAG CLI를 이 폴더에 설치 |
| `tools/run_all.py` | 모든 노트북을 처음부터 끝까지 실행해 검증. 실행본은 `.executed/`에 저장 |
| `tools/check_outputs.py` | 출력이 저장된 노트북 찾기. `--fix`로 비움 |
| `tools/check_parity.py` | 한국어판과 영어판의 코드 셀이 같은지 확인 |
| `tools/make_samples.py` | 출장비 규정의 HWPX·HWP·PDF를 원본 `.md`로 다시 만듦 (작성자용, Node.js와 Chrome 필요) |

## 고치거나 기여할 때

- 코드 셀은 영어로, 주석 없이 씁니다. 설명은 마크다운 셀에 씁니다. 한국어 문자열은 질문·문서 같은 데이터에만 씁니다.
- 새 파이썬 패키지는 꼭 필요할 때만 `pyproject.toml`에 넣습니다.
- AutoRAG 내부 코드를 소개할 때는 줄 번호 대신 GitHub 링크와 함수 이름을 씁니다.
- 노트북은 출력을 비운 상태로 커밋합니다: `uv run python tools/check_outputs.py --fix`
- 실행마다 달라질 수 있는 숫자(점수가 같은 결과의 순서 등)는 본문에서 단정하지 않습니다. 본문의 숫자는 `uv run python tools/run_all.py --lang ko` 실행본과 맞춰 봅니다.
- 예제 문서는 모두 직접 쓴 가상의 내용입니다.
- 실습을 검증할 때는 실제 `~/.autorag`를 쓰는 다른 AutoRAG 앱을 끄세요. 그 앱이 설정 파일을 쓰면 마지막 지문 검사가 실험과 관계없이 실패합니다.
- AutoRAG 새 버전에서 `run_all.py`가 통과하면 `autorag_lab.TESTED_AUTORAG_VERSION`과 이 문서 맨 위의 버전을 올립니다.
