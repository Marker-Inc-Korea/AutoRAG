<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <strong>日本語</strong> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <img src="assets/autorag-agent-social-preview.png" alt="AutoRAG — Give your AI agent eyes for your files, emails & chats" width="100%" />
</p>

<p align="center">
  <strong>手元の文書・メール・チャットに合わせてオンデバイス小型モデルをファインチューニングし、検索を「過学習（Overfit）」させる自己進化型ローカル RAG。</strong><br/>
  PDF・Office・音声/動画・Slack・Teams・メール・コーディング履歴を単体または <strong>Claude Code、Claude Duet、OpenCode、Codex、Cursor、Gemini CLI、Hermes</strong> などあらゆる MCP エージェントから検索できます。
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
  <a href="#overview">概要</a> &nbsp;·&nbsp;
  <a href="#corpus-overfitting">自己適応 RAG (LTR・Query-LoRA)</a> &nbsp;·&nbsp;
  <a href="#quick-start">クイックスタート</a> &nbsp;·&nbsp;
  <a href="#finetuning-benchmark">ベンチマーク</a> &nbsp;·&nbsp;
  <a href="#why-autorag">AutoRAG を選ぶ理由</a> &nbsp;·&nbsp;
  <a href="#under-the-hood">仕組み</a> &nbsp;·&nbsp;
  <a href="#desktop-app-dazzi">デスクトップアプリ (Dazzi)</a> &nbsp;·&nbsp;
  <a href="legacy/README.md">Legacy v1</a>
</p>

---

<a id="overview"></a>
## 概要

一般的なローカル検索ツールや「セカンドブレイン」アプリは、誰の PC でも同じ固定の汎用埋め込みと手動調整のランキング式を使うだけで、日々の使い方から学習することはありません。一方、コーディングエージェントは PDF・Office 資料・音声フォルダを `ls` や `grep` で総当たりして時間とトークンを浪費しがちです。

**AutoRAG は、手元の文書とクエリに検索を意図的に「過学習（overfit）」させる自己進化型（self-evolving）RAG です。** PDF・Office 資料・音声/動画・メール・チャット・コーディング履歴を検索するたびに自分の利用傾向から学習し、手元のマシン上で軽量モデルをファインチューニングするため、使うほど固有の用語やファイル構成に検索精度が研ぎ澄まされていきます。

- **Office 資料＆最終版の自動判定：** *「`提案書_v2.docx` と最終版 PDF の間で返金条項がどう変わった？」* → 重複した過去版を束ねて本当の最新版を特定し、該当ページを引用します。
- **資料＋Slack / Teams＋メールを横断検索：** *「第3四半期の料金スライドと、割引率を合意した Slack やメールのスレッドを探して。」* → ローカルの PowerPoint、Slack、メールを 1 回の質問で横断します。
- **録音・動画の該当箇所を特定：** *「`顧客ヒアリング.mp3` でセキュリティ要件を話していた部分にジャンプして。」* → ローカルのマルチモーダル検索でタイムスタンプまで特定します。
- **過去のコーディング履歴＋チャット：** *「先週火曜日の Claude Code セッションで認証まわりを何を変えたか、Discord や Slack で誰か触れていたかも確認して。」* → エージェントの作業履歴とチームチャットをまとめて検索します。

### 対応ファイル＆データソース

<p align="center">
  <img src="assets/autorag-agent-datasources.png" alt="Searches everywhere your work lives, in place: PDF & Office, Audio & Video, Gmail & Mail, Google Drive, iCloud Drive, Dropbox, Slack, Discord, Telegram, WhatsApp, KakaoTalk, Teams & iMessage, Coding Sessions, Notion, Obsidian, GitHub, Browser, RSS & Notes" width="100%" />
</p>

| カテゴリ | 対応フォーマット＆ソース |
|---|---|
| **ドキュメント &amp; Office** | `.pdf`、`.docx`、`.xlsx`、`.xlsm`、`.xlsb`、`.xls`、`.ods`、`.csv`、`.tsv`、`.pptx`、`.eml`、`.hwp` / `.hwpx` |
| **ビジネスチャット** | **Slack**、**Microsoft Teams**、Discord、Telegram、WhatsApp、iMessage *(macOS)*、KakaoTalk *(macOS)*、Lark / Feishu |
| **メール &amp; クラウドストレージ** | Gmail / IMAP メール、Google Drive、iCloud Drive、Dropbox |
| **音声 &amp; 動画** | `.mp3`、`.m4a`、`.wav`、`.flac`、`.ogg`、`.mp4`、`.mov`、`.mkv`、`.webm` |
| **テキスト・コード・画像** | `.md`、`.txt`、ソースコード、`.png`、`.jpg`、`.webp` |
| **ナレッジ &amp; コーディング履歴** | Notion、Obsidian、Apple メモ *(macOS)*、GitHub / Gists、ブラウザ履歴、RSS、コーディングエージェントのセッション履歴 |

ソースごとの設定手順や macOS Finder タグ連携については [データソース設定ガイド](docs/datasources/overview.md) をご覧ください。

---

<a id="corpus-overfitting"></a>
## 手元のコーパスに「過学習」する検索（小型モデルファインチューニング）

一般的な機械学習では過学習は避けるべきものですが、個人・チームの文書検索では**自分のコーパスに過学習させることこそが理想**です。インターネット全体で平均的な検索器ではなく、自社のプロジェクト名・略語・契約書テンプレート・普段の問いかけ方に特化した検索器が必要だからです。

AutoRAG は日々の検索をローカル完結の適応ループへと変えます：

| レイヤー | ファインチューニング対象 | ノート PC で高速・安全に動く仕組み |
|---|---|---|
| **1. ローカルシグナルログ (`ranking.db` + `memory.json`)** | 毎回の検索で候補プール、dense / SPLADE / BM25 / リランカー順位、露出位置、Jev が検証した引用根拠（`0–3` 段階ラベル）を記録 | ローカル SQLite のみに保存（クラウド送信なし）・デフォルト有効 |
| **2. Learning-to-Rank GBDT (`autorag ltr`)** | マルチチャネル特徴量から 5-seed `XGBoost rank:ndcg`（LambdaMART）ランカーを学習（`LightGBM LambdaRank` エクスポート対応） | Python 不要の **WebAssembly インプロセス学習**、最新 20% ホールドアウトの **95% ブートストラップ CI ゲート**で検証、オプトインでバックグラウンド**自動再学習（`ltr.autoTrain`）** |
| **3. 再埋め込み不要の Query-LoRA (`autorag htmem`)** | 検証済みのクエリ–根拠ペアで**クエリエンコーダーのみ**に軽量 **Query-LoRA** アダプター（上位 9 層・デュアルスペースハードネガティブ学習）を適用 | 既存の MinSync LanceDB 文書ベクトルを**固定（frozen）**するため**全文書の再埋め込み不要**。検証 nDCG@10 改善（`val_gate_min_gain = 0.002`）がなければ自動でロールバック |

```bash
# 検索ログからインプロセス WASM XGBoost LTR ランカーを学習し自動再学習を有効化
autorag ltr train
autorag ltr enable && autorag ltr auto-train on

# オプトイン：既存文書ベクトルを再埋め込みせずに Query-LoRA をファインチューニング
autorag htmem train --enable
```

詳細：[Learning to Rank](docs/retrieval/learning-to-rank.md) · [Query-LoRA 適応 (`ht-mem`)](docs/retrieval/query-lora.md) · [検索メモリ](docs/retrieval/memory.md)

---

<a id="quick-start"></a>
## クイックスタート

**macOS・Linux・Windows**（`RAM 8 GB 以上`、Node `24 以上` または Bun `1.2 以上`）で動作します。**Docker 不要・クラウドアップロードなし。** Ollama / llama.cpp による完全オフライン実行にも、手持ちの API キー（BYOK）にも対応しています。

### 1. ほぼすべての AI エージェントにプロンプト 1 つで接続

**Claude Code、Claude Duet、OpenCode、Codex、Cursor、Gemini CLI、Hermes** をはじめ、MCP 対応クライアント全般で動作します。以下のプロンプトをエージェントに貼り付けると、[`skills/autorag-lite-setup/SKILL.md`](skills/autorag-lite-setup/SKILL.md) に沿って承認したフォルダをインデックス化し、**AutoRAG Lite MCP サーバー**を自動登録します：

```text
Install and register the AutoRAG Lite MCP server for this agent by following
https://raw.githubusercontent.com/Marker-Inc-Korea/AutoRAG/main/skills/autorag-lite-setup/SKILL.md
Ask me which folders to index, build the index, then verify with a real search.
Never move, rename, edit, or delete my documents.
```

<details>
<summary>自律検索エージェント本体をセットアップしたい場合</summary>

**フルエージェント設定** ([`autorag-setup`](skills/autorag-setup/SKILL.md))：

```text
Install and configure AutoRAG Agent on this computer by following
https://raw.githubusercontent.com/Marker-Inc-Korea/AutoRAG/main/skills/autorag-setup/SKILL.md
Ask me which folders to index and how to sign in to a model before you change anything.
When it is set up, run a test search and show me the result.
Never move, rename, edit, or delete my documents while setting up.
```

</details>

### 2. ターミナルから単体で使う

```bash
bun install -g @autorag/librarian   # または: npm install -g @autorag/librarian

# 既存フォルダを移動せずそのままインデックス化（Docker 不要・$0 ローカル埋め込み）
autorag lite init --search-paths "$HOME/Documents" --workspace "$HOME/.autorag/workspace"
autorag refresh --json

# ハイブリッド検索（SPLADE + ローカルベクトル + リランカー）
autorag lite retrieve "返金承認ルール" --top-k 5 --json

# インタラクティブ TUI または MCP サーバーを起動
autorag tui
autorag-mcp
```

---

<a id="finetuning-benchmark"></a>
## 小型モデルファインチューニング・ベンチマーク (LTR &amp; Query-LoRA)

厳格なゼロリーケージ分割での評価結果です。**AutoRAG LTR**（`autorag ltr`、インプロセス WASM XGBoost）は **Salesforce HERB**（未知の 8 製品群、`n=418` クエリ）、**再埋め込み不要の Query-LoRA**（`autorag htmem`、文書ベクトル固定・再埋め込み `0秒`）は **MultiHop-RAG**・**LegalBench-RAG**・**HERB 3A / 3B** で検証しています。

<p align="center">
  <img src="assets/autorag-benchmark-adaptation.png" alt="AutoRAG 小型モデルファインチューニング・ベンチマーク：LTR で HERB 総合回答精度 +32.1%（23.0→30.4）・検索 nDCG@10 +3.9%〜+5.1%、再埋め込み不要 Query-LoRA で MultiHop-RAG +24.3%p（0.629→0.872）・LegalBench-RAG +18.3%p（0.433→0.616）・HERB 3B 2.5倍・HERB 3A 2.0倍を達成" width="100%" />
</p>

- **Learning-to-Rank（`autorag ltr`）：** WebAssembly で **5.9 秒** でインプロセス学習。複数文書を統合する HERB Content 質問の回答精度を **`+32.1%`**（`23.0 → 30.4`、`p = 0.027`）、引用根拠 `nDCG@10` を **`+5.1%`**（`p < 0.0001`）向上し、誤った回答放棄を **`-16.1%`** 削減しました。
- **再埋め込み不要の Query-LoRA（`autorag htmem`）：** 既存の文書ベクトルを固定したまま（**再埋め込み `0秒`**）クエリ側のみを適応させ、dense `nDCG@10` を **`+18.3%p 〜 +24.3%p`**（HERB 3A/3B で **`2.0×–2.5×`**）向上。全文書再埋め込みの `Sym-LoRA` を 4 スイート中 3 つ（Dual で 4/4）上回りました。

---

<a id="hippocamp-benchmark"></a>
## HippoCamp ベンチマーク

**42.4 GB** の実ファイル（`.pdf`、`.docx`、`.pptx`、`.xlsx`、`.mp3`、`.mp4`）を対象とした **HippoCamp ベンチマーク** の評価結果です。全システムで同一の LLM（`qwen4-35b`）を使用し、AutoRAG のローカルインデックス作成コストは `$0` です。

<p align="center">
  <img src="assets/autorag-benchmark-speed-cost.png" alt="HippoCamp 速度とコスト：AutoRAG 中央値 18.8秒（3.6倍高速）、総コスト $1.36（2.2倍低コスト）vs Claude Code 67.2秒・$3.04" width="100%" />
</p>

<p align="center">
  <img src="assets/autorag-benchmark-accuracy.png" alt="HippoCamp 総合精度：AutoRAG 82.6%、Claude Code 80.6%、PageIndex 52.7%、RAG-Anything 46.0%" width="100%" />
</p>

| システム | 中央値レイテンシ (P50) | P90 レイテンシ | 総コスト | 精度 |
|---|---:|---:|---:|---:|
| **AutoRAG** | **18.8s** (`3.6×` 高速) | **71s** (`6.2×` 高速) | **\$1.36** (`2.2×` 低コスト) | **82.6%** |
| **Claude Code** | 67.2s | 7.4m | \$3.04 | 80.6% |
| **PageIndex** | 18.5s | 51.7s | \$5.91 | 52.7% |
| **RAG-Anything** | 15.7s | 25.9s | \$0.60 | 46.0% |

---

<a id="why-autorag"></a>
## AutoRAG を選ぶ理由

| よく試される手段 | 実際のファイル・メール・チャットでの課題 |
|---|---|
| **`ripgrep`** (`rg`) | コードやプレーンテキストには超高速ですが、`.docx`・`.pptx`・`.pdf`・`.xlsx`・音声/動画・メール・チャット・意味検索には対応できません。 |
| **`Claude Code` / `OpenCode`** | コードベース向けのため、大容量の Office 資料や音声フォルダを総当たりすると遅延とトークン消費が膨らみます（HippoCamp で **3.6× 低速・2.2× 高コスト**）。 |
| **`MarkItDown` + `Whisper`** | 単発の変換には便利ですが、増分同期・ハイブリッド検索インデックス・リランキング・最新版判定・メール/チャット横断検索はありません。 |
| **`RAGFlow` / `AnythingLLM` / セカンドブレイン系アプリ** | 重い Docker 構成や専用ボルトへの移行が必要で、固定の汎用埋め込み・ランキングに依存するため自分の文書や検索習慣には適応しません。 |
| **AutoRAG** | **ワンコマンド導入・フォルダそのまま・Docker 不要・自己適応。** Office・PDF・音声/動画・メール・チャットをローカルミラーへ事前パースして `$0` ハイブリッド RAG＋ミラー `grep` を実行し、**小型モデルファインチューニング（WASM XGBoost LTR ＋ 再埋め込み不要の Query-LoRA）**で手元の文書に過学習させ、**Claude Code より 3.6× 高速・2.2× 低コスト**に根拠付きで回答します。 |

---

<a id="under-the-hood"></a>
## 仕組み

多くの RAG スタックは 6 つの Docker コンテナ上で単純な `分割 → 埋め込み → top-k` を回すだけで、多くのコーディングエージェントは `ls` と `grep` でディレクトリを総当たりします。AutoRAG は**実戦向けのローカル検索エンジニアリング**と専用エージェントループを融合しています：

1. **データ移行なし・Docker なし。** ローカルフォルダ、同期クラウドドライブ、メール（[`mailcrawl`](docs/datasources/mailcrawl.md)）、Slack、Teams、Discord、Telegram、WhatsApp、iMessage、KakaoTalk、Notion、Obsidian、GitHub、コーディングエージェント履歴（[`wombat`](docs/datasources/wombat.md)）のすぐ隣にインデックスを保持します。
2. **事前パースミラー＋`grep`＋`$0` ハイブリッド検索。** 文書（`.pdf`、`.docx`、`.pptx`、`.xlsx`、`.hwp`/`.hwpx`）とメディア（音声・動画の時間窓）を [MinSync](https://github.com/Marker-Inc-Korea/minsync)＋[im-not-llm](https://github.com/NomaDamas/im-not-llm) で増分インデックス化。**SPLADE スパース検索**、**ローカル `EmbeddingGemma 2` ベクトル**、**リランキング**、**高速ファイル名プリフェッチ**（[`lightfind`](https://github.com/NomaDamas/lightfind)）、**パース済みミラーへの透過 `grep`** を組み合わせます。
3. **手元のコーパスに過学習する小型モデルファインチューニング（`LTR` + `Query-LoRA`）。** 毎回の候補プール・チャネル順位・露出位置・検証済み引用根拠をローカル SQLite（`ranking.db`）に記録。Python 不要の WASM `XGBoost rank:ndcg` ランカー学習（95% ブートストラップ CI ホールドアウトゲート＆自動再学習対応、[LTR ドキュメント](docs/retrieval/learning-to-rank.md)）と、既存 MinSync ベクトルを再埋め込みしないオプトインの **Query-LoRA**（`autorag htmem`、[Query-LoRA ドキュメント](docs/retrieval/query-lora.md)）を備えています。
4. **最新版＆重複の自動判定（[`dupey`](https://github.com/NomaDamas/dupey)）。** `企画書_最終`・`企画書_v3`・`企画書 (1)` などを束ね、古いコピーではなく本当の最新版を引用します。
5. **OS カーネル読み取り専用サンドボックス＋2段階検証回答。** 初回回答を高速ストリーミングした後に `EvidenceLedger` で根拠を検証。デフォルトで書き込みを禁止した OS サンドボックス（macOS `sandbox-exec`、Linux `bwrap`、Windows Low Integrity）内で動作します。

---

<a id="desktop-app-dazzi"></a>
## デスクトップアプリ (Dazzi)

[**Dazzi**](https://dazziapp.com) は、このリポジトリの Apache-2.0 エンジンをベースにした公式 macOS・Windows 向けデスクトップファイルマネージャーです。

<p align="center">
  <a href="https://dazziapp.com"><img src="assets/app/hero-ja.webp" alt="Dazzi デスクトップアプリ日本語 UI：左にフォルダ一覧、右に AutoRAG の引用付き回答" width="100%" /></a>
</p>

- **インライン引用付きで質問** — ファイルやフォルダをドラッグして質問し、引用番号から該当箇所へ即座にジャンプできます。
- **あらゆる形式をクイックルック** — スペースキー 1 回で PDF・Office・HWP・音声・動画・Markdown・コードをネイティブ表示します。
- **重複バージョンの自動整理** — 類似ファイルを自動で束ね、最新版をハイライトして差分要約を表示します。[**Dazzi をダウンロード →**](https://dazziapp.com/download/)

---

## 1 つのエンジン、すべてのサーフェス

| サーフェス | 用途 | 入口 |
|---|---|---|
| **MCP サーバー** | Claude Code、Claude Duet、OpenCode、Codex、Cursor、Gemini CLI、Hermes にファイル・メール・チャット検索を接続 | [`autorag-mcp`](docs/agents/mcp-server.md) · [Glama ディレクトリ](https://glama.ai/mcp/servers/Marker-Inc-Korea/AutoRAG) |
| **CLI &amp; Lite** | スクリプト連携、インデックス管理、検索、重複スキャン、LTR・Query-LoRA ファインチューニング | [CLI リファレンス](docs/reference/cli.md) |
| **ターミナル UI** | ターミナル上で対話的に絞り込める検索セッション | [`autorag tui`](docs/guide/installation.md) |
| **TypeScript SDK** | アプリへの組み込みやカスタム `RetrievalMethod` の実装 | [TypeScript API](docs/reference/typescript-api.md) |
| **メッセンジャー連携** | Telegram・Discord・WhatsApp から自分の PC を検索 | [メッセンジャーブリッジ](docs/agents/messengers.md) |
| **デスクトップアプリ** | macOS・Windows 向けネイティブ AI ファイルマネージャー | [**dazziapp.com**](https://dazziapp.com) |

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
> **オリジナルの Python 版 AutoRAG（RAG AutoML / パイプライン最適化ツール）をお探しですか？**
> [`legacy/`](legacy/) で引き続きメンテナンスされています（`pip install AutoRAG`、バグ修正、PyPI リリース）。[`legacy/README.md`](legacy/README.md) をご覧ください。

## ドキュメント &amp; コミュニティ

- **アーキテクチャ &amp; RAG：** [仕組み](docs/contributing/architecture.md) · [インデックス](docs/indexing/overview.md) · [検索手法](docs/retrieval/overview.md) · [Jev 判断](docs/retrieval/jev.md) · [検索メモリ](docs/retrieval/memory.md) · [Learning to Rank](docs/retrieval/learning-to-rank.md) · [Query-LoRA 適応](docs/retrieval/query-lora.md) · [権限モデル](docs/agents/permissions.md)
- **リファレンス：** [インストール](docs/guide/installation.md) · [CLI](docs/reference/cli.md) · [設定](docs/reference/configuration.md) · [MCP &amp; Lite](docs/agents/mcp-server.md) · [データソース](docs/datasources/overview.md) · [モデル](docs/guide/models.md) · [トラブルシューティング](docs/guide/troubleshooting.md)
- **コントリビュート &amp; セキュリティ：** [CONTRIBUTING.md](CONTRIBUTING.md) · [MAINTAINERS](MAINTAINERS) · [AI_POLICY.md](AI_POLICY.md) · [SECURITY.md](SECURITY.md) · [SBOM &amp; サプライチェーン](docs/contributing/supply-chain.md) · [Discussions](https://github.com/Marker-Inc-Korea/AutoRAG/discussions) · [Discord](https://discord.gg/P4DYXfmSAs) · [r/autorag (Reddit)](https://www.reddit.com/r/autorag)

Built on [Pi](https://github.com/earendil-works/pi-mono), [MinSync](https://github.com/Marker-Inc-Korea/minsync), [im-not-llm](https://github.com/NomaDamas/im-not-llm), [lightfind](https://github.com/NomaDamas/lightfind), [dupey](https://github.com/NomaDamas/dupey), [kordoc](https://github.com/chrisryugj/kordoc), and more ([notices](docs/contributing/supply-chain.md#licenses-and-notices)).

## ライセンス

AutoRAG Agent は [Apache-2.0](LICENSE)、`legacy/` も [Apache-2.0](legacy/LICENSE) ライセンスです。サードパーティ表記：[`NOTICE`](NOTICE)。
