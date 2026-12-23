<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <strong>简体中文</strong> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <img src="assets/autorag-agent-social-preview.png" alt="AutoRAG — Give your AI agent eyes for your files, emails & chats" width="100%" />
</p>

<p align="center">
  <strong>通过本地小模型微调，让检索持续自我进化并「过拟合」到你自己的文档、邮件与聊天记录。</strong><br/>
  原地检索飞书/Lark、PDF、PPT、Word、音视频、邮件、Slack、Discord 与编程会话；可独立运行，也可直接接入 <strong>Claude Code、Claude Duet、OpenCode、Codex、Cursor、Gemini CLI、Hermes</strong> 等任意 MCP 客户端。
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
  <a href="#overview">概览</a> &nbsp;·&nbsp;
  <a href="#corpus-overfitting">自适应过拟合 (LTR · Query-LoRA)</a> &nbsp;·&nbsp;
  <a href="#quick-start">快速开始</a> &nbsp;·&nbsp;
  <a href="#finetuning-benchmark">基准测试</a> &nbsp;·&nbsp;
  <a href="#why-autorag">为什么选 AutoRAG</a> &nbsp;·&nbsp;
  <a href="#under-the-hood">核心原理</a> &nbsp;·&nbsp;
  <a href="#desktop-app-dazzi">桌面端应用 (Dazzi)</a> &nbsp;·&nbsp;
  <a href="legacy/README.md">Legacy v1</a>
</p>

---

<a id="overview"></a>
## 概览

大多数本地搜索和「第二大脑」工具对每个人的电脑一视同仁：固定不变的通用向量模型加上手工写死的排序公式，从不根据你的使用方式学习进化。而编程 Agent 面对本地 PDF、Office 文档与音视频目录时，只能靠 `ls` 和 `grep` 暴力翻找，既慢又费 Token。

**AutoRAG 是会自我进化（self-evolving）的本地 RAG，专为「过拟合（overfit）」你自己的文档和提问习惯而生。** 随着你不断检索 PDF、Office 文档、音视频、邮件、聊天与编程会话，它会从你的真实使用反馈中学习，并在本机微调轻量级小模型，让检索越来越贴合你的术语、目录结构与提问方式。

- **飞书/Lark + 本地方案联合检索：** *"找出 Q3 报价 PPT，以及当时在飞书群或邮件里确认折扣比例的记录。"* → 一次查询同时穿透本地幻灯片、飞书消息与邮件。
- **文档与终版自动识别：** *"对比 `方案_v2.docx` 和最终版 PDF，退款条款改了哪些地方？"* → 自动识别重复草稿中的真正终版，并给出精准页码引用。
- **会议录音与视频：** *"定位到 `客户安全评审.mp3` 里讨论私有化部署安全要求的那一段。"* → 本地多模态检索直达具体时间点。
- **历史编程会话 + 团队聊天：** *"上周二 Claude Code 会话改了哪些鉴权逻辑？飞书或 Discord 里有没有人提过相关问题？"* → 将历史编程 Agent 会话与团队讨论一起检索。

### 支持的文件与数据源

<p align="center">
  <img src="assets/autorag-agent-datasources.png" alt="Searches everywhere your work lives, in place: PDF & Office, Audio & Video, Gmail & Mail, Google Drive, iCloud Drive, Dropbox, Slack, Discord, Telegram, WhatsApp, KakaoTalk, Teams & iMessage, Coding Sessions, Notion, Obsidian, GitHub, Browser, RSS & Notes" width="100%" />
</p>

| 类别 | 支持的格式与平台 |
|---|---|
| **即时通讯与协作** | **飞书 / Lark**、Slack、Discord、Teams、Telegram、WhatsApp、iMessage *(macOS)*、KakaoTalk *(macOS)* |
| **文档** | `.pdf`、`.docx`、`.hwp`、`.hwpx` |
| **表格与演示文稿** | `.xlsx`、`.xlsm`、`.xlsb`、`.xls`、`.ods`、`.csv`、`.tsv`、`.pptx`、`.eml` |
| **音视频** | `.mp3`、`.m4a`、`.wav`、`.flac`、`.ogg`、`.mp4`、`.mov`、`.mkv`、`.webm` |
| **邮件与网盘** | Gmail / IMAP 邮件、Google Drive、iCloud Drive、Dropbox |
| **文本、代码与图片** | `.md`、`.txt`、源代码、`.png`、`.jpg`、`.webp` |
| **知识库与编程会话** | Notion、Obsidian、Apple 备忘录 *(macOS)*、GitHub / Gists、浏览器历史记录、RSS、编程 Agent 会话记录 |

各数据源接入方式及 macOS Finder 标签工具详见 [数据源配置文档](docs/datasources/overview.md)。

---

<a id="corpus-overfitting"></a>
## 专为你的语料「过拟合」而生（本地小模型微调）

在通用机器学习里，过拟合是缺陷；但在个人与团队文档检索中，**对你的私有语料「过拟合」反而是目标** — 你不需要一个在全网上表现平庸的通用检索器，而需要一个深度熟悉你们项目代号、合同模板、内部缩写和提问习惯的专属检索器。

AutoRAG 将每一次日常检索沉淀为完全在本地运行的自适应闭环：

| 层级 | 微调对象 | 如何在笔记本上轻量且安全地运行 |
|---|---|---|
| **1. 本地信号日志 (`ranking.db` + `memory.json`)** | 每次检索记录候选池、dense / SPLADE / BM25 / 重排各路排名、曝光位置，以及 Jev 核验的引文支持度（`0–3` 分级标签） | 仅保存在本地 SQLite，零云端上传；默认开启 |
| **2. Learning-to-Rank GBDT (`autorag ltr`)** | 基于多路召回特征训练 5 种子 `XGBoost rank:ndcg`（LambdaMART）排序模型（同时支持导出 `LightGBM LambdaRank`） | 通过 **WebAssembly 在进程内训练**（无需 Python），经最新 20% 留出集 **95% Bootstrap 置信区间门禁**验证，支持可选后台**自动重训（`ltr.autoTrain`）** |
| **3. 免重编码 Query-LoRA (`autorag htmem`)** | 利用已核验的查询-证据对，仅在**查询编码器端**微调轻量级 **Query-LoRA** 适配器（顶层 9 层、双空间难负样本挖掘） | 保持现有 MinSync LanceDB 文档向量**冻结** — **无需重新向量化全部文件**；验证集 nDCG@10 未达阈值（`val_gate_min_gain = 0.002`）时自动回滚 |

```bash
# 基于本地检索日志训练进程内 WASM XGBoost LTR 排序模型，并开启自动重训
autorag ltr train
autorag ltr enable && autorag ltr auto-train on

# 可选开启：在冻结的 MinSync 文档向量上微调免重编码 Query-LoRA 适配器
autorag htmem train --enable
```

深入阅读：[排序学习 (LTR)](docs/retrieval/learning-to-rank.md) · [Query-LoRA 适配 (`ht-mem`)](docs/retrieval/query-lora.md) · [检索记忆](docs/retrieval/memory.md)

---

<a id="quick-start"></a>
## 快速开始

支持 **macOS、Linux、Windows**（`内存 >= 8 GB`，Node `>= 24` 或 Bun `>= 1.2`）。**无需 Docker，无需上传云端。** 支持搭配 Ollama / llama.cpp 全离线运行，也可接入自有 API Key。

### 1. 一句提示词接入几乎所有 AI Agent

兼容 **Claude Code、Claude Duet、OpenCode、Codex、Cursor、Gemini CLI、Hermes** 及任意 MCP 客户端。将下面这段提示词直接发送给你的 Agent，它会自动读取 [`skills/autorag-lite-setup/SKILL.md`](skills/autorag-lite-setup/SKILL.md)，按你确认的目录建立索引并注册 **AutoRAG Lite MCP 服务**：

```text
Install and register the AutoRAG Lite MCP server for this agent by following
https://raw.githubusercontent.com/Marker-Inc-Korea/AutoRAG/main/skills/autorag-lite-setup/SKILL.md
Ask me which folders to index, build the index, then verify with a real search.
Never move, rename, edit, or delete my documents.
```

<details>
<summary>想安装完整的自主检索 Agent？</summary>

**完整 Agent 配置** ([`autorag-setup`](skills/autorag-setup/SKILL.md))：

```text
Install and configure AutoRAG Agent on this computer by following
https://raw.githubusercontent.com/Marker-Inc-Korea/AutoRAG/main/skills/autorag-setup/SKILL.md
Ask me which folders to index and how to sign in to a model before you change anything.
When it is set up, run a test search and show me the result.
Never move, rename, edit, or delete my documents while setting up.
```

</details>

### 2. 在终端独立运行

```bash
bun install -g @autorag/librarian   # 或：npm install -g @autorag/librarian

# 原地索引现有文件夹（无需 Docker，$0 本地向量）
autorag lite init --search-paths "$HOME/Documents" --workspace "$HOME/.autorag/workspace"
autorag refresh --json

# 混合检索（SPLADE + 本地向量 + 重排）并返回精准引文
autorag lite retrieve "退款审批流程" --top-k 5 --json

# 启动交互式 TUI 或 MCP 服务
autorag tui
autorag-mcp
```

---

<a id="finetuning-benchmark"></a>
## 小模型微调基准测试 (LTR &amp; Query-LoRA)

在严格零数据泄漏切分下评估：**AutoRAG LTR**（`autorag ltr`，进程内 WASM XGBoost）测试于 **Salesforce HERB**（8 个完全未见过的企业产品线，`n=418` 查询）；**免重编码 Query-LoRA**（`autorag htmem`，文档向量冻结、重编码耗时 `0s`）测试于 **MultiHop-RAG**、**LegalBench-RAG** 与 **HERB 3A / 3B**。

<p align="center">
  <img src="assets/autorag-benchmark-adaptation.png" alt="AutoRAG 小模型微调基准测试：LTR 在 HERB 上将综合问答准确率提升 +32.1%（23.0→30.4）、检索 nDCG@10 提升 +3.9%~+5.1%；免重编码 Query-LoRA 将 MultiHop-RAG 提升 +24.3%p（0.629→0.872）、LegalBench-RAG 提升 +18.3%p（0.433→0.616）、HERB 3B 提升 2.5 倍、HERB 3A 提升 2.0 倍" width="100%" />
</p>

- **Learning-to-Rank（`autorag ltr`）：** 进程内 WebAssembly 仅需 **5.9 秒** 完成训练，将 HERB 多文档综合问答准确率提升 **`+32.1%`**（`23.0 → 30.4`，`p = 0.027`），已核验引文 `nDCG@10` 提升 **`+5.1%`**（`p < 0.0001`），误拒答率下降 **`-16.1%`**。
- **免重编码 Query-LoRA（`autorag htmem`）：** 在冻结文档向量（**`0s` 重编码**）下仅微调查询编码器，即可将 dense `nDCG@10` 提升 **`+18.3%p ~ +24.3%p`**（HERB 3A/3B 提升 **`2.0×–2.5×`**），在 4 套基准中的 3 套（Dual 模式下 4/4）超越全库重编码的 `Sym-LoRA`。

---

<a id="hippocamp-benchmark"></a>
## HippoCamp 基准测试

在包含 **42.4 GB** 真实本地文件（`.pdf`、`.docx`、`.pptx`、`.xlsx`、`.mp3`、`.mp4`）的 **HippoCamp 基准测试** 上评估。所有系统使用相同 LLM（`qwen4-35b`），AutoRAG 本地索引成本为 `$0`。

<p align="center">
  <img src="assets/autorag-benchmark-speed-cost.png" alt="HippoCamp 速度与成本：AutoRAG 中位耗时 18.8s（快 3.6 倍）、总成本 $1.36（省 2.2 倍）对比 Claude Code 67.2s 与 $3.04" width="100%" />
</p>

<p align="center">
  <img src="assets/autorag-benchmark-accuracy.png" alt="HippoCamp 综合准确率：AutoRAG 82.6%、Claude Code 80.6%、PageIndex 52.7%、RAG-Anything 46.0%" width="100%" />
</p>

| 系统 | 中位延迟 (P50) | P90 延迟 | 总成本 | 准确率 |
|---|---:|---:|---:|---:|
| **AutoRAG** | **18.8s** (`3.6×` 更快) | **71s** (`6.2×` 更快) | **\$1.36** (`2.2×` 更省) | **82.6%** |
| **Claude Code** | 67.2s | 7.4m | \$3.04 | 80.6% |
| **PageIndex** | 18.5s | 51.7s | \$5.91 | 52.7% |
| **RAG-Anything** | 15.7s | 25.9s | \$0.60 | 46.0% |

---

<a id="why-autorag"></a>
## 为什么选择 AutoRAG？

| 常见替代方案 | 面对真实本地文件、邮件与聊天时的短板 |
|---|---|
| **`ripgrep`** (`rg`) | 搜代码和纯文本极快，但无法检索 `.docx`、`.pptx`、`.pdf`、`.xlsx`、音视频、飞书/邮件内部内容以及语义查询。 |
| **`Claude Code` / `OpenCode`** | 面向代码库设计，暴力扫描大型办公文档与音视频目录既慢又费 Token（HippoCamp 上 **慢 3.6×、贵 2.2×**）。 |
| **`MarkItDown` + `Whisper`** | 优秀的一次性格式转换工具，但缺少增量同步、混合索引、重排、最新版本识别以及飞书/邮件联合检索。 |
| **`RAGFlow` / `AnythingLLM` / 第二大脑应用** | 依赖厚重的 Docker 或要求把文件迁入独立知识库，且始终使用静态通用向量与固定排序，不会针对你的语料和查询习惯持续适配。 |
| **AutoRAG** | **一条命令安装、原地索引、零 Docker，且持续自适应。** 预先将办公文档/PDF/音视频/邮件/飞书与聊天解析为本地镜像，结合 `$0` 本地混合 RAG 与镜像 `grep`，并通过**本地小模型微调（WASM XGBoost LTR + 免重编码 Query-LoRA）**让检索过拟合到你的文档 — **比 Claude Code 快 3.6×、成本低 2.2×**。 |

---

<a id="under-the-hood"></a>
## 核心原理

大多数 RAG 框架是在 6 个 Docker 容器里跑简单的 `切片 → 向量 → top-k`，而大多数编程 Agent 只能靠 `ls` 和 `grep` 硬搜目录。AutoRAG 将**经过实战打磨的本地检索引擎**与专为真实文档设计的 Agent 循环结合在一起：

1. **零迁移、零 Docker。** 索引就地维护在各数据源旁 — 本地文件夹、云盘同步目录、邮件（[`mailcrawl`](docs/datasources/mailcrawl.md)）、飞书/Lark、Slack、Teams、Discord、Telegram、WhatsApp、iMessage、KakaoTalk、Notion、Obsidian、GitHub 及编程 Agent 会话（[`wombat`](docs/datasources/wombat.md)）。
2. **预解析镜像 + `grep` + `$0` 本地混合检索。** 通过 [MinSync](https://github.com/Marker-Inc-Korea/minsync) + [im-not-llm](https://github.com/NomaDamas/im-not-llm) 增量索引文档（`.pdf`、`.docx`、`.pptx`、`.xlsx`、`.hwp`/`.hwpx`）与音视频时间窗口，融合 **SPLADE 稀疏检索**、**本地 `EmbeddingGemma 2` 向量**、**重排**、**文件名预取**（[`lightfind`](https://github.com/NomaDamas/lightfind)）与**面向解析镜像的透明 `grep`**。
3. **面向私有语料过拟合的小模型微调（`LTR` + `Query-LoRA`）。** 每次检索将候选池、各路排名、曝光位置与已核验引文写入本地 SQLite（`ranking.db`）。内置免 Python 的 WASM `XGBoost rank:ndcg` 排序训练器（95% Bootstrap 置信区间门禁 + 可选后台自动重训，[LTR 文档](docs/retrieval/learning-to-rank.md)），并支持在冻结的 MinSync 向量上按需开启**免重编码 Query-LoRA**（`autorag htmem`），验证未提升自动回滚（[Query-LoRA 文档](docs/retrieval/query-lora.md)）。
4. **终版与重复文件识别（[`dupey`](https://github.com/NomaDamas/dupey)）。** 自动归并 `方案-终版`、`方案-v3`、`方案 (1)` 等相似副本，让 Agent 优先引用真正的最新版本。
5. **操作系统级只读沙箱 + 两阶段核验回答。** 快速流式返回初稿后，通过 `EvidenceLedger` 原地核验引文，默认运行在禁止写入的内核沙箱中（macOS `sandbox-exec`、Linux `bwrap`、Windows Low Integrity）。

---

<a id="desktop-app-dazzi"></a>
## 桌面端应用 (Dazzi)

[**Dazzi**](https://dazziapp.com) 是基于本仓库 Apache-2.0 引擎打造的官方 macOS 与 Windows 桌面文件管理器。

<p align="center">
  <a href="https://dazziapp.com"><img src="assets/app/hero-zh.webp" alt="Dazzi 桌面端中文界面：左侧为文件夹列表，右侧为 AutoRAG 带引用回答" width="100%" /></a>
</p>

- **带行内引用的问答** — 拖入文件或文件夹直接提问，点击引用角标即可定位到原文段落。
- **全格式即时预览** — 按空格键原生预览 PDF、Office、HWP、音视频、Markdown 与代码。
- **智能版本叠放** — 自动归并相似版本、标注最新文件并生成差异摘要。[**下载 Dazzi →**](https://dazziapp.com/download/)

---

## 一套引擎，全场景接入

| 形态 | 适用场景 | 快速入口 |
|---|---|---|
| **MCP 服务** | 为 Claude Code、Claude Duet、OpenCode、Codex、Cursor、Gemini CLI、Hermes 赋予本地文件/邮件/聊天检索能力 | [`autorag-mcp`](docs/agents/mcp-server.md) · [Glama 目录](https://glama.ai/mcp/servers/Marker-Inc-Korea/AutoRAG) |
| **CLI &amp; Lite** | 脚本自动化、索引管理、混合检索、重复扫描、LTR 与 Query-LoRA 微调 | [CLI 文档](docs/reference/cli.md) |
| **终端界面 (TUI)** | 终端内交互式可引导检索会话 | [`autorag tui`](docs/guide/installation.md) |
| **TypeScript SDK** | 在应用中嵌入检索 Agent 或自定义 `RetrievalMethod` | [TypeScript API](docs/reference/typescript-api.md) |
| **聊天机器人桥接** | 在 Telegram、Discord 或 WhatsApp 中直接检索电脑文件 | [消息桥接文档](docs/agents/messengers.md) |
| **桌面端应用** | macOS 与 Windows 原生 AI 文件管理器 | [**dazziapp.com**](https://dazziapp.com) |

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
> **正在寻找原版 Python AutoRAG（RAG AutoML / 流水线优化工具）？**
> 它位于 [`legacy/`](legacy/) 并持续维护（`pip install AutoRAG`、问题修复与 PyPI 发布）。详见 [`legacy/README.md`](legacy/README.md)。

## 文档与社区

- **架构与 RAG：** [工作原理](docs/contributing/architecture.md) · [索引机制](docs/indexing/overview.md) · [检索方法](docs/retrieval/overview.md) · [Jev 决策](docs/retrieval/jev.md) · [检索记忆](docs/retrieval/memory.md) · [排序学习](docs/retrieval/learning-to-rank.md) · [Query-LoRA 适配](docs/retrieval/query-lora.md) · [权限模型](docs/agents/permissions.md)
- **参考文档：** [安装指南](docs/guide/installation.md) · [CLI](docs/reference/cli.md) · [配置](docs/reference/configuration.md) · [MCP &amp; Lite](docs/agents/mcp-server.md) · [数据源](docs/datasources/overview.md) · [模型](docs/guide/models.md) · [故障排查](docs/guide/troubleshooting.md)
- **贡献与安全：** [CONTRIBUTING.md](CONTRIBUTING.md) · [MAINTAINERS](MAINTAINERS) · [AI_POLICY.md](AI_POLICY.md) · [SECURITY.md](SECURITY.md) · [SBOM 与供应链](docs/contributing/supply-chain.md) · [Discussions](https://github.com/Marker-Inc-Korea/AutoRAG/discussions) · [Discord](https://discord.gg/P4DYXfmSAs) · [r/autorag (Reddit)](https://www.reddit.com/r/autorag)

Built on [Pi](https://github.com/earendil-works/pi-mono), [MinSync](https://github.com/Marker-Inc-Korea/minsync), [im-not-llm](https://github.com/NomaDamas/im-not-llm), [lightfind](https://github.com/NomaDamas/lightfind), [dupey](https://github.com/NomaDamas/dupey), [kordoc](https://github.com/chrisryugj/kordoc), and more ([notices](docs/contributing/supply-chain.md#licenses-and-notices)).

## 开源协议

AutoRAG Agent 采用 [Apache-2.0](LICENSE) 协议；`legacy/` 同样采用 [Apache-2.0](legacy/LICENSE) 协议。第三方声明见 [`NOTICE`](NOTICE)。
