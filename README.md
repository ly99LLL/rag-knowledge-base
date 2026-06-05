# 📚 RAG Knowledge Base — 个人知识库智能问答系统

<p align="center">
  <strong>将你的日记、笔记、文档变成可对话的知识助手。</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/Embedding-BGE--small--zh--v1.5-green.svg" alt="BGE">
  <img src="https://img.shields.io/badge/LLM-DeepSeek%20Chat-purple.svg" alt="DeepSeek">
  <img src="https://img.shields.io/badge/Vector%20DB-ChromaDB-orange.svg" alt="ChromaDB">
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License">
  <img src="https://img.shields.io/badge/Platform-Win%20%7C%20Mac%20%7C%20Linux-lightgrey.svg" alt="Platform">
</p>

---

> 基于 RAG（检索增强生成）架构，融合 **BM25 关键词检索** + **BGE 向量语义搜索** + **RRF 融合算法**，搭载 **DeepSeek 大模型**生成回答。专为中文文本深度优化，支持混合检索、Agentic RAG 迭代推理、多轮对话记忆、4层中文人名隐私保护、RAGAS 5 维质量评估、一键启动。

---

## 🏗️ 系统架构

```
┌──────────────────────────────────────────────────────────────────────┐
│                        RAG KNOWLEDGE BASE                            │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │  Web UI      │    │  CLI (Rich)  │    │  launch.py (一键)     │  │
│  │  Flask+HTML  │    │  Interactive │    │  Auto-deps+Start     │  │
│  └──────┬───────┘    └──────┬───────┘    └──────────┬───────────┘  │
│         │                   │                       │               │
│         └───────────────────┼───────────────────────┘               │
│                             │                                       │
│                    ┌────────┴────────┐                              │
│                    │   Pipeline      │                              │
│                    │   Orchestrator  │                              │
│                    └────────┬────────┘                              │
│                             │                                       │
│         ┌───────────────────┼───────────────────┐                   │
│         │                   │                   │                   │
│    ┌────┴────┐         ┌────┴────┐         ┌────┴────┐             │
│    │ INGEST  │         │  QUERY  │         │  AGENTIC │             │
│    │ Pipeline│         │ Pipeline│         │   RAG    │             │
│    └────┬────┘         └────┬────┘         └────┬────┘             │
│         │                   │                   │                   │
│  Loader │ Chunker    Embedder│Retriever    Plan │ Synthesize        │
│    ↓    │   ↓            ↓   │   ↓           ↓  │    ↓              │
│  [txt]  │ [600char]   [BGE] │ [BM25+Vec]  [2-4]│ [Answer]          │
│  [pdf]  │ [80overlap] [512d]│ [RRF k=60]  [sub-]│ [Sources]        │
│  [md]   │                   │              [queries]                │
│         └───────────────────┴───────────────────┘                   │
│                             │                                       │
│                    ┌────────┴────────┐                              │
│                    │   Middleware     │                              │
│                    │   Pipeline       │                              │
│                    │ PII │ Cleaner    │                              │
│                    └────────┬────────┘                              │
│                             │                                       │
│                    ┌────────┴────────┐                              │
│                    │  Vector Store   │                              │
│                    │  (ChromaDB)     │                              │
│                    │  + BM25 Index   │                              │
│                    └─────────────────┘                              │
└──────────────────────────────────────────────────────────────────────┘
```

### 数据流

```
Document (.txt/.md/.pdf)
    │
    ▼
Loader ──► [PII Anonymizer] ──► [Text Cleaner]
    │
    ▼
Chunker (Recursive: 段落 → 句子 → 字符, 600 char / 80 overlap)
    │
    ▼
Embedder (BAAI/bge-small-zh-v1.5, 512-dim, L2 normalized)
    │
    ▼
Vector Store (ChromaDB, cosine similarity, persistent)
    │
    ▼
Query ──► [Middleware] ──► Embed ──► Hybrid Retrieve ──► Generate ──► Answer
                         │                      │
                   BM25 (keyword)          RRF Fusion
                   Vector (semantic)       (k=60, 0.3/0.7)
```

---

## 📖 项目简介

**RAG Knowledge Base** 是一个面向个人的、完整可用的 RAG（Retrieval-Augmented Generation，检索增强生成）知识库系统。它能够将你的日记、笔记、文档等文本资料摄入到向量数据库中，之后你可以用自然语言提问，系统会从知识库中检索相关内容并调用大语言模型生成高质量的回答。

本项目以我个人 **3 个月（2024 年 3 月至 5 月）的 42 篇中文日记**为知识库——包含日常记录、反思、观点与感悟。通过这个系统，你可以像与一个了解你全部经历的朋友对话一样，询问"我最近在忙什么？""我对 AI 有什么看法？""我和朋友们参加了什么活动？"等问题。

### 核心设计理念

> **"从零构建，不做黑盒"** — 不依赖 LangChain 或 LlamaIndex，所有核心逻辑手写。从底层 Embedding 加载、分词策略设计、BM25 统计算法、RRF 融合，到上层的 Agentic RAG 迭代推理、RAGAS 评估——每个环节都亲手实现。

> **"隐私内建，而非外挂"** — 多层中文人名检测与匿名化中间件，在文本进入向量库之前自动替换真实姓名。

> **"为中国用户优化"** — HuggingFace 镜像、DeepSeek API、jieba 中文分词、中文人名检测、BGE 中文 Embedding——全链路中文/中国网络适配。

---

## 💡 创作缘由

### 1. 个人知识管理的痛点

在 AI 时代，我们每天都在产生大量的文字——日记、笔记、项目文档、会议记录……但这些文字散落在各个文件中，时间久了便被遗忘。我写下它们，却很少回头翻阅。**知识被记录却不被利用，这本身就是一种浪费。**

### 2. "第二大脑"的构想

我一直渴望拥有一个"第二大脑"——一个能够记住我所有记录、并在我需要时精准调取信息的系统。RAG 技术恰好是这一构想的完美实现方式：将个人文档向量化存储，用自然语言查询，让 AI 帮你回忆和总结。

### 3. 从零开始学习 AI 工程

作为 AI 领域的学习者，我渴望亲手搭建一个完整的、生产级可用的 RAG 系统，而不是仅仅调用现成的 API 或使用封装好的框架。**从底层的 embedding 模型加载、分词策略设计、混合检索的 RRF 融合算法，到上层的 Agentic RAG 迭代推理、RAGAS 评估体系——每一个环节都亲手实现，才能真正理解 RAG 的全貌。**

### 4. 隐私保护的考量

日记是非常私密的文本，包含真实姓名和敏感信息。直接将日记上传到云端 AI 服务存在隐私风险。因此，我设计了一套**多层中文人名检测与匿名化中间件**，在文本被存入向量库之前自动替换真实姓名——让隐私保护成为系统的内置能力，而非事后补救。

---

## 🎨 创作灵感

### 技术灵感

| 来源 | 启发 |
|------|------|
| **LangChain / LlamaIndex** | 借鉴组件化、可插拔的架构设计，但选择自己实现核心逻辑，避免"黑盒"依赖 |
| **RAGAS 论文** (Shahul 等, 2023) | RAG 系统的 5 维度质量评估框架——忠实度、答案相关性、上下文精确度、上下文召回率、答案正确性。支持 LLM 评判与启发式双重模式 |
| **Reciprocal Rank Fusion (RRF)** | Cormack 等提出的无参数排序融合方法——本项目用 k=60 融合 BM25 关键词检索与向量语义搜索，权重 0.3/0.7 |
| **BGE Embedding 模型** (BAAI) | bge-small-zh-v1.5 — 目前最好的中文轻量级 Embedding 模型之一，512 维向量在精度和效率之间取得了很好的平衡 |
| **jieba 分词** | 中文词级分词 + 字符 bigram/trigram 混合策略，确保无空格分隔的中文文本检索质量 |

### 产品灵感

| 来源 | 启发 |
|------|------|
| **Notion AI** | "对个人知识库提问"的产品价值 |
| **Obsidian + Copilot** | 本地知识管理与 AI 辅助的结合范式 |
| **ChatGPT Memory** | 多轮对话记忆系统——查询改写、滑动窗口、自动摘要 |

### 个人灵感

- 记了 3 个月的日记，积攒了大量文字——**"如果能和过去的自己对话该多好"**
- 总是忘记自己之前的想法和计划——需要一个外部记忆系统
- 想做一个能真正跑起来、有完整前后端、可演示的个人项目——**从"想"到"做"**

---

## ✨ 特性

### 🧠 核心检索能力

| 特性 | 技术细节 |
|------|---------|
| **混合检索 (Hybrid Retrieval)** | BM25 关键词匹配 (rank-bm25 + jieba 中文分词) + BGE 向量语义搜索 (512-dim cosine)，通过 RRF (Reciprocal Rank Fusion, k=60) 融合。BM25 精确匹配人名、日期、专有名词；向量搜索捕捉语义相似与同义改写。权重：BM25 0.3，向量 0.7 |
| **Agentic RAG 迭代推理** | Plan → Retrieve → Synthesize 多步循环。**快速模式** (默认): 2 次 API 调用 (~10-15秒) — Plan 将问题分解为 2-4 个子查询 → Multi-angle 检索 → Synthesize 合成。**完整模式**: 增加 Reflect、Followup、Rerank、Verify 步骤 (~30-60秒) |
| **中文分词策略** | BM25 分词: jieba 词级分词 + 字符 bigram/trigram + 英文空格分词 + 字母数字提取。确保中文检索质量的同时支持中英混合文本 |

### 💬 对话体验

| 特性 | 技术细节 |
|------|---------|
| **多轮对话记忆** | 滑动窗口 + 自动摘要机制。旧对话不会被简单丢弃，而是被 LLM 压缩为摘要保留（自动触发阈值: 3000 tokens）。兼顾长期记忆与 token 成本 |
| **查询改写 (Query Rewriting)** | 自动解析代词（"他"→人名）、省略（"那个呢？"→完整问题）、追问检测。基于 8 种中文跟随模式正则 + LLM 重写双保险 |
| **会话持久化** | 对话历史保存为 JSON 文件（`data/sessions/`），支持保存、加载、删除会话。服务器重启后对话仍在 |

### 🔒 隐私保护

| 特性 | 技术细节 |
|------|---------|
| **智能人名匿名化** | **4 层检测策略**: L1 显式映射（config 提供）→ L2 社交动词上下文锚定（说/告诉/和/跟/找 + 角色头衔）→ L3 跨文件频率分析 → L4 姓氏正则（183 个中国姓氏）+ 60+ 停用词过滤 + 40+ 停用双字词过滤。检测到的人名自动替换为假名，同一真名通过 MD5 哈希始终映射到同一假名 |
| **Text Cleaner 中间件** | 清理零宽字符、控制字符、多余空白，规范换行。在文档摄入和查询输出两个环节均生效 |

### 📊 质量评估

| 特性 | 技术细节 |
|------|---------|
| **RAGAS 5 维评估** | Faithfulness（忠实度）、Answer Relevancy（答案相关性）、Context Precision（上下文精确度）、Context Recall（上下文召回率）、Answer Correctness（答案正确性）。加权复合分: 0.30/0.20/0.20/0.20/0.10。**双模式**: LLM 评判（精确）与启发式计算（快速、离线）。中文适配：使用滑动窗口 n-gram (2-4 字符) 重叠，而非贪婪正则 |
| **自测系统 (Self-Test)** | `/api/test` 端点: 知识库随机采样 → LLM 生成测试问题 → 运行完整 RAG 管线 → 4 维评委打分（grounding, relevance, completeness, clarity + overall LLM judge）。目标平均分 ≥ 90/100。单次 LLM 调用高效评分 |
| **评估报告导出** | 支持 JSON 格式导出，包含均值、标准差、通过率、各样本详细分数 |

### 🏗️ 架构设计

| 特性 | 技术细节 |
|------|---------|
| **插件化架构** | 7 类组件（Loader、Chunker、Embedder、Store、Retriever、Generator、Middleware）全部通过 `@Registry.register_*` 装饰器自注册。配置文件中只需改一个名字即可切换实现 |
| **级联默认值** | 内置默认值 → `config.yaml` 覆盖 → 环境变量覆盖。配置文件缺失时系统仍可运行（回退至纯向量检索） |
| **优雅降级** | Embedding 模型下载失败 → MD5 字符 n-gram 离线 fallback (512-dim L2 归一化)。API 调用失败 → 2 次重试 + 展示检索片段 fallback。模型未就绪 → 前端轮询等待，最多 90 秒 |

### 🖥️ 多界面

| 界面 | 技术细节 |
|------|---------|
| **Web 界面** | Flask REST API (8 个端点) + 原生 HTML/CSS/JS（零框架依赖，~700 行前端）。侧边栏: 系统状态 × 设置 × 会话管理 × 自测工具。主区: 聊天气泡 + 检索来源展示 + 置信度评分 (高/中/低三档) + BM25/Vector 检索计数 |
| **CLI 命令行** | 基于 Rich 库的终端交互界面，支持 Markdown 渲染、彩色输出。6 个命令: `ingest`、`query`、`interactive`、`stats`、`list`、`clear` |
| **一键启动** | `launch.py` → 自动检测 Python 版本 → 安装缺失依赖 → 加载 `.env` API Key → 启动 Flask 服务器 → 打开浏览器。Windows 用户双击 `启动.bat` |

### 📡 REST API 端点

| 端点 | 方法 | 说明 |
|------|------|------|
| `/` | GET | 主页面 (HTML) |
| `/api/status` | GET | 系统状态：chunk 数、BM25 索引、生成器就绪状态、内存使用 |
| `/api/init` | POST | 强制重新初始化 |
| `/api/chat` | POST | 核心问答：发送 `{message, session_id, use_agentic, use_memory, top_k}`，返回 `{answer, sources, confidence, chunk_count, bm25_count, vector_count, elapsed_ms}` |
| `/api/sessions` | GET | 列出所有已保存会话 |
| `/api/sessions` | POST | 保存当前会话 `{name}` |
| `/api/sessions/<id>` | DELETE | 删除指定会话 |
| `/api/sessions/<id>/load` | POST | 加载历史会话（返回完整消息列表） |
| `/api/sessions/new` | POST | 创建新空白会话 |
| `/api/test` | POST | 运行自测 `{num_questions}` → 返回评分结果、问题列表、迭代历史 |

---

## 🛠️ 技术栈

### 核心技术

| 层级 | 技术 | 选型理由 |
|------|------|---------|
| **嵌入模型** | BAAI/bge-small-zh-v1.5 (512-dim) | 中文最优轻量级 Embedding，sentence-transformers 加载，L2 归一化 |
| **向量存储** | ChromaDB (PersistentClient) | 本地持久化，余弦相似度检索，零配置 |
| **关键词检索** | BM25 (rank-bm25) + jieba 分词 | 中文词级+字级 n-gram 混合分词，精确匹配人名/日期/专有名词 |
| **大语言模型** | DeepSeek Chat (OpenAI-compatible API) | 中文能力优秀，国内可直接访问，价格低廉 |
| **Web 框架** | Flask + Flask-CORS | 轻量可靠，同步初始化，无 WebSocket 连接问题 |
| **前端** | 原生 HTML/CSS/JS（零框架） | 极简、零依赖、首屏加载 < 0.1s |
| **CLI** | Rich + Click | Markdown 渲染、彩色终端输出 |

### 工程基础设施

| 类别 | 技术 |
|------|------|
| **配置管理** | PyYAML，级联默认值（`_DEFAULTS` → `config.yaml` → 环境变量），点号键访问 (`pipeline.query.top_k`) |
| **文档加载** | PyPDF2（PDF）、自研 TextLoader/DirectoryLoader（递归遍历，扩展名过滤） |
| **文本分块** | Recursive Character Splitter（段落 `\n\n` → 句子 `。！？` → 字符，600 char / 80 overlap） |
| **评估框架** | 自研 RAGAS 5 维评估（无 LangChain 依赖），LLM 评判 + 启发式双模式 |
| **隐私保护** | 自研 SmartAnonymizer（4 层中文人名检测 + MD5 确定性假名映射） + PIIAnonymizer（正则 + 重复名检测） |
| **Python** | 3.9+，类型注解 (`from __future__ import annotations`)，dataclass 数据模型 |

### 中国地区特别适配

| 适配项 | 方案 |
|--------|------|
| **HuggingFace 镜像** | `HF_ENDPOINT=https://hf-mirror.com`，国内用户可正常下载模型。代码内置三梯队加载：直接下载 → HF 镜像 → 离线 fallback |
| **DeepSeek API** | `api.deepseek.com`，国内可直接访问，中文能力优秀 |
| **jieba 分词** | 中文词级 + 字级 bigram/trigram 混合分词策略，确保中文无空格文本的检索召回率 |

### 依赖清单

```
flask, flask-cors          # Web 服务器
chromadb                   # 向量存储
openai                     # DeepSeek API 客户端 (OpenAI-compatible)
sentence-transformers      # BGE Embedding 模型加载
rank-bm25                  # BM25 关键词检索
jieba                      # 中文分词
pyyaml                     # 配置解析
rich, click                # CLI 终端界面
numpy, scipy               # 科学计算
PyPDF2                     # PDF 文档加载
```

---

## 🏆 项目成果

### 量化成果

| 指标 | 数值 |
|------|------|
| **知识库文档数** | 42 篇中文日记 (2024.3 - 2024.5) |
| **向量化片段数** | ~285 chunks (每 chunk 约 600 字符，80 字符重叠) |
| **Embedding 维度** | 512 维 (L2 归一化) |
| **BM25 索引文档** | ~285 篇 (内存索引，启动时自动从 ChromaDB 重建) |
| **混合检索融合算法** | RRF (Reciprocal Rank Fusion), k=60, BM25 0.3 / Vector 0.7 |
| **RAGAS 评估指标** | 5 维 (忠实度 30% + 相关性 20% + 精确度 20% + 召回率 20% + 正确性 10%) |
| **Agentic RAG 子查询** | 每问题 2-4 个角度子查询 |
| **API 响应时间** | 快速模式 ~3-8 秒 (含检索+生成)；完整模式 ~15-30 秒 |
| **首次启动时间** | 25-40 秒 (BGE 模型 HF 验证，~20 次 HEAD 请求)；后续 ~3 秒 |
| **代码量** | ~3500+ 行 Python (类型注解完整)，~700 行前端 (零框架)，~600 行 CSS |

### 功能成果

- ✅ **两条完整管线**: Ingest（文档摄入, 7 步）和 Query（智能问答, 5 步）
- ✅ **混合检索**: BM25 + Vector 双路召回 + RRF 无参数融合 + 来源追踪
- ✅ **Agentic RAG**: Plan → Retrieve → Synthesize 迭代推理，自信度评分
- ✅ **多轮对话**: 查询改写 (8 种中文跟随模式) + 滑动窗口 + 自动摘要
- ✅ **隐私保护**: 4 层中文人名检测 (显式映射 / 社交上下文 / 频率分析 / 姓氏正则) + 183 姓氏库 + 100+ 停用词
- ✅ **质量评估**: RAGAS 5 维评估 (LLM 评判 + 启发式双模式) + 自测系统 (问题生成→打分→报告)
- ✅ **两个界面**: Web 应用 (Flask 8 REST 端点 + 原生前端) + CLI (Rich TUI, 6 个命令)
- ✅ **一键启动**: `python launch.py` 自动检测/安装/加载/启动 + 双击 `启动.bat`
- ✅ **插件架构**: 7 类组件全部可插拔，装饰器注册 + 配置文件切换
- ✅ **优雅降级**: 模型下载失败→离线 fallback、API 失败→检索片段展示、模型未就绪→前端轮询

### 个人成果

- 🎮 **Game Jam 策划经验**: 项目中融入了我在 Game Jam 中学到的"从玩家角度思考"的设计理念——做产品也是"接住用户"
- ✍️ **写作与表达能力**: 日记中反复反思"说话要吐字清晰、要有逻辑"，而做这个项目本身就是一次"表达"——用代码和文档清晰地向他人展示自己的想法
- 🧠 **元认知能力**: 通过将日记导入知识库并用 AI 回顾，获得了对自己思维模式的更深理解——这正是项目日记中提到的"要主动搜索，而非被动接受推荐算法投喂"

---

## 🚀 快速部署

### 环境要求

| 要求 | 说明 |
|------|------|
| **Python** | 3.9+ (launch.py 自动检测) |
| **DeepSeek API Key** | [免费注册获取](https://platform.deepseek.com/api_keys) |
| **操作系统** | Windows / macOS / Linux |
| **网络** | 国内用户需设置 `HF_ENDPOINT=https://hf-mirror.com` |

### 三步启动

```bash
# Step 1: 克隆仓库
git clone https://github.com/ly99LLL/rag-knowledge-base.git
cd rag-knowledge-base

# Step 2: 配置 API Key
echo "DEEPSEEK_API_KEY=sk-your-key-here" > .env
echo "HF_ENDPOINT=https://hf-mirror.com" >> .env   # 国内用户必须

# Step 3: 一键启动（自动安装依赖）
python launch.py
```

Windows 用户可直接双击 `启动.bat`。

### 启动流程详解

`launch.py` 会自动执行以下步骤：

```
[1/4] 检查 Python 版本 (需要 3.8+)
[2/4] 检查依赖 (flask, chromadb, openai, sentence-transformers, rank-bm25, jieba, pyyaml, rich, numpy)
       → 缺失自动 pip install
[3/4] 加载 API Key (.env 文件 → 系统环境变量)
       → 支持 DEEPSEEK_API_KEY 和 OPENAI_API_KEY
[4/4] 启动 Flask 服务器 (http://localhost:7860) + 打开浏览器
       → 首次启动: 25-40 秒 (BGE 模型验证)
       → 后续启动: ~3 秒
```

### 添加你自己的文档

```bash
# 将你的 .txt / .md / .pdf 文件放入 data/documents/
cp ~/my-notes/*.txt data/documents/

# 运行摄入命令 (通过 CLI)
python -m src.cli.main ingest

# 或通过 Web UI 的 /api/init 端点触发重新摄入
curl -X POST http://localhost:7860/api/init

# 开始提问！
python -m src.cli.main query "我最近在忙什么？"
```

### CLI 命令参考

```bash
python -m src.cli.main ingest [路径]      # 摄入文档到知识库
python -m src.cli.main query "你的问题"    # 单次问答
python -m src.cli.main interactive        # 交互式对话（Rich TUI）
python -m src.cli.main stats              # 查看知识库统计
python -m src.cli.main list               # 列出所有注册插件
python -m src.cli.main clear              # 清空知识库
```

### 自定义配置

编辑 `config.yaml` 的核心配置项：

```yaml
# ── 检索策略 ──
pipeline:
  query:
    retriever: "hybrid"       # "simple" = 纯向量, "hybrid" = BM25+向量
    generator: "deepseek"
    top_k: 5                   # 每次检索返回的片段数

# ── Agentic RAG ──
agentic:
  enabled: true                # 启用 Agentic RAG 迭代推理
  max_iterations: 3            # 最大 Plan→Retrieve→Reflect 循环数
  final_top_k: 15              # 最终合成使用的片段数
  confidence_threshold: 0.7    # 最低置信度阈值
  verify_enabled: true         # 交叉验证答案

# ── 生成器 ──
generators:
  deepseek:
    model: "deepseek-chat"     # 或 "deepseek-reasoner"
    max_tokens: 2000
    temperature: 0.7
    system_prompt: |
      你是一个知识库助手，请根据提供的文档片段回答用户问题。
      只根据提供的资料回答，不要编造信息。

# ── 隐私保护 ──
pii:
  enabled: true                # 开启人名匿名化
  auto_detect: true            # 自动检测中文人名 (4层策略)
  reverse_in_output: false     # 输出中不还原真实姓名
  name_mapping: {}             # 显式映射: {"张三": "小明"}
```

---

## 🧭 项目意义

### 对个人的意义

1. **知识的外部化**: 将头脑中的想法、日记中的感悟转化为可检索、可回顾的外部知识库。"写下 → 存储 → 检索 → 反思"形成了一个完整的知识循环。

2. **AI 素养的实践**: 亲手搭建一个 RAG 系统的经历让我深刻理解了 LLM 的边界——RAG 不是魔法，而是一套精心设计的管线。Embedding 的质量、检索策略的选择、上下文的组织方式、prompt 的措辞——每一个环节都影响最终答案的质量。

3. **隐私意识的觉醒**: 在做 PII 匿名化功能的过程中，我意识到在 AI 时代，隐私保护不是"要不要做"的选择题，而是"怎么做"的工程题。技术可以也应该被用来保护隐私。

4. **全栈能力的锻炼**: 从 Python 后端的 Pipeline 架构、向量存储的选型、Flask API 的设计，到前端 HTML/CSS/JS 的交互实现——这是一个完整的全栈工程实践。

### 对技术的意义

1. **中文 RAG 的参考实现**: 许多 RAG 教程以英文为主，本项目展示了针对中文场景的完整方案——中文分词策略 (jieba + n-gram)、中文 Embedding 模型选择 (BGE)、中文人名检测 (4 层)、中英文混合文本处理。

2. **无框架依赖的 RAG**: 不依赖 LangChain 或 LlamaIndex，所有核心逻辑手写。这意味着更少的抽象泄漏、更清晰的调试路径、更灵活的自定义空间。

3. **插拔式架构的示范**: 通过 `@Registry.register_*` 装饰器注册 + 配置文件按名选择，展示了一种优雅的插件化系统设计范式。添加新组件只需: 继承基类 → 加装饰器 → 改配置，零侵入。

4. **RAG 评估的实践**: 自研 RAGAS 评估系统展示了如何系统性地衡量 RAG 系统质量，支持 LLM 评判与启发式双模式，中文适配的滑动窗口 n-gram 避免贪婪正则匹配。

---

## 📈 对我能力的提升

### 技术能力

| 能力维度 | 具体提升 |
|----------|---------|
| **RAG 全流程理解** | 从文档加载、文本分块、向量嵌入、混合检索、RRF 融合到 LLM 生成——掌握了 RAG 管线的每个环节及其设计决策背后的权衡。理解了 chunk_size 如何影响检索粒度、overlap 如何平衡上下文连续性、RRF 的 k 值如何影响融合结果 |
| **中文 NLP** | 深入理解了中文分词（jieba 词级 + 字符 n-gram）、中文 Embedding 模型（BGE 系列）、中文人名检测（正则 + 上下文锚定 + 跨文件频率分析 + 停用词过滤） |
| **系统架构设计** | 实践了插件注册表模式（类级别装饰器注册）、级联配置（内置默认值 → YAML → 环境变量）、中间件管道（before_query / after_load / after_chunk / after_generate）、单例缓存（class-level model singleton）、优雅降级（三梯队模型加载 + fallback embedder） |
| **向量检索** | 理解了 Embedding 的语义空间、余弦相似度检索、BM25 统计算法（TF-IDF 变体），以及混合检索中 RRF 融合相对于线性加权的优势（无参数、鲁棒、不受分数尺度影响） |
| **LLM 应用开发** | 掌握了 prompt engineering（system/user 消息构建）、API 调用重试策略（2 次 + 1.5s 间隔）、token 预算管理（估算函数 中 0.6/字 + 英 0.25/字）、fallback 机制（API 失败→检索片段展示） |
| **全栈开发** | Python 后端 (Flask 8 REST 端点 + 同步初始化) + 前端原生 HTML/CSS/JS (零框架、轮询状态、渐进增强) 的完整应用开发 |
| **评估方法论** | 学习了 RAG 系统的质量标准——忠实度（答案是否基于检索上下文）、相关性（答案是否切题）、精确度（检索信号噪声比）、召回率（是否遗漏关键信息）、正确性（事实准确度）——并亲手实现了完整的评估管线 |

### 软技能

| 能力维度 | 具体提升 |
|----------|---------|
| **项目规划与执行** | 从"想做一个 RAG 系统"到可运行的完整项目，经历了需求分析、架构设计、增量开发、测试优化的完整周期。拆解为: 数据模型 → 加载器 → 分块器 → 嵌入器 → 向量库 → 检索器 → 生成器 → 中间件 → Web UI → 评估 → CLI |
| **文档能力** | 学会了如何为技术项目撰写结构清晰、面向用户的文档——让不熟悉代码的人也能理解项目价值。README 遵循: 简介 → 缘由 → 灵感 → 特性 → 技术栈 → 成果 → 部署 → 意义 → 成长的故事线 |
| **Debug 能力** | 调试过 HuggingFace 国内下载超时 (→ HF 镜像 + 三梯队加载)、ChromaDB 持久化路径问题 (→ 绝对路径 + Path 封装)、BM25 分词匹配失败 (→ jieba + n-gram 混合策略 + 停用词过滤)、LLM API 调用超时 (→ 30s timeout + 2 次重试 + fallback) |
| **产品思维** | 从"技术能做什么"转向"用户需要什么"——一键启动 (launch.py)、前端状态轮询 (90s 超时窗口)、错误友好提示 (503 + 重试提示)、BM25/Vector 检索计数展示 |
| **自我反思** | 这个项目本身就是日记管理工具，而日记是反思的载体。做这个项目的过程中，我不断回顾自己的日记内容，也反思了自己的学习方式和工作习惯 |

### 认知升级

1. **"入门容易，精通难"**: AI 时代，借助 LLM 可以快速入门任何技术。但真正深入理解——知道为什么选 BGE 而不是 text2vec，知道 RRF 的 k=60 如何影响融合结果，知道 chunk_size=600 对中文日记检索质量的影响——这些需要亲自动手、反复试错。

2. **"从底层学起，借助 AI 加速"**: 日记中写到的这个观点在项目中得到了验证。我没有用 LangChain 的 `RecursiveCharacterTextSplitter`，而是自己实现了递归分块器——这让我真正理解了分块策略的本质。

3. **"主动搜索胜过算法投喂"**: 日记中反复提到要杜绝推荐算法的被动内容消费。做这个项目就是"主动搜索"的最佳实践——我带着问题去查文档、看论文、写代码，而不是刷教程视频。

4. **"多做、多说、多表达"**: 这也是日记中的反思。把这个项目写出来、展示出来，就是一次表达练习。好的技术作品不应该是躺在 GitHub 上的代码，而应该是能被他人理解和使用的产品。

---

## 📁 项目结构

```
rag-kb/
├── launch.py                   # 一键启动器（自动安装依赖 → 加载.env → 启动服务器 → 打开浏览器）
├── 启动.bat                    # Windows 双击入口
├── config.yaml                 # 用户配置（覆盖内置默认值，组件级配置）
├── requirements.txt            # Python 依赖清单
├── .env.example                # 环境变量模板
├── CLAUDE.md                   # AI 编码助手指导文件
├── README.md                   # 项目文档（你正在读的）
│
├── src/
│   ├── core/                   # 核心引擎（6 个模块）
│   │   ├── config.py           # 级联配置：内置默认值 → YAML 覆盖 → 环境变量。点号键访问
│   │   ├── registry.py         # 插件注册表：7 类组件装饰器注册 + 按名查找 + 列表
│   │   ├── pipeline.py         # 管线编排：Ingest (7步) + Query (5步) + 中间件挂载
│   │   ├── agentic_rag.py      # Agentic RAG：Plan → Retrieve → Synthesize 迭代推理
│   │   ├── conversation.py     # 对话记忆：查询改写 + 滑动窗口 + 自动摘要 + 会话持久化
│   │   ├── ragas_eval.py       # RAGAS 5 维评估：无 LangChain 依赖，LLM+启发式双模式
│   │   └── document.py         # Document / Chunk 数据模型（dataclass + UUID）
│   │
│   ├── loaders/                # 文档加载器（3 个实现）
│   │   ├── directory_loader.py # 递归遍历目录，扩展名过滤
│   │   ├── text_loader.py      # 纯文本加载，编码检测
│   │   └── pdf_loader.py       # PyPDF2 加载
│   │
│   ├── chunkers/               # 文本分块器（2 个实现）
│   │   ├── recursive_chunker.py # 递归字符分割：段落(\n\n) → 句子(。！？) → 字符
│   │   └── markdown_chunker.py  # Markdown 结构感知分块（按标题分段）
│   │
│   ├── embeddings/             # 嵌入模型（1 个实现）
│   │   └── bge_embedder.py     # BGE-small-zh-v1.5：三梯队加载 + 离线 MD5 n-gram fallback
│   │
│   ├── stores/                 # 向量存储（1 个实现）
│   │   └── chroma_store.py     # ChromaDB 持久化存储，余弦相似度检索
│   │
│   ├── retrievers/             # 检索器（2 个实现）
│   │   ├── simple_retriever.py # 纯向量检索（ChromaDB query）
│   │   └── hybrid_retriever.py # 混合检索：BM25 + Vector + RRF (k=60) + 来源追踪
│   │
│   ├── generators/             # 生成器（1 个实现）
│   │   └── deepseek_generator.py # DeepSeek API：OpenAI 兼容，2次重试，30s超时，fallback
│   │
│   ├── middleware/             # 中间件（4 个模块）
│   │   ├── pii_anonymizer.py   # 人名匿名化：正则检测 + 重复名检测 + MD5 确定性假名映射
│   │   ├── smart_anonymizer.py # 智能匿名器：4 层检测策略（显式/上下文/频率/姓氏正则）
│   │   ├── name_scanner.py     # 人名扫描工具（独立运行）
│   │   └── text_cleaner.py     # 文本清理：零宽字符、控制字符、多余空白规范化
│   │
│   ├── cli/                    # 命令行界面
│   │   └── main.py             # CLI 入口：6 个命令 + Rich TUI 交互模式
│   │
│   └── web/                    # Web 界面
│       ├── flask_server.py     # Flask REST API：8 个端点 + 自测系统 + 同步初始化
│       └── static/
│           ├── index.html      # 前端页面（侧边栏 + 聊天区 + 状态栏 + 测试面板）
│           ├── app.js          # 前端逻辑（状态轮询、会话管理、自测渲染、设置控制）
│           └── style.css       # 样式（CSS 变量、响应式、深色主题兼容）
│
└── data/
    ├── documents/              # 42 篇中文日记（.txt）+ 示例笔记（notes.md）
    ├── vectors/                # ChromaDB 向量数据（自动生成，gitignore）
    └── sessions/               # 对话历史 JSON（自动生成，gitignore）
```

---

## 🔧 扩展开发

得益于插件架构，添加新组件非常简单。以添加一个自定义检索器为例：

```python
# src/retrievers/my_retriever.py
from src.retrievers.base import BaseRetriever
from src.core.registry import Registry
from src.core.document import Chunk

@Registry.register_retriever("my_awesome_retriever")
class MyRetriever(BaseRetriever):
    def retrieve(
        self,
        query_vector: list[float] | None = None,
        top_k: int = 5,
        query_text: str = "",
    ) -> list[Chunk]:
        # 你的自定义检索逻辑
        # 可以访问 self._store (向量库) 和 self.config (配置)
        return chunks
```

然后在 `config.yaml` 中一行切换：

```yaml
pipeline:
  query:
    retriever: "my_awesome_retriever"  # 原来是 "hybrid"
```

别忘了在 `src/cli/main.py` 和 `src/web/flask_server.py` 中 import 你的模块（触发 `@Registry.register_*` 装饰器）：

```python
import src.retrievers.my_retriever  # noqa: F401
```

**可扩展的 7 类组件:**
- `BaseLoader` — 文档加载器 (before: file → after: Document list)
- `BaseChunker` — 文本分块器 (before: Document → after: Chunk list)
- `BaseEmbedder` — 嵌入模型 (text → 512-dim vector)
- `BaseStore` — 向量存储 (add / search / count / clear)
- `BaseRetriever` — 检索器 (query_vector + query_text → ranked chunks)
- `BaseGenerator` — 生成器 (question + chunks → answer)
- `BaseMiddleware` — 中间件 (after_load / after_chunk / before_query / after_generate)

---

## ⚠️ 注意事项

### 首次启动
- **首次启动较慢**: BGE 模型首次下载/验证约需 25-40 秒。sentence-transformers 会对 HuggingFace 仓库发起约 20 次 HEAD 请求以验证缓存文件。这是正常行为，后续启动仅需约 3 秒
- **必须设置 HF 镜像**: 国内用户务必在 `.env` 中设置 `HF_ENDPOINT=https://hf-mirror.com`，否则模型下载会失败

### 索引管理
- **BM25 索引在内存中**: 摄入新文档后需调用 `hybrid_retriever.rebuild_from_store()` 重建 BM25 索引。Web 服务器在初始化时自动执行；CLI 需手动执行
- **配置默认值回退**: `config.py` 内置默认值中 `retriever: "simple"`，若 `config.yaml` 缺失或损坏，系统将悄无声息地回退到纯向量检索——BM25 混合检索不可用

### 安全
- **API Key 安全**: `.env` 文件已列入 `.gitignore`，切勿提交到 Git。生成器会扫描当前目录和项目根目录来寻找 `.env`
- **敏感文档**: 建议保持 PII 匿名化开启 (`pii.enabled: true`)，系统将在摄入时自动替换检测到的中文人名

### 端口
- **端口冲突**: 如果 7860 端口被占用（如旧 Gradio 服务），请先终止占用的进程。若看到 `{"detail":"Not Found"}` (FastAPI 格式错误响应)，说明旧的 Gradio 服务器正在运行——用 `taskkill //F //IM python.exe` 终止

### API 限制
- **DeepSeek API 速率限制**: 免费账户有调用频率限制。Agentic RAG 完整模式每次查询可能调用 5-6 次 API，建议日常使用快速模式 (2 次 API 调用)
- **中文 curl 测试**: Bash 中的 curl 会乱码中文字符，请使用 Python 的 `urllib.request` 测试含中文的 API 调用

---

## 📄 开源协议

MIT License — 自由使用、修改、分发。

---

<p align="center">
  <em>"人所做的事情、所说的话、所写的字，构成了一个人存在的痕迹。有了这个系统，这些痕迹不再随时间消逝——它们可以被检索、被回顾、被反思，成为你认识自己的一面镜子。"</em>
</p>

<p align="center">
  —— 2024 年夏天，项目竣工之际
</p>
