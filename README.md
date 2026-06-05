 # 📚 RAG Knowledge Base — 个人知识库智能问答系统

> **将你的笔记、日记、文档变成可对话的知识助手。**
>
> 基于 RAG（检索增强生成）架构，融合 BM25 关键词检索 + BGE 向量语义搜索，搭载 DeepSeek 大模型生成回答。专为中文文本优化，支持混合检索、多轮对话记忆、智能评估与一键启动。

---

## 📖 项目简介

**RAG Knowledge Base** 是一个面向个人的、完整可用的 RAG（Retrieval-Augmented Generation，检索增强生成）知识库系统。它能够将你的日记、笔记、文档等文本资料摄入到向量数据库中，之后你可以用自然语言提问，系统会从知识库中检索相关内容并调用大语言模型生成高质量的回答。

本项目以我个人 3 个月（2024 年 3 月至 5 月）的**中文日记**为知识库——包含 42 篇日常记录、反思、观点与感悟。通过这个系统，你可以像与一个了解你全部经历的朋友对话一样，询问"我最近在忙什么？""我对 AI 有什么看法？""我和朋友们参加了什么活动？"等问题。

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

- **LangChain / LlamaIndex 的架构设计**：借鉴了其组件化、可插拔的设计理念，但选择自己实现核心逻辑，避免"黑盒"依赖
- **RAGAS 评估论文**：RAG 系统的质量评估一直是个难题。受 RAGAS 论文启发，实现了 5 维度评估体系（忠实度、答案相关性、上下文精确度、上下文召回率、答案正确性），并支持 LLM 评判与启发式双重模式
- **Reciprocal Rank Fusion (RRF)**：混合检索的关键在于融合策略。RRF 是一种无参数、鲁棒的排序融合方法——本项目用它融合 BM25 关键词检索与向量语义搜索
- **BGE 中文 Embedding 模型**：BAAI 的 bge-small-zh-v1.5 是目前最好的中文轻量级 Embedding 模型之一，512 维向量在精度和效率之间取得了很好的平衡

### 产品灵感

- **Notion AI**：Notion 的 AI 问答功能让我看到了"对个人知识库提问"的价值
- **Obsidian + Copilot**：本地知识管理与 AI 辅助的结合
- **ChatGPT Memory**：OpenAI 的记忆功能启发了我设计多轮对话记忆系统——查询改写、滑动窗口、自动摘要

### 个人灵感

- 记了 3 个月的日记，积攒了大量文字——"如果能和过去的自己对话该多好"
- 总是忘记自己之前的想法和计划——需要一个外部记忆系统
- 想做一个能真正跑起来、有完整前后端、可演示的个人项目

---

## ✨ 特性

### 🧠 核心检索能力

| 特性 | 描述 |
|------|------|
| **混合检索 (Hybrid Retrieval)** | BM25 关键词匹配 + BGE 向量语义搜索，通过 RRF（Reciprocal Rank Fusion）算法融合。默认权重：BM25 0.3，向量 0.7。BM25 精确匹配人名、日期、专有名词；向量搜索捕捉语义相似与同义改写 |
| **Agentic RAG 迭代推理** | Plan → Retrieve → Synthesize 多步循环。快速模式仅需 2 次 API 调用（约 10-15 秒）；完整模式还包含反思、追加查询、重排序与验证步骤 |
| **中文分词优化** | BM25 分词结合 jieba 词级分词 + 字符级 bigram/trigram，确保中文（无空格分隔）的检索质量。对英文使用空格分词 + 字母数字提取 |

### 💬 对话体验

| 特性 | 描述 |
|------|------|
| **多轮对话记忆** | 滑动窗口 + 自动摘要机制。旧对话不会被简单丢弃，而是被 LLM 压缩为摘要保留，兼顾长期记忆与 token 成本 |
| **查询改写 (Query Rewriting)** | 自动解析代词（"他"→人名）、省略（"那个呢？"→完整问题）、追问检测。让多轮对话像与人交谈一样自然 |
| **会话持久化** | 对话历史保存为 JSON 文件，支持保存、加载、删除会话。服务器重启后对话仍在 |

### 🔒 隐私保护

| 特性 | 描述 |
|------|------|
| **智能人名匿名化** | 4 层检测策略：L1 显式映射 → L2 社交动词上下文锚定 → L3 跨文件频率分析 → L4 姓氏正则 + 停用词过滤。检测到的人名自动替换为假名，同一真名始终映射到同一假名（确定性哈希） |
| **Text Cleaner 中间件** | 清理零宽字符、控制字符、多余空白，规范换行 |

### 📊 质量评估

| 特性 | 描述 |
|------|------|
| **RAGAS 5 维评估** | Faithfulness、Answer Relevancy、Context Precision、Context Recall、Answer Correctness。支持 LLM 评判（精确）与启发式计算（快速、离线）双模式 |
| **自测系统 (Self-Test)** | `/api/test` 端点自动从知识库采样 → 生成问题 → 运行完整 RAG 管线 → LLM 评委打分。目标平均分 ≥ 90/100 |
| **评估报告导出** | 支持 JSON 格式导出，包含均值、标准差、通过率、各样本详细分数 |

### 🏗️ 架构设计

| 特性 | 描述 |
|------|------|
| **插件化架构** | Loader、Chunker、Embedder、Store、Retriever、Generator、Middleware 全部通过装饰器注册，零侵入替换组件。配置文件只需改一个名字即可切换 |
| **级联默认值** | 内置默认值 → `config.yaml` 覆盖 → 环境变量覆盖。配置文件缺失时系统仍可运行 |
| **优雅降级** | Embedding 模型下载失败 → 离线 fallback（MD5 字符 n-gram）。API 调用失败 → 展示检索片段。模型未就绪 → 前端轮询等待，最多 90 秒 |

### 🖥️ 多界面

| 特性 | 描述 |
|------|------|
| **Web 界面** | Flask REST API + 原生 HTML/CSS/JS（零框架依赖）。侧边栏显示系统状态、设置、会话管理、自测工具。主区为聊天气泡 + 检索来源展示 + 置信度评分 |
| **CLI 命令行** | 基于 Rich 库的终端交互界面，支持 Markdown 渲染、彩色输出。命令：`ingest`、`query`、`interactive`、`stats`、`list`、`clear` |
| **一键启动** | `launch.py` 自动检测 Python 版本 → 安装缺失依赖 → 加载 `.env` API Key → 启动 Flask 服务器 → 打开浏览器。Windows 用户双击 `启动.bat` |

---

## 🛠️ 技术栈

### 核心技术

| 层级 | 技术 | 用途 |
|------|------|------|
| **嵌入模型** | BAAI/bge-small-zh-v1.5 (512-dim) | 中文文本向量化，sentence-transformers 加载 |
| **向量存储** | ChromaDB (PersistentClient) | 本地持久化向量存储，余弦相似度检索 |
| **关键词检索** | BM25 (rank-bm25) + jieba 分词 | 中文关键词匹配，与向量搜索互补 |
| **大语言模型** | DeepSeek Chat (OpenAI-compatible API) | 答案生成、查询改写、摘要、评估 |
| **Web 框架** | Flask + Flask-CORS | REST API 服务器 |
| **前端** | 原生 HTML/CSS/JS（零框架） | 轻量级、零依赖的 Web 界面 |
| **CLI** | Rich + Click | 终端交互界面 |

### 工程基础设施

| 类别 | 技术 |
|------|------|
| **配置管理** | PyYAML，级联默认值 + 点号访问 |
| **文档加载** | PyPDF2（PDF）、自研 TextLoader/DirectoryLoader |
| **文本分块** | Recursive Character Splitter（段落→句子→字符） |
| **评估框架** | 自研 RAGAS 5 维评估（无 LangChain 依赖） |
| **隐私保护** | 自研 SmartAnonymizer（多层中文人名检测） |
| **Python** | 3.9+，类型注解 (from \_\_future\_\_ import annotations) |

### 中国地区特别适配

- **HuggingFace 镜像**：`HF_ENDPOINT=https://hf-mirror.com`，国内用户可正常下载模型
- **DeepSeek API**：`api.deepseek.com`，国内可直接访问，中文能力优秀
- **jieba 分词**：中文词级 + 字级 n-gram 混合分词策略

---

## 🏆 项目成果

### 量化成果

| 指标 | 数值 |
|------|------|
| **知识库文档数** | 42 篇中文日记 |
| **向量化片段数** | ~285 chunks |
| **Embedding 维度** | 512 维 |
| **BM25 索引文档** | ~285 篇 |
| **混合检索融合算法** | RRF (k=60) |
| **RAGAS 评估指标** | 5 维（忠实度、相关性、精确度、召回率、正确性） |
| **API 响应时间** | ~3-8 秒（含检索+生成） |
| **首次启动时间** | 25-40 秒（模型下载/验证），后续 ~3 秒 |
| **代码量** | ~3500+ 行 Python，~700 行前端 |

### 功能成果

- ✅ 完整的两条管线：Ingest（文档摄入）和 Query（智能问答）
- ✅ 混合检索：BM25 + Vector 双路召回 + RRF 融合
- ✅ Agentic RAG：Plan → Retrieve → Synthesize 迭代推理
- ✅ 多轮对话：查询改写 + 滑动窗口 + 自动摘要
- ✅ 隐私保护：4 层中文人名检测与匿名化
- ✅ 质量评估：RAGAS 5 维评估 + 自测系统
- ✅ 两个界面：Web 应用（Flask + 原生前端）+ CLI（Rich TUI）
- ✅ 一键启动：`python launch.py` 或双击 `启动.bat`
- ✅ 插件架构：7 类组件全部可插拔，通过装饰器注册

### 个人成果

- 🎮 **Game Jam 策划经验**：项目中融入了我在 Game Jam 中学到的"从玩家角度思考"的设计理念——做产品也是"接住用户"
- ✍️ **写作与表达能力**：日记中反复反思"说话要吐字清晰、要有逻辑"，而做这个项目本身就是一次"表达"——用代码和文档清晰地向他人展示自己的想法
- 🧠 **元认知能力**：通过将日记导入知识库并用 AI 回顾，获得了对自己思维模式的更深理解——这正是项目日记中提到的"要主动搜索，而非被动接受推荐算法投喂"

---

## 🚀 快速部署

### 环境要求

- **Python** 3.9+
- **DeepSeek API Key**（[免费注册获取](https://platform.deepseek.com/api_keys)）
- **操作系统**：Windows / macOS / Linux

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

首次启动会自动：
1. 检查 Python 版本
2. 安装缺失的依赖包（flask, chromadb, sentence-transformers 等）
3. 加载 `.env` 文件中的 API Key
4. 下载 BGE 嵌入模型（首次需 25-40 秒，后续缓存复用 ~3 秒）
5. 启动 Flask 服务器并在浏览器中打开 `http://localhost:7860`

### 添加你自己的文档

```bash
# 将你的 .txt / .md / .pdf 文件放入 data/documents/
cp ~/my-notes/*.txt data/documents/

# 运行摄入命令
python -m src.cli.main ingest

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

编辑 `config.yaml`：

```yaml
pipeline:
  query:
    retriever: "hybrid"     # "simple" = 纯向量, "hybrid" = BM25+向量
    generator: "deepseek"
    top_k: 5                 # 每次检索返回的片段数

agentic:
  enabled: true              # 启用 Agentic RAG
  max_iterations: 3          # 最大迭代轮数
  final_top_k: 15            # 最终合成的片段数

generators:
  deepseek:
    model: "deepseek-chat"
    max_tokens: 2000
    temperature: 0.7

pii:
  enabled: true              # 开启人名匿名化
  auto_detect: true          # 自动检测中文人名
```

---

## 🧭 项目意义

### 对个人的意义

1. **知识的外部化**：将头脑中的想法、日记中的感悟转化为可检索、可回顾的外部知识库。"写下 → 存储 → 检索 → 反思"形成了一个完整的知识循环。

2. **AI 素养的实践**：亲手搭建一个 RAG 系统的经历让我深刻理解了 LLM 的边界——RAG 不是魔法，而是一套精心设计的管线。Embedding 的质量、检索策略的选择、上下文的组织方式、prompt 的措辞——每一个环节都影响最终答案的质量。

3. **隐私意识的觉醒**：在做 PII 匿名化功能的过程中，我意识到在 AI 时代，隐私保护不是"要不要做"的选择题，而是"怎么做"的工程题。技术可以也应该被用来保护隐私。

4. **全栈能力的锻炼**：从 Python 后端的 Pipeline 架构、向量存储的选型、Flask API 的设计，到前端 HTML/CSS/JS 的交互实现——这是一个完整的全栈工程实践。

### 对技术的意义

1. **中文 RAG 的参考实现**：许多 RAG 教程以英文为主，本项目展示了针对中文场景的完整方案——中文分词策略、中文 Embedding 模型选择、中文人名检测、中英文混合文本处理。

2. **无框架依赖的 RAG**：不依赖 LangChain 或 LlamaIndex，所有核心逻辑手写。这意味着更少的抽象泄漏、更清晰的调试路径、更灵活的自定义空间。

3. **插拔式架构的示范**：通过装饰器注册 + 配置文件选择，展示了一种优雅的插件化系统设计范式。

4. **RAG 评估的实践**：自研 RAGAS 评估系统展示了如何系统性地衡量 RAG 系统的质量，而不仅仅是"看起来还行"的主观判断。

---

## 📈 对我能力的提升

### 技术能力

| 能力维度 | 具体提升 |
|----------|---------|
| **RAG 全流程理解** | 从文档加载、文本分块、向量嵌入、混合检索、RRF 融合到 LLM 生成——掌握了 RAG 管线的每个环节及其设计决策背后的权衡 |
| **中文 NLP** | 深入理解了中文分词（jieba + n-gram）、中文 Embedding 模型（BGE）、中文人名检测（正则 + 上下文 + 频率分析） |
| **系统架构设计** | 实践了插件注册表模式、级联配置、中间件管道、单例缓存、优雅降级——这些是构建可维护系统的核心技能 |
| **向量检索** | 理解了 Embedding 的语义空间、余弦相似度检索、BM25 统计算法，以及混合检索中 RRF 融合的优势 |
| **LLM 应用开发** | 掌握了 prompt engineering、消息构建、API 调用重试策略、token 预算管理、fallback 机制 |
| **全栈开发** | Python 后端（Flask）+ 前端（原生 HTML/CSS/JS）的完整应用开发 |
| **评估方法论** | 学习了 RAG 系统的质量标准——忠实度、相关性、精确度、召回率、正确性——并亲手实现了评估管线 |

### 软技能

| 能力维度 | 具体提升 |
|----------|---------|
| **项目规划与执行** | 从"想做一个 RAG 系统"到可运行的完整项目，经历了需求分析、架构设计、增量开发、测试优化的完整周期 |
| **文档能力** | 学会了如何为技术项目撰写结构清晰、面向用户的文档——让不熟悉代码的人也能理解项目价值 |
| **debug 能力** | 调试过 HuggingFace 国内下载超时、ChromaDB 持久化路径问题、BM25 分词匹配失败、LLM API 调用超时……debug 是工程师的日常 |
| **产品思维** | 从"技术能做什么"转向"用户需要什么"——一键启动、前端状态轮询、错误友好提示，都是从用户角度出发的设计决策 |
| **自我反思** | 这个项目本身就是日记管理工具，而日记是反思的载体。做这个项目的过程中，我不断回顾自己的日记内容，也反思了自己的学习方式和工作习惯 |

### 认知升级

1. **"入门容易，精通难"**：AI 时代，借助 LLM 可以快速入门任何技术。但真正深入理解——知道为什么选 BGE 而不是 text2vec，知道 RRF 的 k 值如何影响融合结果，知道 chunk_size 对检索质量的影响——这些需要亲自动手、反复试错。

2. **"从底层学起，借助 AI 加速"**：日记中写到的这个观点在项目中得到了验证。我没有用 LangChain 的 `RecursiveCharacterTextSplitter`，而是自己实现了递归分块器——这让我真正理解了分块策略的本质。

3. **"主动搜索胜过算法投喂"**：日记中反复提到要杜绝推荐算法的被动内容消费。做这个项目就是"主动搜索"的最佳实践——我带着问题去查文档、看论文、写代码，而不是刷教程视频。

4. **"多做、多说、多表达"**：这也是日记中的反思。把这个项目写出来、展示出来，就是一次表达练习。好的技术作品不应该是躺在 GitHub 上的代码，而应该是能被他人理解和使用的产品。

---

## 📁 项目结构

```
rag-kb/
├── launch.py                   # 一键启动器（自动安装依赖）
├── 启动.bat                    # Windows 双击入口
├── config.yaml                 # 用户配置（覆盖内置默认值）
├── requirements.txt            # Python 依赖
├── .env.example                # 环境变量模板
├── CLAUDE.md                   # AI 编码助手指导文件
├── README.md                   # 项目文档（你正在读的）
│
├── src/
│   ├── core/                   # 核心引擎
│   │   ├── config.py           # 级联配置（默认值 → YAML → 环境变量）
│   │   ├── registry.py         # 插件注册表（装饰器注册 + 按名查找）
│   │   ├── pipeline.py         # 管线编排（Ingest + Query）
│   │   ├── agentic_rag.py      # Agentic RAG（Plan → Retrieve → Synthesize）
│   │   ├── conversation.py     # 对话记忆（查询改写 + 滑动窗口 + 自动摘要）
│   │   ├── ragas_eval.py       # RAGAS 5 维评估（无 LangChain 依赖）
│   │   └── document.py         # Document / Chunk 数据模型
│   │
│   ├── loaders/                # 文档加载器
│   │   ├── directory_loader.py # 遍历目录加载
│   │   ├── text_loader.py      # 纯文本加载
│   │   └── pdf_loader.py       # PDF 加载
│   │
│   ├── chunkers/               # 文本分块器
│   │   ├── recursive_chunker.py # 递归字符分割（段落→句子→字符）
│   │   └── markdown_chunker.py  # Markdown 结构感知分块
│   │
│   ├── embeddings/             # 嵌入模型
│   │   └── bge_embedder.py     # BGE-small-zh-v1.5（三梯队加载 + 离线 fallback）
│   │
│   ├── stores/                 # 向量存储
│   │   └── chroma_store.py     # ChromaDB 持久化存储
│   │
│   ├── retrievers/             # 检索器
│   │   ├── simple_retriever.py # 纯向量检索
│   │   └── hybrid_retriever.py # 混合检索（BM25 + Vector + RRF）
│   │
│   ├── generators/             # 生成器
│   │   └── deepseek_generator.py # DeepSeek API（OpenAI 兼容，带重试与 fallback）
│   │
│   ├── middleware/             # 中间件
│   │   ├── pii_anonymizer.py   # 人名匿名化（正则检测 + 假名替换）
│   │   ├── smart_anonymizer.py # 智能匿名器（4 层检测策略）
│   │   ├── name_scanner.py     # 人名扫描工具
│   │   └── text_cleaner.py     # 文本清理（零宽字符、控制字符、空白规范化）
│   │
│   ├── cli/                    # 命令行界面
│   │   └── main.py             # CLI 入口（Rich TUI）
│   │
│   └── web/                    # Web 界面
│       ├── flask_server.py     # Flask REST API 服务器
│       └── static/
│           ├── index.html      # 前端页面
│           ├── app.js          # 前端逻辑
│           └── style.css       # 样式
│
└── data/
    ├── documents/              # 文档源文件（42 篇中文日记）
    ├── vectors/                # ChromaDB 向量数据（自动生成，gitignore）
    └── sessions/               # 对话历史（自动生成，gitignore）
```

---

## 🔧 扩展开发

得益于插件架构，添加新组件非常简单：

```python
from src.retrievers.base import BaseRetriever
from src.core.registry import Registry

@Registry.register_retriever("my_awesome_retriever")
class MyRetriever(BaseRetriever):
    def retrieve(self, query_vector, top_k=5, query_text=""):
        # 你的检索逻辑
        return chunks
```

然后在 `config.yaml` 中引用：

```yaml
pipeline:
  query:
    retriever: "my_awesome_retriever"
```

别忘了在 `src/cli/main.py` 和 `src/web/flask_server.py` 中 import 你的模块（触发装饰器注册）。

---

## ⚠️ 注意事项

- **首次启动较慢**：BGE 模型首次下载/验证约需 25-40 秒。sentence-transformers 会对 HuggingFace 仓库发起约 20 次 HEAD 请求以验证缓存文件。这是正常行为，后续启动仅需约 3 秒
- **BM25 索引在内存中**：摄入新文档后需调用 `rebuild_from_store()` 重建 BM25 索引。Web 服务器在初始化时自动执行此操作
- **API Key 安全**：`.env` 文件已列入 `.gitignore`，切勿提交到 Git。生成器会扫描当前目录和项目根目录来寻找 `.env`
- **端口冲突**：如果 7860 端口被占用（如旧 Gradio 服务），请先终止占用的进程
- **国内网络**：务必设置 `HF_ENDPOINT=https://hf-mirror.com`，否则 HuggingFace 模型下载会失败

---

## 📄 开源协议

MIT License

---

*"人所做的事情、所说的话、所写的字，构成了一个人存在的痕迹。有了这个系统，这些痕迹不再随时间消逝——它们可以被检索、被回顾、被反思，成为你认识自己的一面镜子。"*

—— 2024 年夏天，项目竣工之际
