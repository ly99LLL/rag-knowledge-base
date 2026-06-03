# RAG Knowledge Base

个人知识库 RAG 系统 — 把你的笔记变成可对话的知识助手。

## 特性

- **混合检索** — BM25 关键词 + BGE 向量语义，RRF 融合
- **Agentic RAG** — Plan → Retrieve → Reflect → Verify → Synthesize 自迭代
- **多轮对话** — 上下文记忆、查询改写、自动摘要
- **RAGAS 评估** — Faithfulness / Relevancy / Precision / Recall / Correctness
- **隐私保护** — 4 层中文姓名自动检测与匿名化
- **插件架构** — Loader / Chunker / Embedder / Store / Retriever / Generator 全部可插拔

## 快速开始

```bash
# 双击 启动.bat 即可（Windows）
# 或命令行：
python launch.py
```

首次运行会自动：
1. 检查并安装依赖
2. 下载 BGE 嵌入模型（约 100MB，通过国内镜像）
3. 构建 BM25 索引
4. 打开浏览器 → http://localhost:7860

## 配置

编辑 `.env` 设置 API Key：

```
DEEPSEEK_API_KEY=your-key
HF_ENDPOINT=https://hf-mirror.com
```

编辑 `config.yaml` 调整检索参数、模型选择等。

## 项目结构

```
rag-kb/
├── launch.py              # 一键启动
├── 启动.bat               # Windows 双击入口
├── config.yaml            # 全局配置
├── requirements.txt       # 依赖列表
├── .env                   # API Key（不提交到 Git）
│
├── src/
│   ├── core/              # 核心引擎
│   │   ├── config.py      # 配置加载
│   │   ├── document.py    # 数据模型
│   │   ├── registry.py    # 插件注册中心
│   │   ├── pipeline.py    # 标准 RAG 管线
│   │   ├── agentic_rag.py # Agentic 自迭代引擎
│   │   ├── conversation.py# 对话记忆管理
│   │   └── ragas_eval.py  # RAGAS 评估
│   │
│   ├── loaders/           # 文档加载器
│   ├── chunkers/          # 文档切分
│   ├── embeddings/        # 嵌入模型
│   ├── stores/            # 向量存储
│   ├── retrievers/        # 检索策略（simple / hybrid）
│   ├── generators/        # LLM 生成
│   ├── middleware/         # 中间件（匿名化 / 清洗）
│   ├── cli/               # 命令行入口
│   └── web/               # Web 界面
│
└── data/
    ├── documents/          # 你的笔记文件
    ├── vectors/            # ChromaDB 持久化（自动生成）
    └── sessions/           # 对话记录（自动生成）
```

## CLI 命令

```bash
python -m src.cli.main ingest          # 导入文档
python -m src.cli.main query "问题"    # 单次问答
python -m src.cli.main interactive     # 交互模式
python -m src.cli.main list            # 列出插件
python -m src.cli.main stats           # 系统状态
```

## 添加新组件

在对应目录创建文件，用装饰器注册即可：

```python
from src.core.registry import Registry

@Registry.register_retriever("my_retriever")
class MyRetriever(BaseRetriever):
    ...
```

然后在 `config.yaml` 中配置使用。
