# RAG Knowledge Base

本地向量知识库，基于个人笔记构建的智能问答系统。支持中文语义检索、自动人名去敏。

## 架构

```
问题 → Embedding(BGE 512维) → 向量检索(Cosine, K=10)
                                    ↓
                              Re-rank(关键词重叠度)
                                    ↓
                              取 Top 3 片段
                                    ↓
                         问题 + 3片段 → DeepSeek → 答案
```

两阶段使用不同的计算逻辑：阶段1用余弦相似度（向量空间），阶段2用关键词重叠度（语义空间）。

## 技术栈

| 组件 | 选型 | 说明 |
|------|------|------|
| 嵌入模型 | BAAI/bge-small-zh-v1.5 | 本地运行，512维，中文优化 |
| 向量库 | ChromaDB | 本地持久化，零配置 |
| 大模型 | DeepSeek Chat API | 中文能力强 |
| 分块策略 | 递归字符分割 | chunk_size=600, overlap=80 |

## 快速开始

```bash
# 1. 安装依赖（需要 Python 3.10+）
pip install -r requirements.txt

# 2. 设置 API Key
set DEEPSEEK_API_KEY=sk-your-key

# 3. 放入笔记到 data/documents/，然后索引
run_py311.bat ingest

# 4. 提问
run_py311.bat query "你的问题"
run_py311.bat interactive   # 交互模式
```

## 最优参数（192次评估确定）

```
K (首次检索):     10 个片段
Re-rank 策略:     keyword (关键词重叠度)
Top-N (发给LLM):  3 个片段
准确率:           77.8%
```

评估详情见 `data/eval_results.json`。

## 配置

编辑 `config.yaml` 切换组件：

```yaml
pipeline:
  ingest:
    chunker: "recursive"     # recursive | markdown
    embedder: "bge"
    store: "chroma"
  query:
    generator: "deepseek"    # 可换 openai / claude
```

## 添加插件

实现 base class 并加一行装饰器：

```python
from src.embeddings.base import BaseEmbedder
from src.core.registry import Registry

@Registry.register_embedder("my_model")
class MyEmbedder(BaseEmbedder):
    def embed(self, texts): ...
    def embed_query(self, query): ...
```

然后在 `config.yaml` 里 `embedder: "my_model"` 即可。

## 项目结构

```
├── run.py                 # 主入口
├── run_py311.bat          # Windows 快捷启动
├── run_eval.py            # 评估脚本
├── config.yaml            # 配置文件
├── src/
│   ├── core/
│   │   ├── config.py          # YAML 配置加载
│   │   ├── registry.py        # 插件注册中心
│   │   ├── pipeline.py        # 索引管道
│   │   ├── optimized_rag.py   # 2阶段查询管道
│   │   └── rag_evaluator.py   # 评估框架
│   ├── embeddings/            # 嵌入模型（可插拔）
│   ├── stores/                # 向量库（可插拔）
│   ├── generators/            # LLM 后端（可插拔）
│   ├── chunkers/              # 分块策略（可插拔）
│   ├── loaders/               # 文档加载（可插拔）
│   └── middleware/             # 中间件（去敏/清洗）
├── data/
│   ├── documents/             # 笔记存放处
│   ├── vectors/               # ChromaDB 持久化
│   └── eval_results.json      # 评估结果
└── requirements.txt
```
