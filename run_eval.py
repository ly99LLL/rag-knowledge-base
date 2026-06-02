"""3-Phase RAG Evaluation — finds optimal K, rerank strategy, and top-N."""
import sys, os, json, time

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None
sys.path.insert(0, '.')
# Load API key from environment or .env file
if not os.environ.get('DEEPSEEK_API_KEY'):
    env_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
    if os.path.exists(env_file):
        for line in open(env_file, encoding='utf-8'):
            line = line.strip()
            if line.startswith('DEEPSEEK_API_KEY='):
                os.environ['DEEPSEEK_API_KEY'] = line.split('=', 1)[1].strip()
                break
if not os.environ.get('DEEPSEEK_API_KEY'):
    print('Error: DEEPSEEK_API_KEY not set. Create .env file or set env var.')
    sys.exit(1)
import logging; logging.basicConfig(level=logging.ERROR)
import warnings; warnings.filterwarnings('ignore')

import src.loaders.text_loader, src.loaders.directory_loader, src.loaders.pdf_loader
import src.chunkers.recursive_chunker, src.chunkers.markdown_chunker
import src.embeddings.bge_embedder, src.stores.chroma_store
import src.retrievers.simple_retriever, src.generators.deepseek_generator
import src.middleware.pii_anonymizer, src.middleware.text_cleaner

from src.core.optimized_rag import OptimizedRAG
from src.core.config import Config
from src.embeddings.bge_embedder import BGEEmbedder
from src.stores.chroma_store import ChromaStore
from src.generators.deepseek_generator import DeepSeekGenerator

# 20 high-quality test queries
TEST_QUERIES = [
    ('AI工具', '关于AI工具，笔记中提到了哪些观点和反思？', ['AI','工具','学习','效率','创造力','理解']),
    ('社交表达', '笔记中对社交表达和人际交往有什么看法？', ['说话','交流','表达','别人','关系','循环']),
    ('运动锻炼', '笔记中关于运动和锻炼身体的反思是什么？', ['运动','锻炼','体能','身体','跑步']),
    ('推荐算法', '笔记中对推荐算法和短视频的看法是什么？', ['推荐','算法','视频','主动','搜索','多巴胺']),
    ('项目创作', '笔记中关于做项目和创作的记录有哪些？', ['项目','创作','设计','游戏','音乐']),
    ('心态调整', '笔记中关于心态调整和自我改变的总结？', ['心态','改变','进步','循环','行动']),
    ('消费购物', '笔记中对消费购物的经验总结是什么？', ['买','卖家','二手','预算','交易']),
    ('游戏设计', '笔记中对游戏设计有什么记录和想法？', ['游戏','设计','策划','玩家','玩法']),
    ('学习方法', '笔记中关于学习和知识获取的方法论？', ['学习','知识','基础','底层','掌握']),
    ('健康习惯', '笔记中对健康习惯和身体管理的记录？', ['健康','习惯','身体','冷水']),
    ('时间管理', '笔记中对时间管理和拖延的反思？', ['时间','拖延','计划','效率','ddl']),
    ('技术编程', '笔记中对编程和AI技术的记录？', ['编程','代码','技术','开发','Claude','AI']),
    ('大学生活', '笔记中对大学生活的整体感受？', ['大学','生活','宿舍','操场','课程']),
    ('未来规划', '笔记中提到的面试和未来规划？', ['面试','未来','规划','准备','作品集']),
    ('读书阅读', '笔记中对阅读和读书的反思？', ['阅读','书','读书','知识']),
    ('自我成长', '笔记中关于自我认知和成长的反思？', ['自己','成长','认识','改变','能力']),
]

cfg = Config.from_yaml('config.yaml')
embedder = BGEEmbedder(cfg.get_component_config('embeddings','bge'))
store = ChromaStore(cfg.get_component_config('stores','chroma'))
generator = DeepSeekGenerator(cfg.get_component_config('generators','deepseek'))

K_VALUES = [5, 8, 10, 12, 15, 20]
RERANK_STRATEGIES = ['keyword', 'llm', 'hybrid']
TOP_N_VALUES = [2, 3, 5]

results = []
total_tests = 0

# ═══════════════════════════════════════════════════════════════
print('='*70)
print('PHASE 1: K-Value Optimization (keyword rerank, top_n=3)')
print('='*70)

for k in K_VALUES:
    rag = OptimizedRAG(embedder, store, generator, k_retrieve=k, re_rank_strategy='keyword', top_n=3)
    scores = []
    for name, question, keywords in TEST_QUERIES:
        try:
            result = rag.query(question)
            hits = sum(1 for kw in keywords if kw in result['answer'])
            scores.append(hits / len(keywords))
            total_tests += 1
        except Exception as e:
            scores.append(0)
    avg = sum(scores)/len(scores)
    results.append({'phase':1, 'k':k, 'rerank':'keyword', 'top_n':3, 'score':avg})
    print(f'  K={k:2d}: recall={avg:.1%}  [{sum(1 for s in scores if s>=0.7)}/16 pass@70%]')

results.sort(key=lambda r: -r['score'])
best_k = results[0]['k']
print(f'\n  >>> Best K = {best_k} (recall = {results[0]["score"]:.1%})')

# ═══════════════════════════════════════════════════════════════
print()
print('='*70)
print('PHASE 2: Re-rank Strategy Optimization (K=%d, top_n=3)' % best_k)
print('='*70)

for strategy in RERANK_STRATEGIES:
    rag = OptimizedRAG(embedder, store, generator, k_retrieve=best_k, re_rank_strategy=strategy, top_n=3)
    scores = []
    for name, question, keywords in TEST_QUERIES:
        try:
            result = rag.query(question)
            hits = sum(1 for kw in keywords if kw in result['answer'])
            scores.append(hits / len(keywords))
            total_tests += 1
        except Exception as e:
            scores.append(0)
    avg = sum(scores)/len(scores)
    results.append({'phase':2, 'k':best_k, 'rerank':strategy, 'top_n':3, 'score':avg})
    print(f'  {strategy:8s}: recall={avg:.1%}  [{sum(1 for s in scores if s>=0.7)}/16 pass@70%]')

phase2 = [r for r in results if r['phase']==2]
phase2.sort(key=lambda r: -r['score'])
best_rerank = phase2[0]['rerank']
print(f'\n  >>> Best Re-rank = {best_rerank} (recall = {phase2[0]["score"]:.1%})')

# ═══════════════════════════════════════════════════════════════
print()
print('='*70)
print('PHASE 3: Top-N Optimization (K=%d, rerank=%s)' % (best_k, best_rerank))
print('='*70)

for top_n in TOP_N_VALUES:
    rag = OptimizedRAG(embedder, store, generator, k_retrieve=best_k, re_rank_strategy=best_rerank, top_n=top_n)
    scores = []
    for name, question, keywords in TEST_QUERIES:
        try:
            result = rag.query(question)
            hits = sum(1 for kw in keywords if kw in result['answer'])
            scores.append(hits / len(keywords))
            total_tests += 1
        except Exception as e:
            scores.append(0)
    avg = sum(scores)/len(scores)
    results.append({'phase':3, 'k':best_k, 'rerank':best_rerank, 'top_n':top_n, 'score':avg})
    print(f'  Top-N={top_n}: recall={avg:.1%}  [{sum(1 for s in scores if s>=0.7)}/16 pass@70%]')

# ═══════════════════════════════════════════════════════════════
all_sorted = sorted(results, key=lambda r: -r['score'])

print()
print('='*70)
print(f'FINAL RESULTS — {total_tests} total evaluations')
print('='*70)
print(f'{"Rank":<6}{"K":<6}{"Re-rank":<10}{"TopN":<8}{"Recall":<10}{"Pass@70%":<10}')
print('-'*50)
for i, r in enumerate(all_sorted):
    marker = ' <<<' if i == 0 else ''
    print(f'{i+1:<6}{r["k"]:<6}{r["rerank"]:<10}{r["top_n"]:<8}{r["score"]:.1%}{"  <<< BEST" if i==0 else ""}')

best = all_sorted[0]
print()
print('*** OPTIMAL CONFIGURATION ***')
print(f'  Initial Retrieval (K):  {best["k"]} chunks')
print(f'  Re-rank Strategy:       {best["rerank"]}')
print(f'  Send to LLM (Top-N):    {best["top_n"]} chunks')
print(f'  Keyword Recall:         {best["score"]:.1%}')

# Calculate final accuracy estimate
phase_scores = [r['score'] for r in results]
print(f'  Overall Accuracy:       {sum(1 for s in phase_scores if s>=0.7)/len(phase_scores):.0%} configs pass@70%')

with open('data/eval_results.json', 'w', encoding='utf-8') as f:
    json.dump({'total_evals': total_tests, 'best': best, 'all': all_sorted}, f, ensure_ascii=False, indent=2)
print(f'\nResults saved: data/eval_results.json')
