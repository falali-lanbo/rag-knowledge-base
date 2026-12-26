# RAG 知识库系统设计文档

> 版本：v0.2（当前实现口径）。本文件是系统设计与口径的唯一来源。

## 0. 一句话与策略

把学术论文 PDF 与个人笔记一起导入，用自然语言提问，返回带原文出处（文件名 + 页码 + 切片 ID）的答案。

整体策略：**架构留白、业务极简**。跑通“导入 → 检索 → 生成 → 溯源”的完整闭环，同时把元数据、检索接口与评估指标按可扩展标准预留。

## 1. 关键口径决议

| # | 事项 | 当前口径 | 备注 |
|---|---|---|---|
| 1 | Embedding 来源 | 生成用 DeepSeek，向量化用阿里云百炼 `text-embedding-v3`（1024 维），两者拆开 | DeepSeek 官方 API 只有对话模型，不提供 Embedding 接口 |
| 2 | 笔记格式 | 论文库只收 PDF；笔记库只收 TXT / Markdown；Word（`.docx`/`.doc`）暂不支持 | 接入层与前端上传同步做后缀校验并给出提示 |
| 3 | 融合策略 | 只做固定融合对比（纯向量 / BM25+向量 / +Rerank）；动态权重融合暂不实现 | G2 采用固定权重 RRF（向量 0.9 / BM25 0.1），`weight` 参数位保留给后续动态权重 |
| 4 | 查询改写 | 检索前用 DeepSeek 生成补充关键词，与原问题拼成检索查询（`原问题 + 关键词`），改写失败时回退原问题 | 三组共用同一查询，保证对比公平；提示词在 `query.py`，不改变题库与标准答案 |

### 1.1 Embedding 来源

- **生成（LLM）**：DeepSeek 对话模型，默认 `deepseek-chat`，`DEEPSEEK_BASE_URL=https://api.deepseek.com`，密钥 `DEEPSEEK_API_KEY`。
- **向量化（Embedding）**：阿里云百炼（DashScope）OpenAI 兼容模式，默认模型 `text-embedding-v3`，维度 1024，密钥 `DASHSCOPE_API_KEY`。
- 封装：统一在 `embedding.py` 提供 `embed_texts(texts: list[str]) -> list[list[float]]`，模型名/地址/维度只从环境变量读取，`ingest.py` 与 `query.py` 共用同一函数。
- **换 Embedding 模型必须清库重建索引并重跑评测，不可新旧向量混存**。

### 1.2 笔记格式

- 论文库（`doc_type=paper`）：仅 `.pdf`。
- 笔记库（`doc_type=note`）：仅 `.txt`、`.md`、`.markdown`。
- `.docx` / `.doc`、图片、扫描版 PDF 不在当前范围；接入层遇到不支持的后缀返回明确错误，前端给出可读提示。
- 接入层按后缀注册 parser（`pdf / txt / md` 三个分支），不要将格式判断散落在界面或入库逻辑里。

### 1.3 检索与融合策略

1. G1 纯向量检索 Top5（`VectorRetriever`）
2. G2 BM25 + 向量混合 Top5（`HybridRetriever`，固定权重 RRF：`score(d) = 0.9/(k + rank_vec(d)) + 0.1/(k + rank_bm25(d))`，`k=60`；向量与 BM25 两路各取 Top50 候选后合并计算）
3. G3 在 G2 排序结果上取 Top20 候选加 Rerank 精排，取 Top5 送入生成（`RerankRetriever`，精排模型为阿里云百炼 `gte-rerank-v2`）

`HybridRetriever` 的 `weight` 参数表示向量路固定权重（默认 `0.9`，BM25 路为 `1 - weight`）；按查询或 `doc_type` 自适应调整权重的动态权重暂不实现，该参数位保留为后续接入点。BM25 与 Rerank 只在 `query.py` 的 `HybridRetriever` / `RerankRetriever` 内实现，界面与生成层不感知具体检索算法。

查询扩展（`query.py` 的 `build_search_query`）：对用户问题调用 DeepSeek 生成中英文补充关键词（如 Q02 补充 faithfulness / answer relevance / context relevance），与**原问题**拼接后交给 `Retriever.retrieve`，避免只用改写结果造成语义漂移；改写调用失败时回退原问题继续检索。三组检索共用同一 `search_query`，评测记录在 `eval/results.json` 的 `search_query` 字段，评测配置记录 `query_rewrite` 开关说明。

## 2. 技术栈

| 环节 | 选型 | 说明 |
|---|---|---|
| 语言 | Python 3.10+ | — |
| 前端 | Streamlit | 侧边栏“论文库上传 / 笔记库上传”两个入口 + 检索设置（检索方式 G1/G2/G3 默认 G3、查询改写开关）+ 主区聊天框（流式回答、引用卡片） |
| 编排 | LangChain | 文档加载、切分、检索器装配的胶水 |
| 向量库 | ChromaDB（`PersistentClient`，本地目录持久化） | 数据目录 `data/chroma/`，零运维 |
| 生成 | DeepSeek `deepseek-chat` | 云端 API |
| Embedding | 阿里云百炼 `text-embedding-v3`（1024 维） | OpenAI 兼容模式 |
| 关键词检索 | BM25（轻量本地实现） | 评测对比引入 |
| Rerank | 阿里云百炼 `gte-rerank-v2`（DashScope text-rerank HTTP 接口，复用 `DASHSCOPE_API_KEY`） | `gte-rerank` 返回 403，`gte-rerank-v2` 可用；不引入新依赖 |
| 元数据存储 | ChromaDB metadata + 本地 JSON（题库、评测结果） | 不接云端数据库 |
| 密钥管理 | python-dotenv 读取 `.env` | `.env` 不入库，提交 `.env.example` |

## 3. 范围

| 已实现 | 暂不做 | 可扩展方向 |
|---|---|---|
| 论文 PDF + 笔记导入 → 切块入库 → 检索 → 带引用回答 | 账号体系、复杂权限、多用户 | 动态权重融合检索 |
| 元数据 `chunk_id / doc_type / source_name / page_num` | 本地部署模型、追求极致准确率 | 语义/父子切分、复杂版面解析、表格转 Markdown |
| 引用溯源、资料不足时拒答 | 云端数据库、分布式向量库 | RAGAS 三维评估、Agentic RAG |

## 4. 目录结构

```text
.
├─ README.md
├─ docs/
│  ├─ design.md            # 本文件
│  ├─ thesis-draft.md      # 论文初稿
│  ├─ images/architecture-dataflow.png
│  └─ screenshots/         # 端到端截图
├─ data/
│  ├─ raw/papers/          # 论文 PDF（不提交）
│  ├─ raw/notes/           # 笔记 TXT / MD（不提交）
│  └─ chroma/              # ChromaDB 持久化目录（不提交）
├─ embedding.py            # 百炼 Embedding 封装
├─ ingest.py               # 离线建库：解析 → 切块 → 向量化 → 入库
├─ query.py                # 检索与问答 + Retriever 接口
├─ app.py                  # Streamlit 界面
├─ eval.py                 # 评测脚本
├─ eval/
│  ├─ questions.json       # 20 题题库
│  ├─ results.json         # 逐题结果
│  └─ report.md            # 对比评测报告
├─ requirements.txt
├─ .env.example
└─ .gitignore
```

## 5. 数据与元数据 Schema

| 字段 | 类型 | 说明 |
|---|---|---|
| `chunk_id` | str | 切片唯一 ID，格式 `{doc_type}:{source_stem}:{page}:{idx}`（`source_stem` 为不含后缀的文件名），如 `paper:1706.03762:3:2`；笔记 `page` 固定为 `0`；索引与答案引用共用同一个 ID |
| `doc_type` | str | `paper` 或 `note` |
| `source_name` | str | 原始文件名（含后缀） |
| `page_num` | int | 论文：从 1 开始的页码；笔记：`0` |
| `text` | str | 切片原文（存入 ChromaDB 的 `documents` 字段） |

切分规则：`chunk_size=500` 字符、`overlap=50`。论文按页提取文本后在该页内切块，`page_num` 为该页页码；笔记整篇按同一规则切分，`page_num=0`。`idx` 为该文档内的切片序号（从 0 开始）。

## 6. 四层架构与留口

| 层 | 当前实现 | 扩展口 |
|---|---|---|
| ① 数据接入层 | `ingest.load_document(path)`：PDF 逐页取文本；TXT/MD 取全文；`validate_suffix` 按口径校验后缀 | 新增格式只加 parser 分支（Word、表格、复杂版面） |
| ② 索引构建层 | 固定长度切分 + 元数据 + 百炼 Embedding → ChromaDB | 语义/父子切分、表格转 Markdown |
| ③ 检索召回层 | G1 纯向量 / G2 BM25+向量加权 RRF / G3 精排，界面与 CLI 默认 G3，统一走 `Retriever` 接口 | 动态权重融合 |
| ④ 生成回答层 | 查询扩展（DeepSeek 关键词）+ 只依据资料作答、资料不足拒答、末尾标 `[chunk_id]` 引用、流式生成 | 意图路由、工具调用兜底、RAGAS 评估 |

### 6.1 Retriever 接口（唯一检索入口）

```python
# 草图：具体实现放在 query.py
from dataclasses import dataclass
from typing import Protocol

@dataclass
class Chunk:
    chunk_id: str
    doc_type: str
    source_name: str
    page_num: int
    text: str
    score: float

class Retriever(Protocol):
    def retrieve(self, query: str, top_k: int = 5) -> list[Chunk]: ...

# VectorRetriever（G1）
# HybridRetriever（G2，固定权重 RRF，k=60，weight=0.9）
# RerankRetriever（G3，G2 Top20 经 gte-rerank-v2 精排取 Top5）
```

界面（`app.py`）与生成层只调用 `Retriever.retrieve`，不得直接操作 ChromaDB。

## 7. 核心链路

- 离线：`文档 → 解析 → 切块 → 打元数据 → 百炼 Embedding → ChromaDB`
- 在线：`问题 → 查询扩展（DeepSeek 关键词，失败回退）→ Retriever.retrieve → 拼 Prompt → DeepSeek（流式）→ 引用校验 → 答案 + [chunk_id] 引用`

System Prompt 三条硬约束：

1. 只依据给定资料作答，不使用资料之外的自身知识；
2. 资料不足以回答时，明确回答“根据现有资料无法回答该问题”，并说明缺少什么；
3. 答案末尾按 `[chunk_id]` 标注实际使用的引用切片，不得编造 ID。

前端展示引用时，把 `[chunk_id]` 解析为引用卡片：标题为「文件名 · 第 N 页（论文）/ 笔记文档（笔记）」，附切片摘要与 `chunk_id`，让演示一眼能看懂；同时给出 `source_name` 与 `page_num`。

界面与 CLI 的交互口径（`app.py` / `query.py`）：

- 检索方式可切换 G1 / G2 / G3，**默认 G3**（`build_retriever` 工厂统一构造，界面按选项缓存实例）；
- 查询改写默认开启，界面提供开关、CLI 提供 `--no-rewrite`；
- 回答流式输出：`query.py` 的 `answer_question_stream` 依次产出 `search_query`、`chunks`、`delta`、`result` 事件，Streamlit 与 CLI 逐段展示，结束后再按最终答案与引用校验结果渲染；`--no-stream` 可关闭 CLI 流式；
- 界面展示「检索方式」标注与「检索查询（原问题 + 关键词）」折叠区，引用卡片默认展开。

### 7.1 引用校验与拒答后处理

生成层输出由 `query.py` 的 `_finalize_answer` 做确定性后处理，规则如下：

- 引用只认带 `doc_type` 前缀的 `[chunk_id]`（如 `[paper:...]`、`[note:...]`），避免误伤正文中的普通方括号；
- 只保留本次检索结果中真实存在的 `chunk_id`；非法引用从文本中删除并记入 `invalid_citations`；
- 正文中间的引用统一移出，合法引用按出现顺序去重后追加到答案末尾；
- 拒答判定：仅当回答出现“根据现有资料无法回答”，且**没有任何合法引用**或该标记出现在**首句**（整条回答以拒答开篇）时，才视为拒答——清空引用并删除文本中的所有引用标记；若模型先给出带合法引用的部分回答、仅在末尾用该标记说明缺失细节，则按部分作答保留引用并统一移到末尾（避免 Q03 这类“部分作答”被整条误判为拒答）；
- 非拒答但没有任何合法引用时，不用检索结果兜底，置 `citation_missing=True`，界面提示人工核对依据；
- 界面展示引用时必须同时给出 `source_name` 与 `page_num`（由 `format_citation` 统一格式化）。

## 8. 环境变量（`.env.example`）

| 变量 | 示例值 | 用途 |
|---|---|---|
| `DEEPSEEK_API_KEY` | `sk-xxxx` | DeepSeek 生成（占位，真实值只放 `.env`） |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | OpenAI 兼容地址 |
| `DEEPSEEK_MODEL` | `deepseek-chat` | 生成模型 |
| `DASHSCOPE_API_KEY` | `sk-xxxx` | 阿里云百炼 Embedding（占位） |
| `EMBEDDING_BASE_URL` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | 百炼 OpenAI 兼容地址 |
| `EMBEDDING_MODEL` | `text-embedding-v3` | 向量模型 |
| `EMBEDDING_DIM` | `1024` | 向量维度，换模型须同步改并重建库 |
| `CHROMA_DIR` | `./data/chroma` | ChromaDB 持久化目录 |
| `COLLECTION_NAME` | `rag_kb` | ChromaDB 集合名 |

## 9. 评测设计

- 题库：`eval/questions.json`，20 个问题 = 17 道资料内题（paper 11 + note 6）+ 3 道资料外题；资料外题 `should_refuse=true`、`gold_chunk_ids=[]`、`doc_type=null`。单题字段：

```json
{
  "id": "Q01",
  "question": "……",
  "gold_answer": "标准答案",
  "gold_chunk_ids": ["paper:1706.03762:3:2"],
  "doc_type": "paper",
  "should_refuse": false
}
```

- 三组对比：

| 组 | 检索方式 | 送入生成的片段 |
|---|---|---|
| G1 | `VectorRetriever` 纯向量检索 | Top5 |
| G2 | `HybridRetriever` BM25 + 向量，固定权重 RRF（k=60，向量权重 0.9、BM25 权重 0.1，两路各取 Top50 候选） | Top5 |
| G3 | `RerankRetriever`：G2 排序结果取 Top20 候选，经百炼 `gte-rerank-v2` 精排 | Top5 |

- 查询改写：`eval.py` 默认开启（调用 `answer_question(..., rewrite=True)`），三组共用同一 `search_query`，与界面 / CLI 默认一致；配置记录在 `eval/results.json` 的 `config.query_rewrite`。
- 指标（`eval.py` 计算，逐题明细见 `eval/results.json`）：
  - **Recall@k**：资料内题中，`gold_chunk_ids` 至少有 1 个出现在该组送入生成的列表中的题目比例；k 取该组送入生成的片段数（三组均为 5，报告中注明）。
  - **MRR**：资料内题中首个命中 gold 的倒数排名（第 1 位记 1、第 2 位记 1/2……未命中记 0）的平均值。
  - **拒答正确率**：资料外题中被判定为拒答的比例；**误拒率**：资料内题中被拒答的比例。
  - **答案准确率**：资料内题由 DeepSeek 对照 `gold_answer` 自动判定“正确 / 部分正确 / 错误”，正确率 = 正确题数 / 资料内题数；自动判定保留人工复核位（改 `results.json` 中 `human_verdict` 字段即可）。
  - **引用合法性**：统计不在检索结果中的非法引用次数（应为 0）。
- 输出：`eval/results.json`（配置 + 汇总 + 逐题原始结果）、`eval/report.md`（论文用对比表）。

## 10. 后续扩展方向

1. **检索策略深化**：动态权重融合检索，处理论文书面语与笔记口语的检索差异（`HybridRetriever` 已留 `weight` 参数位）。
2. **复杂文档解析与高级切片**：Word/表格转 Markdown、语义或父子文档切分。
3. **可信度评估体系**：引入 RAGAS 从相关性、忠实度、答案相关性三维量化，并单列失效分析。
4. **向 Agentic RAG 演进**：在现有查询改写基础上引入 HyDE、Multi-Query、意图路由与工具调用兜底。
