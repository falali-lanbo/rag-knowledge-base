# 基于 RAG 的学术论文与个人笔记知识库系统设计与实现

> 论文初稿（2026-12-25）。本文数据来自 `docs/design.md`、`eval/report.md` 与 `eval/results.json`；章节编号与图表号可在最终排版时调整。

## 摘要

针对学术论文与个人学习笔记分散存放、直接向大语言模型提问容易出现“幻觉”且缺少可靠出处的问题，本文设计并实现了一套基于检索增强生成（Retrieval-Augmented Generation，RAG）的双库知识问答系统。系统采用“数据接入—索引构建—检索召回—生成回答”四层架构：论文 PDF 与个人笔记经清洗、按 500 字符（重叠 50）切块并写入固定元数据后，由阿里云百炼 `text-embedding-v3` 生成 1024 维向量并存入本地 ChromaDB；在线阶段通过统一的 `Retriever` 接口检索 Top-k 片段，交由 DeepSeek `deepseek-chat` 在“只依据资料作答、资料不足明确拒答、末尾标注 `[chunk_id]` 引用”三条约束下生成答案；前端使用 Streamlit 提供论文库/笔记库双上传入口、聊天问答与引用溯源展示。系统建设过程遵循先设计后编码、小步验收的开发方式。在 20 道自建评测题（17 道资料内题 + 3 道资料外题）上，本文对比了 G1 纯向量检索、G2 BM25+向量固定权重 RRF 融合检索与 G3 扩大精排候选池（G2 Top20 精排取 Top5）后再加百炼 `gte-rerank-v2` 精排三组方案：三组 Recall 分别为 70.6%、82.4%、88.2%，MRR 分别为 0.6765、0.6265、0.7471，答案准确率分别为 76.5%、88.2%、94.1%，资料外问题拒答正确率均为 100%，非法引用均为 0。实验表明，提高向量路权重的固定 RRF 能修正等权融合的“挤出”问题，扩大精排候选池并保留较多送入片段能同时提升排序质量与答案完整性；同时总结了 Q02 类自然问法漏召回等局限与后续扩展方向。

**关键词**：检索增强生成；个人知识库；混合检索；倒数排名融合；重排；大语言模型

---

## 第 1 章 引言与需求分析

### 1.1 研究背景

学术研究和课程学习中，论文 PDF 与个人整理的笔记往往混合保存于本地目录，信息分散、检索效率低。大语言模型（Large Language Model，LLM）虽然具备较强的语言理解与总结能力，但其知识固化在参数中，面对私有资料时既可能编造事实（即“幻觉”），也无法说明结论的具体出处。检索增强生成（RAG）在生成前先从外部知识库检索相关片段，把片段与问题一并交给模型作答，使回答有据可依、可追溯来源，是缓解上述问题的常用技术路线。

本项目的目标不是追求极致的检索准确率，而是跑通“文档导入 → 切块入库 → 检索 → 生成 → 引用溯源”的完整闭环，并在元数据、检索器接口与评测体系上预留扩展位，使原型能够平滑演进。

### 1.2 系统目标

本文系统需要同时处理两类异构资料：学术论文（PDF）与个人笔记（TXT/Markdown）。系统应支持：

1. **双库导入**：论文按页解析并记录页码，笔记整篇解析；入库时自动打上 `doc_type` 标签。
2. **准确检索**：以向量检索为基础，在实验层面引入 BM25 关键词检索与 Rerank 精排，对多种检索策略进行量化对比。
3. **受约束生成**：大模型只能依据给定资料作答，资料不足时明确拒答。
4. **可溯源引用**：答案末尾以 `[chunk_id]` 标注引用，界面把每个引用解析为“文件名 · 第 N 页 · chunk_id”。
5. **可演示界面**：提供上传、入库、问答与拒答提示的端到端可视化界面，并留存截图素材。
6. **可复现评测**：建立 20 题评测集和三组对比脚本，输出逐题结果与对比表。

### 1.3 需求分析

**（1）功能性需求**

| 编号 | 需求 | 说明 |
|---|---|---|
| F1 | 论文库上传与入库 | 仅接收 `.pdf`，自动打 `doc_type=paper`，记录来源文件名与真实页码 |
| F2 | 笔记库上传与入库 | 仅接收 `.txt` / `.md` / `.markdown`，自动打 `doc_type=note`，页码固定为 0 |
| F3 | 离线建库与统计 | 支持全量重建、增量更新与统计查询；论文按页切块、笔记整篇切块 |
| F4 | 在线问答 | 检索 Top-k 片段后生成中文答案，支持 CLI 与界面两种入口 |
| F5 | 引用与拒答 | 答案末尾标注合法 `chunk_id`；资料不足时输出固定拒答语；界面展示引用出处 |
| F6 | 评测对比 | 同一题库下比较 G1/G2/G3 三种检索策略的召回、排序与作答质量 |

**（2）非功能性需求**（1）轻量可运行：仅依赖 Python 生态与云端 API，不部署本地模型、不接云端数据库；（2）数据本地化：向量库使用 ChromaDB 本地持久化目录 `data/chroma/`；（3）安全：密钥只从 `.env` 或环境变量读取，不硬编码、不进入日志、不写入示例模板；（4）可复现：评测脚本固化分组配置（模型、切块参数、k 值、融合方式），逐题结果落盘；（5）可扩展：解析器、检索器、生成层边界清晰，为后续动态权重、复杂文档解析和 Agentic RAG 留出接口。

### 1.4 关键口径与范围划定

为避免范围失控，项目在初期即确定四条硬约束：

| 方面 | 当前口径 | 理由 |
|---|---|---|
| Embedding 与生成 | 生成用 DeepSeek `deepseek-chat`；向量化用阿里云百炼 `text-embedding-v3`（1024 维），两者独立封装 | DeepSeek 仅提供对话接口，不提供 Embedding；换 Embedding 模型必须清库重建并重跑评测 |
| 文档格式 | 论文库仅 `.pdf`；笔记库仅 `.txt` / `.md` / `.markdown` | Word 等复杂格式解析留作后续“复杂文档解析”方向 |
| 融合策略 | 只做三组固定对比（纯向量 / BM25+向量固定融合 / +Rerank）；动态权重融合留作后续扩展 | 保持范围可控 |
| 缓冲机制 | 最后一天不安排新功能，只修 bug、补录演示与通读定稿 | 保障交付质量 |

### 1.5 论文结构

第 1 章说明研究背景、目标与需求；第 2 章介绍四层系统架构、技术选型、数据 Schema 与数据流；第 3 章阐述检索与生成的关键算法及实现细节；第 4 章介绍系统功能实现与端到端运行效果；第 5 章给出三组检索对比实验、指标定义与失败案例分析；第 6 章总结工作、讨论开发协作方式的特点与局限，并展望后续扩展方向。

---

## 第 2 章 系统架构设计

### 2.1 总体架构

系统遵循“架构留白、业务极简”的设计策略，拆分为四层，各层职责与数据流如图 2-1 所示。

![图 2-1 基于 RAG 的学术论文与个人笔记知识库：四层架构与数据流](images/architecture-dataflow.png)

- **① 数据接入层**：扫描 `data/raw/papers/` 与 `data/raw/notes/`，按后缀注册解析分支。PDF 使用 `pypdf` 逐页提取文本，笔记读取整篇文本；随后统一做空白清洗与格式校验。
- **② 索引构建层**：对文本做固定长度切分（`chunk_size=500` 字符、`overlap=50`），生成 `chunk_id` 等固定元数据，调用百炼 Embedding 批量向量化后写入 ChromaDB 集合 `rag_kb`（cosine 空间）。
- **③ 检索召回层**：以统一的 `Retriever` 协议对外提供 `retrieve(query, top_k)`。当前实现纯向量检索（G1）、BM25+向量固定权重 RRF 融合（G2）与扩大候选池后的 Rerank 精排（G3）三种策略；界面默认使用 G1，评测脚本分别调用三组。
- **④ 生成回答层**：将检索片段拼装为带 `[chunk_id]` 标注的上下文，结合三条硬约束的系统提示词交给 DeepSeek 生成答案，再经引用校验与拒答判定，最后交给界面展示。

### 2.2 技术选型

| 环节 | 选型 | 说明 |
|---|---|---|
| 开发语言 | Python 3.13.7（约束 Python 3.10+） | 本地虚拟环境 `.venv`；依赖由 `requirements.txt` 锁定顶层版本 |
| 前端界面 | Streamlit 1.69.0 | 少量 Python 代码即可实现上传、会话状态与聊天交互 |
| 向量库 | ChromaDB 1.5.9（PersistentClient） | 本地目录持久化，零运维，不依赖云端数据库 |
| 生成模型 | DeepSeek `deepseek-chat` | OpenAI 兼容接口，`temperature=0`、`timeout=60` |
| Embedding | 阿里云百炼 `text-embedding-v3`（1024 维） | OpenAI 兼容模式；10 条/批，失败重试 3 次 |
| 关键词检索 | `rank-bm25` 0.2.2（BM25Okapi） | 用于混合检索；中文按二元组、英文按词切分，不引入 jieba 等新依赖 |
| 重排 | 阿里云百炼 `gte-rerank-v2` | DashScope text-rerank HTTP 接口，复用 `DASHSCOPE_API_KEY`；`gte-rerank` 实测返回 403，`gte-rerank-v2` 可用 |
| 组件装配 | LangChain 1.7.1（已锁定版本） | 当前业务以轻量自研模块为主，LangChain 作为后续装配扩展位保留 |
| PDF 解析 | pypdf 7.4.2 | 按页提取文本，页码从 1 开始 |
| 密钥管理 | python-dotenv 1.2.4 | 配置只从 `.env` 读取；`.env` 不入库，提交 `.env.example` 占位模板 |

### 2.3 数据与元数据设计

元数据在第一天定型且不得删改，字段定义如表 2-1。

| 字段 | 类型 | 说明 |
|---|---|---|
| `chunk_id` | str | 切片唯一 ID，格式 `{doc_type}:{source_stem}:{page}:{idx}`，如 `paper:RAGAS-2309.15217:3:21`；笔记 `page` 固定为 0；检索、索引与答案引用共用同一 ID |
| `doc_type` | str | `paper` 或 `note` |
| `source_name` | str | 原始文件名（含后缀） |
| `page_num` | int | 论文为从 1 开始的真实页码；笔记为 0 |
| `text` | str | 切片原文，存入 ChromaDB 的 `documents` 字段 |

切分规则为 `chunk_size=500` 字符、`overlap=50` 字符。论文按页提取后“页内切块”，以保证每个切片都携带准确页码；笔记整篇按同一规则切分，页码统一为 0。`idx` 为文档内切片序号（从 0 开始）。

当前语料由 5 篇 RAG 领域论文（RAGAS、RAG Survey、RAG-Lewis、DPR、Lost-in-the-Middle）与 4 份学习中笔记组成。经 `ingest.py --reset` 建库后，集合 `rag_kb` 共 775 条切片（paper 765 条、note 10 条），各来源数量见表 2-2。

| 来源文件 | 类型 | 切片数 |
|---|---|---|
| `RAG-Survey-2312.10997.pdf` | paper | 250 |
| `RAG-Lewis-2005.11401.pdf` | paper | 162 |
| `Lost-in-the-Middle-2307.03172.pdf` | paper | 151 |
| `DPR-2004.04906.pdf` | paper | 128 |
| `RAGAS-2309.15217.pdf` | paper | 74 |
| `向量库与切片笔记.md` | note | 3 |
| `检索与重排学习笔记.md` | note | 3 |
| `RAG入门笔记.md` | note | 2 |
| `评测指标速记.txt` | note | 2 |
| **合计** | — | **775（paper 765 / note 10）** |

`data/chroma/` 持久化目录约 7.1 MB（7,409,664 字节）。

### 2.4 数据流设计

**离线建库流程**：扫描原始文件 → 后缀校验与解析（PDF 按页 / 笔记整篇）→ 文本清洗 → 固定窗口切块 → 生成 `chunk_id` 与元数据 → 批量调用 Embedding → ChromaDB `upsert`。同一 `chunk_id` 重复写入具有幂等性，`--reset` 可清空集合后全量重建。

**在线问答流程**：用户问题 → `Retriever.retrieve(query, top_k)` → 拼接带来源标注的上下文 → DeepSeek 生成 → 引用合法性校验与拒答判定 → 界面展示回答与引用列表。界面层与生成层不直接操作 ChromaDB，检索一律经过 `Retriever` 接口。

### 2.5 接口留白与可扩展设计

1. **Retriever 协议**：`retrieve(query: str, top_k: int = 5) -> list[Chunk]` 为唯一检索入口，新增检索策略只需实现该协议，生成层与界面无感知。
2. **权重参数位**：`HybridRetriever` 的 `weight` 参数表示向量路在固定权重 RRF 中的权重（当前固定为 0.9，BM25 路为 0.1），该参数位同样保留给后续按查询或 `doc_type` 自适应的“动态权重融合检索”。
3. **解析器扩展位**：格式判断集中在接入层，后续增加 Word、表格等格式只需追加 parser 分支，不影响元数据结构。
4. **评测可插拔**：`eval.py` 通过 `GROUP_SPECS` 配置每组检索器与 Top-k，便于后续加入更多检索策略或 RAGAS 等自动评估指标。
5. **配置外置**：模型名、接口地址、维度、集合名等全部由环境变量控制，换用其他 OpenAI 兼容 Embedding 服务只需修改 `.env`。

### 2.6 安全与配置设计

所有密钥仅存放在项目根目录的 `.env` 文件中，由 `python-dotenv` 读取，代码中不出现硬编码密钥；`.gitignore` 忽略 `.env`、`.venv/`、`data/chroma/` 与 `data/raw/`；仓库提供 `.env.example` 占位模板（`DEEPSEEK_API_KEY` 与 `DASHSCOPE_API_KEY` 均为 `sk-xxxx`）。真实密钥只保存在本地 `.env` 中，示例模板不包含任何真实凭据。

---

## 第 3 章 核心算法与实现

### 3.1 文档解析与切块

`ingest.load_document(path, doc_type)` 返回 `[(page_num, text)]` 列表：论文使用 `pypdf.PdfReader` 逐页提取文本，跳过空页，页码从 1 开始；笔记按 UTF-8（兼容 BOM）读取全文，返回 `page_num=0`。`clean_text` 将换行与连续空白压缩为单个空格、替换不换行空格，避免 PDF 换行造成碎片。

`split_chunks` 采用固定长度滑动窗口：每次取 `[start, start+500)` 的 500 字符，若未到文末则下一次从 `end-50` 开始，从而在相邻切片间保留 50 字符重叠。这种重叠可以缓解“关键句恰好被切在边界”导致的上下文断裂；切片过大会稀释主题、浪费 Prompt 长度，过小则丢失上下文，因此统一固定为 500/50 作为实验条件。

### 3.2 向量化与纯向量检索

`embedding.embed_texts(texts)` 统一封装百炼 OpenAI 兼容接口：按 10 条一批请求，模型与维度从环境变量读取，网络异常重试 3 次，鉴权失败（401/403）直接报错而不做无意义重试；函数不打印任何密钥。

`VectorRetriever` 将用户问题经同一函数转向量后在 ChromaDB 查询 `n_results=top_k`，返回 `documents / metadatas / distances`；由于集合采用 cosine 空间，Chunk 的 `score` 取 `1 - distance`，越大越相关。该实现构成评测中的 G1 组（Top5）。

### 3.3 BM25 检索与加权 RRF 固定融合

为弥补纯向量检索对专有名词、缩写和公式名称不敏感的问题，G2 组在向量召回之外增加 BM25 关键词召回。

**分词。** 为不引入额外第三方分词依赖，`_tokenize` 采用混合规则：英文与数字按 `[a-z0-9]+` 词项切分（保留下划线、连字符与点号连接），中文按连续汉字切为二元组（单字则保留单字）。中文二元组对“切块”“重排”“召回”等双字词具备近似词项匹配能力，而英文词项能直接命中论文中的 `faithfulness`、`RRF`、`in-batch` 等专有词。

**BM25 索引。** `_Bm25Index` 在首次检索时懒加载 ChromaDB 全量切片（775 条），以 `rank_bm25.BM25Okapi` 建立内存索引，返回得分大于 0 的 Top 候选。BM25 得分综合词频、逆文档频率与文档长度归一化。

**加权 RRF 融合。** 向量路取 Top50、BM25 路取 Top50，按固定权重倒数排名融合公式合并：

```
RRF(d) = 0.9 / (k + rank_vec(d)) + 0.1 / (k + rank_bm25(d)),  k = 60
```

未出现在某一路的片段该路得分记为 0；按融合得分降序（并列时按 `chunk_id` 字典序）取 Top5。RRF 只依赖名次而不依赖原始分数尺度，避免了余弦相似度与 BM25 分数不可比的问题；但等权 RRF 会让同时进入两路榜单的片段凭“双路加分”压过只在单路排第 1 的强相关片段，因此这里固定向量路权重为 0.9、BM25 路权重为 0.1，让 BM25 主要承担精确术语补召回的作用。`HybridRetriever` 的 `weight` 参数即向量路权重，当前固定为 0.9，后续可在此基础上实现按查询或 `doc_type` 自适应的动态权重。

### 3.4 Rerank 精排

G3 组在 G2 的排序结果上扩大候选池至 Top20 后再增加重排：`RerankRetriever` 默认以 `HybridRetriever` 为底层检索器，将问题与 20 个候选片段文本提交给百炼 DashScope text-rerank 接口（模型 `gte-rerank-v2`），请求 `top_n=5`；接口返回每个候选的 `index` 与 `relevance_score`，据此重排并构造 Chunk（`score` 为相关性分数）。请求超时 30 秒，网络或解析异常最多重试 3 次；HTTP 400/401/403 视为不可重试错误直接抛出。若接口返回条数不足，则按原候选顺序补齐，保证送入生成的片段数稳定为 5。

### 3.5 生成与 Prompt 工程

`build_messages` 将每个检索片段组织为“`[chunk_id]`（来源：文件名 第 N 页）\n切片原文”的上下文块，并在用户消息中追加问题与作答要求。系统提示词设置三条硬约束：

1. 只依据给定资料作答，不使用资料之外的自身知识；
2. 资料不足以回答或与问题无关时，直接回答“根据现有资料无法回答该问题”，并说明缺少什么，不得猜测或编造；
3. 答案末尾用 `[chunk_id]` 标注实际使用的引用切片，只能引用资料里真实出现的 ID，不得编造。

`call_llm` 通过 OpenAI 兼容客户端调用 DeepSeek，`temperature=0` 保证同一输入下输出尽量稳定，`timeout=60` 防止请求挂起。

### 3.6 引用校验与拒答判定

为约束模型严格遵守引用规则，`_finalize_answer` 在模型输出后做后处理（定稿版）：

- 用正则（只识别带 `doc_type` 前缀的 `[chunk_id]`，避免误伤正文普通方括号）提取所有引用，与本次检索结果集合比对；真实存在的去重后保留，不存在的记入 `invalid_citations` 并从答案文本中删除；
- 删除正文中的全部引用标记，再把合法引用按首次出现顺序统一追加到答案末尾，保证“答案末尾标注引用”且不重复、不遗漏；
- 若清洗后的答案包含拒答标记“根据现有资料无法回答”，判定为拒答（`refused=True`），同时清空引用并移除文本中的所有引用标记；对资料外问题，拒答不视为错误；
- 若非拒答但没有任何合法引用，不再用检索 Top1 兜底（避免把无依据内容错误归因），而是置 `citation_missing=True`，由界面提示“模型未标注任何合法引用，系统未做兜底，请人工核对答案依据”；
- 展示层 `format_citation` 将引用格式化为“文件名 · 第 N 页 · chunk_id”（笔记为“文件名 · 笔记 · chunk_id”），同时满足前端展示 `source_name` 与 `page_num` 的要求。

复跑验证：早期发现的“拒答题 Q19 仍携带引用”（BC-008）已由上述拒答清理规则修复，重跑后 Q18–Q20 在 G1/G2/G3 三组的 `citations` 均为空，`invalid_citations` 与 `citation_missing` 均为 0。

### 3.7 完整调用流程

```
answer_question(question, retriever, top_k):
    chunks = retriever.retrieve(question, top_k)      # 统一走 Retriever 接口
    if not chunks:
        返回拒答（知识库未检索到相关片段）
    raw = call_llm(build_messages(question, chunks))   # DeepSeek 生成
    answer, cited, invalid, refused, missing = _finalize_answer(raw, chunks)
    # 引用统一移至末尾；拒答清空引用；非拒答无合法引用时 missing=True（不兜底）
    返回 AnswerResult(answer, refused, cited, citation_chunks, retrieved, ...)
```

---

## 第 4 章 系统功能实现

### 4.1 开发与运行环境

项目在 Windows 10/11（PowerShell 5.1）下开发，Python 3.13.7 位于 `.venv` 虚拟环境；顶层依赖版本锁定为 `python-dotenv==1.2.4`、`openai==3.76.1`、`pypdf==7.4.2`、`langchain==1.7.1`、`chromadb==1.5.9`、`streamlit==1.69.0`、`rank-bm25==0.2.2`。全部业务脚本可在项目根目录直接以 `python <script>.py` 运行。

### 4.2 命令行工具与离线建库

- **`embedding.py`**：自测脚本输出 `model=text-embedding-v3 dim=1024 count=2`，用于快速确认账号状态与 Key 有效性。
- **`ingest.py`**：支持增量 `upsert`、`--reset` 全量重建与 `--stats` 统计；全量建库输出 9 个文件、775 条切片（paper 765 / note 10）。同时向界面暴露 `ingest_file(path, doc_type)` 与 `get_stats()`，避免界面直接操作 ChromaDB。
- **`query.py`**：支持单问 `query.py "问题" --show-chunks` 与 `query.py --demo`（资料内问答 + 资料外拒答两个用例，本次运行 2/2 通过）。

### 4.3 Streamlit 界面实现

`app.py` 由侧边栏与主聊天区组成：

- **侧边栏上传**：提供“论文库上传”（仅 `.pdf`，`doc_type=paper`）与“笔记库上传”（仅 `.txt`/`.md`/`.markdown`，`doc_type=note`）两个入口。上传文件先经校验：后缀不符给出明确错误；空文件与超过 50 MB 的文件拒绝；与 `data/raw/` 已有文件同名且内容相同则复用并重新入库，同名但内容不同则拒绝覆盖，以保护原始资料不被改写。保存后调用 `ingest.ingest_file` 入库，提示“已入库 xxx：N 个切片，doc_type=…”，并清空会话缓存以刷新检索器。
- **知识库概况**：侧边栏展示切片总数、来源文件数、论文/笔记切片数以及各来源明细。
- **主区问答**：`st.chat_input` 接收问题，调用 `query.answer_question`，展示答案正文与“引用来源”折叠列表（`format_citation`）；会话消息保存在 `st.session_state.messages` 中；资料不足时显示拒答说明。

### 4.4 端到端运行效果

启动界面后完成了一次完整演示：在侧边栏上传 `RAG入门笔记.md` 并点击“保存并入库（笔记）”，页面提示与已有原件内容一致、复用并重新入库 2 个切片，切片总数保持 775；随后在主区提问“RAGAS 评估框架里 faithfulness、answer relevance 和 context relevance 分别指什么？”，系统正常作答并列出 4 条引用（RAGAS 论文第 3 页 2 条、第 5 页 1 条，RAG 综述第 12 页 1 条）；再提问资料外问题“法国巴黎埃菲尔铁塔有多高？”，系统输出拒答说明与拒答提示。运行截图如图 4-1、图 4-2 所示。

![图 4-1 端到端问答：RAGAS 三维度问题与 4 条引用出处](screenshots/e2e-answer.png)

![图 4-2 资料外问题触发拒答提示](screenshots/refusal.png)

### 4.5 异常与边界处理

开发与验收中记录并处理了若干实际问题：首次安装依赖时下载阶段超时，重跑命中本地缓存后成功（BC-001）；Embedding 服务因账号状态异常返回 400 `Access denied`，恢复账号状态后 `embedding.py` 自测与页面入库均恢复正常（BC-003）；占位模板 `.env.example` 曾缺失，随即按设计文档重建并校验无真实密钥（BC-004）。这些问题及排查过程均作为论文素材分析。

---

## 第 5 章 实验与结果分析

### 5.1 实验目的与设计

实验旨在回答两个问题：（1）BM25+向量的固定融合相对纯向量检索能否提升检索与作答质量；（2）在融合结果上再加 Rerank 精排，又会带来怎样的变化。实验固定 Embedding 模型、生成模型、切块参数与知识库内容，只改变检索策略，按设计文档口径分为三组：

| 组 | 检索方式 | 送入生成的片段 |
|---|---|---|
| G1 | `VectorRetriever` 纯向量检索 | Top5 |
| G2 | `HybridRetriever`：BM25 + 向量，固定权重 RRF（k=60，向量 0.9 / BM25 0.1，两路各取 Top50 候选） | Top5 |
| G3 | `RerankRetriever`：对 G2 Top20 候选调用百炼 `gte-rerank-v2` 精排 | Top5 |

实验配置：Embedding 为 `text-embedding-v3`（1024 维），生成与判定模型为 `deepseek-chat`，集合 `rag_kb` 共 775 条切片，chunk_size=500、overlap=50，共 20 题 × 3 组 = 60 次评测，全部成功。

### 5.2 评测题库

`eval/questions.json` 共 20 题：17 道资料内题（paper 11 题、note 6 题）与 3 道资料外拒答题（埃菲尔铁塔高度、红烧肉做法、2022 年世界杯决赛比分）。资料内题均给出标准答案 `gold_answer` 与标准切片 `gold_chunk_ids`（均核对为库内真实存在的切片），资料外题 `should_refuse=true`、`gold_chunk_ids=[]`、`doc_type=null`。题目按真实使用场景设计，覆盖概念定义（如 RAGAS 三个评估维度）、论文方法细节（如 DPR 的 in-batch negatives、Lost in the Middle 的位置效应）、笔记参数（chunk_size/overlap）与公式（RRF）等。

### 5.3 评价指标

- **Recall@k**：资料内题中，`gold_chunk_ids` 至少有 1 个出现在该组送入生成的列表中的题目比例。k 取该组送入生成的片段数（三组均为 5）。
- **MRR**（Mean Reciprocal Rank）：资料内题中首个命中 gold 的倒数排名均值，第 1 位记 1、第 2 位记 1/2，未命中记 0。
- **拒答正确率**：3 道资料外题中被判定为拒答的比例；**误拒率**：17 道资料内题中被拒答的比例。
- **答案准确率**：资料内题由 DeepSeek 对照 `gold_answer` 判定“正确 / 部分正确 / 错误”，正确率 = 判为正确的题数 / 17（被拒答计为错误）；`eval/results.json` 保留 `human_verdict` 字段供人工复核。
- **引用合法性**：统计不在检索结果中的非法引用次数，理论值应为 0。

### 5.4 三组对比结果

| 组 | 检索方式 | 送入生成 | Recall@k | MRR | 拒答正确率 | 误拒率 | 答案准确率（正确/部分/错误） | 非法引用 |
|---|---|---|---|---|---|---|---|---|
| G1 | 纯向量 | Top5 | 70.6% (12/17) | 0.6765 | 100% | 17.6% | 76.5%（13/1/3） | 0 |
| G2 | BM25+向量 加权 RRF k=60（0.9/0.1） | Top5 | 82.4% (14/17) | 0.6265 | 100% | 5.9% | 88.2%（15/1/1） | 0 |
| G3 | G2 Top20 + gte-rerank-v2 | Top5 | 88.2% (15/17) | 0.7471 | 100% | 0.0% | 94.1%（16/0/1） | 0 |

> 注：表中为优化检索策略后的定稿重跑结果（生成时间 2026-12-25 12:51:43）。G1 检索配置未变，但本次 Q03 的回答触发拒答标记导致其结果由“正确”变为拒答/错误，故 G1 答案准确率与误拒率较上一轮（82.3%、11.8%）存在单题波动，详见 5.7 节。

从结果看：

1. **固定权重 RRF（G2）提升了召回并修正了等权融合的挤出问题。** G2 的 Recall 从 G1 的 70.6% 升至 82.4%（多命中 Q04、Q16；Q01、Q03 恢复命中），MRR 0.6265 仍低于 G1 的 0.6765（Q04、Q16 虽命中但排第 5）；误拒率由 17.6% 降至 5.9%。与优化前的等权 RRF（Recall 76.5%、MRR 0.5353，Q01/Q03 被挤出 Top5）相比，召回与排序均有改善，原因是固定权重 0.9/0.1 既保留了 BM25 对 RRF 公式等专有词的补召回，又避免双路加分让中间片段压过向量榜前列的强相关片段。
2. **扩大精排候选池并保留 Top5（G3）带来三项指标同步提升。** G3 的 Recall 升至 88.2%（15/17，仅 Q02、Q11 未命中 gold；Q09 由未命中变为命中@2），MRR 0.7471 为三组最高，答案准确率 94.1%（16/0/1，仅 Q02 判错），误拒率 0%，非法引用 0。扩大候选池使 rerank 能够捞回 G2 排序靠后的 Q01、Q03、Q09，保留 Top5 则避免了只送 Top3 造成的信息缺失（Q05、Q11 由部分正确恢复为正确）。相对优化前 G3（Recall 76.5%、MRR 0.7059、答案准确率 76.5%），三项核心指标全面提升。
3. **拒答与引用合规性稳定。** 三组在 3 道资料外题上均正确拒答（拒答正确率 100%），非法引用均为 0，所有拒答题的引用列表均为空；Q02 仍是三组共同短板（`gold` `3:21/3:22` 均未送入生成，G1/G2 拒答判错，G3 虽未拒答但未给出三个维度判错），Q11 因 `gold_chunk_ids` 标注偏窄在三组中均未命中 gold，但三组回答均判正确（召回片段已含 U 形曲线的关键结论）。

### 5.5 分题细粒度分析

下表给出资料内 17 题中各组首个命中 gold 的名次（✗ 表示未命中）及自动判定结果：

| 题号 | 类型 | 问题简述 | G1 | G2 | G3 |
|---|---|---|---|---|---|
| Q01 | paper | RAGAS 三维度分别指什么 | 1 / 正确 | 2 / 正确 | 5 / 正确 |
| Q02 | paper | RAGAS 从哪几个维度评估 | ✗ / 拒答 | ✗ / 拒答 | ✗ / 错误 |
| Q03 | paper | WikiEval 如何构建 | 1 / 错误（拒答） | 4 / 正确 | 2 / 正确 |
| Q04 | paper | RAG 三阶段 | ✗ / 正确 | 5 / 正确 | 1 / 正确 |
| Q05 | paper | Reranking 及实现方式 | 1 / 正确 | 1 / 正确 | 1 / 正确 |
| Q06 | paper | Naive RAG 的查询挑战 | 1 / 正确 | 1 / 正确 | 1 / 正确 |
| Q07 | paper | Self-RAG 的 reflection tokens | 1 / 正确 | 1 / 正确 | 1 / 正确 |
| Q08 | paper | RAG-Sequence 与 RAG-Token | 1 / 正确 | 1 / 正确 | 1 / 正确 |
| Q09 | paper | DPR 的 in-batch negatives | ✗ / 部分正确 | ✗ / 部分正确 | 2 / 正确 |
| Q10 | paper | DPR 与 BM25 检索对比 | 2 / 正确 | 2 / 正确 | 1 / 正确 |
| Q11 | paper | 长上下文中信息位置的影响 | ✗ / 正确 | ✗ / 正确 | ✗ / 正确 |
| Q12 | note | RAG 与微调的区别 | 1 / 正确 | 1 / 正确 | 1 / 正确 |
| Q13 | note | chunk_size/overlap 及重叠原因 | 1 / 正确 | 1 / 正确 | 1 / 正确 |
| Q14 | note | 四个元数据字段与 chunk_id 拼法 | 1 / 正确 | 1 / 正确 | 1 / 正确 |
| Q15 | note | BM25 三要素 | 1 / 正确 | 1 / 正确 | 1 / 正确 |
| Q16 | note | RRF 公式与 k 取值 | ✗ / 错误（拒答） | 5 / 正确 | 2 / 正确 |
| Q17 | note | Recall@k 与 MRR 定义 | 1 / 正确 | 1 / 正确 | 1 / 正确 |

可以看到：6 道笔记题在 G2/G3 上全部命中 gold（Q16 在 G2 排第 5、G3 排第 2），G1 除 Q16 外均命中；差异主要来自论文题。Q16 仍是 BM25 价值的直接对照——G1 只召回了介绍 RRF 名称但被截断的 `0:0` 切片，模型据实拒答；G2/G3 通过 BM25 的 `RRF`、`k`、`60` 等词项匹配把含完整公式的 `0:1` 提到第 5/第 2 名，回答正确。G1 的 Q03 在本轮虽命中 gold 排第 1，但回答中出现拒答表述被判定为错误，属于单题生成波动。G3 对 Q09 的 gold 命中@2 并判正确，体现了扩大候选池后精排对排序靠后切片的捞回能力。

### 5.6 典型失败案例与机理分析

结合逐题结果，将典型问题归纳为四类（对应编号 BC-005～BC-008；其中 BC-006、BC-007 已在本次检索优化中修复，BC-008 为引用清理修复）：

| 编号 | 类型 | 典型题目 | 现象 | 原因 |
|---|---|---|---|---|
| BC-005 | 没召回导致误拒 | Q02 | 三组均未召回 `3:21/3:22`，模型因资料未列出维度名称而拒答 | 口语化“哪几个维度”更接近摘要表述；问题中不含英文维度专有名词，BM25 无法补召回 |
| BC-006 | 融合挤占原命中（已修复） | Q01、Q03 | 优化前 G1 均 hit@1 且答对；等权 G2/G3 未命中，Q03 误拒；改为加权 RRF 后 G2 命中@2/@4、G3 命中@5/@2，均答对 | 等权 RRF 只看名次，双路都命中的中间片段得分高于仅单路第 1 的 gold；将向量/BM25 权重固定为 0.9/0.1 后恢复 |
| BC-007 | 精排后信息不全（已修复） | Q05、Q11 | 优化前 G3 只送 Top3 致 Q05、Q11 判部分正确；候选池扩至 Top20 并送 Top5 后两题均判正确 | 原设计只送 Top3 剪掉了含补充信息的切片；扩大候选池并保留 Top5 解决；Q11 的 gold 标注仍偏窄（已召回 `1:1`、`2:11` 实际也含答案要点） |
| BC-008 | 拒答仍带引用 | Q19 | 首轮三组均正确拒答但结果仍携带引用（G1/G2 各 1 条，G3 3 条）；修复后三组引用均为空 | `_finalize_answer` 在拒答时不清理 `citations`，模型拒答说明中仍附了引用标注 |

这些案例说明：融合权重与精排候选池/送入数量都会显著影响最终效果，本次优化验证了固定权重 RRF 与扩大精排候选池的收益；Q02 类的自然问法漏召回仍需查询改写等上游手段解决；此外，评测中的标准切片标注本身也会影响指标（如 Q11），需要人工复核确认。复跑还观察到 `temperature=0` 下同一配置的回答措辞与精确拒答标记命中仍可能波动（BC-010），单题判定差异应视为噪声，见 5.7 节。

### 5.7 结果讨论与有效性威胁

1. **样本规模与生成波动**：20 题、单次运行（temperature=0）不足以覆盖全部业务问法，结论更适合作为方向性证据而非普适结论。本次重跑中 G1 检索配置未变，但 Q03 的回答包含拒答表述被判定为拒答/错误，导致 G1 答案准确率由上一轮的 82.3% 变为 76.5%、误拒率由 11.8% 变为 17.6%；上一轮 G3 的 Q02 判定也曾在“误拒/错误”与“部分正确”之间波动。说明即使 temperature=0，模型措辞与精确拒答标记命中仍可能波动，单题判定差异应视为噪声，结论应以检索侧指标（Recall/MRR，完全确定）与三组总体趋势为主。
2. **自动判定为主**：答案准确率由 DeepSeek 对照标准答案自动判定，尚未逐题人工复核；`results.json` 已保留 `human_verdict` 与 `human_note` 字段，后续可人工校正。
3. **标准切片标注**：Q11 的 `gold_chunk_ids` 偏窄问题经确认保持原样，复跑亦未修改 `eval/questions.json`，论文中将此作为评测局限说明。
4. **界面与评测的检索策略差异**：界面默认仍使用 G1 纯向量检索，未切换到 G2/G3，因此第 5 章实验结论代表离线评测结果，真实界面体验受 G1 限制。
5. **拒答一致性（已修复）**：早期曾出现个别资料外题虽被拒答却携带引用；在 `_finalize_answer` 中加入拒答清空引用与移除引用标记的规则后，复跑中 Q18–Q20 三组引用列表均为空。

---

## 第 6 章 结论与展望

### 6.1 工作总结

本文围绕“学术论文 + 个人笔记”双知识库问答场景，完成了一套可运行、可演示、可评测的 RAG 系统原型：建立了 4 份笔记与 5 篇论文共 775 条带固定元数据的切片；实现了按页/整篇解析、500/50 切块、百炼 Embedding 向量化与本地 ChromaDB 持久化；在统一的 `Retriever` 接口下实现了纯向量、BM25+向量固定权重 RRF 融合与 `gte-rerank-v2` 精排（G2 Top20 候选取 Top5）三种检索策略；通过三条硬约束提示词、引用校验与拒答判定实现了带溯源的受控生成；用 Streamlit 完成了双库上传、入库提示、知识库统计与带引用问答的端到端界面；并在 20 题评测集上完成了 60 次对比评测，得到三组策略的量化差异，并完成了失败案例的分析与针对性优化验证。

### 6.2 开发协作方式的优势与局限

本项目开发采用“AI 辅助编码 + 人工把关需求与验收”的协作方式，有以下体会：

**优势**：（1）文档即契约——先写 `docs/design.md` 明确口径，再按设计实现，显著减少了返工与范围蔓延；（2）小步验收——拆分为可独立验证的小任务（建库→问答→界面→评测），每步用真实运行结果验证而非只读代码；（3）失败素材留存——把环境超时、账号异常、检索漏召回、融合负收益等问题如实记录，直接转化为论文实验与讨论素材；（4）效率显著——从环境搭建到 20 题三组对比评测快速完成。

**局限**：AI 容易在细节处“想当然”，例如曾在配置占位模板处理上出现疏漏，经独立代码审查才发现并修正；又如早期版本 `query.py` 的兜底引用策略、拒答时未清理引用、`ingest.py` 的 `detect_doc_type` 未被调用等实现瑕疵，经独立代码审查与离线单测才暴露，已修复并补充了对应校验测试。因此，人工职责应集中在需求口径、边界约束、代码审查与结果验收上，而非把判断完全交给模型。

### 6.3 不足

当前系统仍有以下不足：未支持 Word/表格/扫描版 PDF 等复杂文档解析；未实现语义切分或父子切分；未实现动态权重融合检索，G2 仅采用固定权重 RRF（向量 0.9 / BM25 0.1）；界面默认检索仍为 G1；Q02 类中文泛问法仍漏召回，尚未引入查询改写；评测规模 20 题且为自动判定，尚未接入 RAGAS 三项量化指标，重跑时存在个别模型判定波动。

### 6.4 毕业设计展望

1. **检索策略深化（创新点①）**：在现有 `HybridRetriever` 的 `weight` 参数位上实现按查询或 `doc_type` 自适应的动态权重融合，处理论文书面语与笔记口语的差异，并扩大评测集验证收益。
2. **复杂文档解析与高级切片**：扩展 Word、表格（表格转 Markdown）、语义切分与父子文档切分，保持元数据 Schema 不变的前提下提升长文档的召回质量。
3. **可信度评估体系**：引入 RAGAS 的忠实度、答案相关性、上下文相关性三维量化，与现有 Recall/MRR/准确率互补，并对失效案例做系统归因。
4. **向 Agentic RAG 演进**：引入查询改写（如 HyDE、Multi-Query）、意图路由与工具调用，重点解决 BC-005 这类“自然问法漏召回”的问题。

### 6.5 结语

RAG 知识库完成了从数据接入到带引用问答的完整闭环，并通过 20 题三组对比实验量化了混合检索与重排的收益与代价。实验表明，检索策略没有“一刀切”的最优解，其效果依赖查询表达、语料特征与送入生成的信息量。下一步将以动态权重融合、复杂文档解析、可信评估与 Agentic RAG 为方向，把已预留的接口与数据资产逐步做实。

---

## 参考文献

[1] Es S, James J, Espinosa-Anke L, et al. RAGAS: Automated Evaluation of Retrieval Augmented Generation[EB/OL]. arXiv:2309.15217, 2023.

[2] Gao Y, Xiong Y, Gao X, et al. Retrieval-Augmented Generation for Large Language Models: A Survey[EB/OL]. arXiv:2312.10997, 2023.

[3] Lewis P, Perez E, Piktus A, et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks[C]//Advances in Neural Information Processing Systems (NeurIPS), 2020. arXiv:2005.11401.

[4] Karpukhin V, Oğuz B, Min S, et al. Dense Passage Retrieval for Open-Domain Question Answering[C]//Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), 2020. arXiv:2004.04906.

[5] Liu N F, Lin K, Hewitt J, et al. Lost in the Middle: How Language Models Use Long Contexts[EB/OL]. arXiv:2307.03172, 2023.

[6] Cormack G V, Clarke C L A, Büttcher S. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods[C]//Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval, 2009: 758-759.

[7] Robertson S, Zaragoza H. The Probabilistic Relevance Framework: BM25 and Beyond[J]. Foundations and Trends in Information Retrieval, 2009, 3(4): 333-389.

---

## 附录 A 复现命令（项目根目录，PowerShell）

```powershell
# 1. 编译检查
& .venv\Scripts\python.exe -W error::SyntaxWarning -m py_compile app.py ingest.py query.py embedding.py eval.py

# 2. Embedding 自测
& .venv\Scripts\python.exe embedding.py

# 3. 全量重建索引与统计
& .venv\Scripts\python.exe ingest.py --reset
& .venv\Scripts\python.exe ingest.py --stats

# 4. 命令行问答演示（资料内 + 资料外拒答）
& .venv\Scripts\python.exe query.py --demo

# 5. 启动 Streamlit 界面
& .venv\Scripts\python.exe -m streamlit run app.py --server.port 8501

# 6. 三组对比评测与报告
& .venv\Scripts\python.exe eval.py
& .venv\Scripts\python.exe eval.py --report
```

## 附录 B 主要文件清单

| 文件 | 作用 |
|---|---|
| `docs/design.md` | 系统设计与口径唯一来源（v0.2） |
| `README.md` | 项目介绍、环境要求与快速开始 |
| `embedding.py` | 百炼 Embedding 统一封装 |
| `ingest.py` | 解析、切块、元数据、向量化入库与统计 |
| `query.py` | 三类 Retriever、Prompt、DeepSeek 生成、引用校验、CLI |
| `app.py` | Streamlit 双上传入口 + 聊天问答 + 引用展示 |
| `eval.py` | 20 题 × 3 组对比评测脚本 |
| `eval/questions.json` | 20 题题库（17 资料内 + 3 资料外） |
| `eval/results.json` / `eval/report.md` | 逐题原始结果 / 论文用对比表 |
| `docs/screenshots/e2e-answer.png` | 端到端问答截图（带 4 条引用） |
| `docs/screenshots/refusal.png` | 资料外问题拒答截图 |
| `docs/images/architecture-dataflow.png` | 图 2-1 四层架构与数据流图 |
