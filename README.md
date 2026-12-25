# RAG 学术论文与个人笔记知识库

基于检索增强生成（RAG）的学术论文与个人笔记双库问答系统：把 PDF 论文与 Markdown / TXT 笔记导入本地知识库，用自然语言提问，返回带原文出处（文件名 + 页码 + `chunk_id`）的答案；资料不足时明确拒答，不编造。

## 功能特性

- **双库接入**：论文库仅接收 `.pdf`（按页解析并在页内切块），笔记库仅接收 `.txt` / `.md` / `.markdown`；上传时自动写入 `doc_type` 标签。
- **固定元数据**：每条切片包含 `chunk_id / doc_type / source_name / page_num` 与切分文本；`chunk_size=500` 字符、`overlap=50`。
- **三种检索策略**：统一通过 `Retriever.retrieve(query, top_k)` 接口调用：
  - `VectorRetriever`（纯向量检索，G1）
  - `HybridRetriever`（BM25 + 向量固定权重 RRF，k=60，向量 0.9 / BM25 0.1，G2）
  - `RerankRetriever`（G2 Top20 经百炼 `gte-rerank-v2` 精排取 Top5，G3）
- **受控生成与引用校验**：DeepSeek `deepseek-chat` 只依据检索资料作答；答案引用仅保留检索结果中真实存在的 `chunk_id` 并统一放在末尾；拒答时清空引用并移除引用标记；非拒答但无合法引用时给出人工复核提示。
- **Streamlit 界面**：侧边栏提供论文库 / 笔记库双上传入口与知识库概况，主区聊天问答并展示引用来源（文件名 · 页码 · `chunk_id`）。
- **评测支持**：20 道评测题（17 道资料内 + 3 道资料外）× 3 组检索策略，自动生成 `eval/results.json` 与 `eval/report.md`。

## 系统架构

```text
离线建库：文档解析 → 500/50 切块 → 元数据打标 → text-embedding-v3（1024 维）→ ChromaDB 本地持久化
在线问答：问题 → Retriever.retrieve → Prompt（只依据资料 / 资料不足拒答 / 末尾引用）→ DeepSeek → 引用校验 → 答案 + 引用来源
```

![系统架构与数据流](docs/images/architecture-dataflow.png)

## 技术栈

| 环节 | 选型 |
|---|---|
| 语言 | Python 3.10+ |
| 前端界面 | Streamlit |
| 编排 | LangChain |
| 向量库 | ChromaDB（本地持久化） |
| 生成模型 | DeepSeek `deepseek-chat` |
| Embedding | 阿里云百炼 `text-embedding-v3`（1024 维） |
| Rerank | 阿里云百炼 `gte-rerank-v2` |
| 关键词检索 | rank-bm25（本地 BM25，用于混合检索对比） |
| 配置管理 | python-dotenv（密钥只从 `.env` 读取） |

## 快速开始

### 1. 安装依赖

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

也可使用 `uv`：

```powershell
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env`，填入两项真实密钥：

- `DEEPSEEK_API_KEY`：DeepSeek API Key（生成用）
- `DASHSCOPE_API_KEY`：阿里云百炼 API Key（Embedding 与 Rerank 共用）

其余变量保持默认值即可。`.env` 已被 `.gitignore` 忽略，不要提交到仓库。

### 3. 准备资料

将论文 PDF 放入 `data/raw/papers/`，将个人笔记放入 `data/raw/notes/`。仓库不包含原始文档与向量数据；也可以启动界面后在侧边栏上传。

### 4. 自测与离线建库

```powershell
$env:PYTHONUTF8='1'
.venv\Scripts\python.exe embedding.py        # 应输出 model=text-embedding-v3 dim=1024 count=2
.venv\Scripts\python.exe ingest.py --reset
.venv\Scripts\python.exe ingest.py --stats
```

以 5 篇论文与 4 份笔记的示例语料建库后共 775 条切片（paper 765 / note 10）。

### 5. 命令行问答

```powershell
.venv\Scripts\python.exe query.py --demo
.venv\Scripts\python.exe query.py "RAGAS 从哪几个维度评估 RAG 系统？" --top-k 5 --show-chunks
```

`--demo` 会依次运行资料内问题（带引用回答）与资料外问题（正确拒答）。

### 6. 启动 Streamlit 界面

```powershell
.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

浏览器打开 `http://localhost:8501`：侧边栏上传并入库，主区提问查看回答与引用来源。

### 7. 运行检索对比评测

```powershell
.venv\Scripts\python.exe eval.py           # 20 题 × 3 组，写入 eval/results.json 与 eval/report.md
.venv\Scripts\python.exe eval.py --report  # 按已有 eval/results.json 重新生成 report.md
```

## 关键设计

- **元数据**：`chunk_id` 格式为 `{doc_type}:{source_stem}:{page}:{idx}`，论文 `page` 从 1 开始，笔记 `page=0`。
- **检索隔离**：界面与生成层只通过 `Retriever.retrieve` 获取片段，不直接操作 ChromaDB。
- **拒答与引用**：System Prompt 强制三条约束（只依据资料、资料不足拒答、末尾标注引用）；后处理只保留检索结果中真实存在的引用，非法引用剔除；拒答时引用列表为空。
- **数据保护**：`.env`、`data/raw/`、`data/chroma/`、`.venv/` 不纳入版本控制；上传同名不同内容文件时拒绝覆盖原始文件。

## 检索对比评测结果

评测集为 20 道题：17 道资料内题（paper 11 + note 6）+ 3 道资料外题。Recall@k 与 MRR 仅在资料内 17 题上计算，k 为各组送入生成的片段数（三组均为 5）；答案准确率由 DeepSeek 对照标准答案自动判定。

| 组 | 检索方式 | 送入生成 | Recall@k | MRR | 拒答正确率 | 误拒率 | 答案准确率（正确/部分/错误） | 非法引用 |
|---|---|---|---|---|---|---|---|---|
| G1 | 纯向量 Top5 | Top5 | 70.6% (12/17) | 0.6765 | 100% | 17.6% | 76.5%（13/1/3） | 0 |
| G2 | BM25 + 向量（加权 RRF k=60，向量 0.9 / BM25 0.1）Top5 | Top5 | 82.4% (14/17) | 0.6265 | 100% | 5.9% | 88.2%（15/1/1） | 0 |
| G3 | G2 Top20 + gte-rerank-v2 精排 Top5 | Top5 | 88.2% (15/17) | 0.7471 | 100% | 0% | 94.1%（16/0/1） | 0 |

> 注：G1 检索配置未变，本轮重跑中 Q03 的回答触发了拒答标记，导致其答案准确率与误拒率较上一轮（82.3% / 11.8%）存在单题波动。

完整逐题明细见 `eval/report.md` 与 `eval/results.json`。

## 项目结构

```text
.
├─ app.py                     # Streamlit 界面：双上传入口、知识库概况、聊天问答与引用展示
├─ embedding.py               # 百炼 Embedding 统一封装
├─ ingest.py                  # 解析、切块、元数据、向量化入库与统计
├─ query.py                   # 三种 Retriever、Prompt、DeepSeek 生成、引用校验与 CLI
├─ eval.py                    # 20 题 × 3 组检索对比评测脚本
├─ eval/
│  ├─ questions.json          # 20 题题库（17 资料内 + 3 资料外）
│  ├─ results.json            # 逐题评测结果
│  └─ report.md               # 对比评测报告
├─ docs/
│  ├─ design.md               # 系统设计文档
│  ├─ thesis-draft.md         # 论文初稿
│  ├─ images/architecture-dataflow.png
│  └─ screenshots/
│     ├─ e2e-answer.png       # 端到端问答截图
│     └─ refusal.png          # 资料外问题拒答截图
├─ data/                      # 本地数据目录（raw/ 与 chroma/ 不入库）
├─ requirements.txt
├─ .env.example
└─ .gitignore
```

## 常见问题

- **换 Embedding 模型**：修改 `.env` 中三个 Embedding 变量后必须执行 `ingest.py --reset` 清库重建，并重跑 `eval.py`，新旧向量不可混用。
- **百炼返回 400 Access denied**：检查账号状态与余额，可先用 `embedding.py` 自测确认。
- **Rerank 调用失败**：默认模型为 `gte-rerank-v2`（`gte-rerank` 可能返回 403），可用环境变量 `RERANK_MODEL` 覆盖。
- **上传同名文件**：同名且内容一致会复用并重新入库；同名但内容不同会拒绝覆盖以保护原始文件，请改名后上传。
