r"""在线检索与问答：Retriever 接口 + VectorRetriever + DeepSeek 生成 + 引用校验。

HybridRetriever（G2：BM25 + 向量固定权重 RRF，k=60，向量 0.9 / BM25 0.1）、
RerankRetriever（G3：百炼 gte-rerank-v2 对 G2 Top20 候选精排取 Top5）。

用法（在项目根目录）：
    .venv\Scripts\python.exe query.py "RAGAS 从哪几个维度评估 RAG 系统？"
    .venv\Scripts\python.exe query.py --top-k 5 --show-chunks "问题"
    .venv\Scripts\python.exe query.py --demo      # 资料内问答 + 资料外拒答演示
    .venv\Scripts\python.exe query.py --retriever g2 "问题"   # 检索方式：g1 / g2 / g3（默认 g3 精排）
    .venv\Scripts\python.exe query.py --no-stream "问题"      # 关闭流式输出
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi

from embedding import embed_texts
from ingest import collection_name, get_client

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env", encoding="utf-8-sig")

DEFAULT_TOP_K = 5
REFUSAL_MARKER = "根据现有资料无法回答"
# 引用格式：[chunk_id]，如 [paper:DPR-2004.04906:1:0] 或 [note:RAG入门笔记:0:0]
# 只识别带 doc_type 前缀（如 paper:... / note:...）的切片引用，避免误伤正文中的普通方括号
CITATION_RE = re.compile(r"\[([A-Za-z]+:[^\[\]\s][^\[\]]*)\]")

# 评测口径（docs/design.md §1.3 / §9）
DEFAULT_RRF_K = 60          # RRF 常数 k
DEFAULT_CANDIDATE_K = 50    # G2 中向量 / BM25 各自进入融合的候选数
DEFAULT_VECTOR_WEIGHT = 0.9 # G2 固定权重 RRF 中向量路的权重（BM25 路为 1 - weight）
DEFAULT_RERANK_MODEL = "gte-rerank-v2"
DEFAULT_RERANK_URL = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
DEFAULT_RERANK_CANDIDATE_K = 20 # G3 精排候选数（G2 排序结果的 Top20）
DEFAULT_RERANK_TOP_K = 5        # G3 送入生成的片段数
LLM_MAX_RETRIES = 3             # DeepSeek 生成失败重试次数
LLM_RETRY_BASE_DELAY = 1.5      # 重试等待基础秒数（第 n 次等待 n * base）
DEFAULT_RETRIEVER = "g3"        # 界面 / CLI 默认检索方式
RETRIEVER_CHOICES = {
    "g1": "G1 纯向量 Top5",
    "g2": "G2 BM25 + 向量加权 RRF Top5",
    "g3": "G3 G2 Top20 + gte-rerank-v2 精排 Top5",
}
CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")

SYSTEM_PROMPT = """你是科研学习助手，只能依据检索到的资料回答用户问题。必须严格遵守三条规则：
1. 只依据给定资料作答，不使用资料之外的自身知识。
2. 资料不足以回答或与问题无关时，直接回答“根据现有资料无法回答该问题”，并说明缺少什么；不得猜测、不得编造。
3. 答案末尾用 [chunk_id] 标注实际使用的引用切片，只能引用资料里真实出现的 chunk_id，不得编造 ID。"""

# 查询扩展提示词：只补充检索关键词，不改写原问题语义（docs/design.md §1.3）
QUERY_REWRITE_PROMPT = """你是检索查询改写助手。给定用户问题，请输出用于检索的补充关键词：
1. 补充该问题可能对应的英文术语、同义说法与专有名词；
2. 不要复述整句问题，不要输出解释、引号、序号或标点；
3. 只输出一行关键词，中英文均可，用空格分隔，总长度不超过 40 个词/字。
示例：
问题：RAGAS 从哪几个维度评估 RAG 系统？
输出：RAGAS evaluation metrics faithfulness answer relevance context relevance"""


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


def _env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value or value == "sk-xxxx":
        raise RuntimeError(f"环境变量 {name} 未配置（请在 .env 中填写真实值）")
    return value


class VectorRetriever:
    """纯向量检索：问题 → 百炼 Embedding → ChromaDB 相似度 Top-k。"""

    def __init__(self, collection: str | None = None):
        self._client = get_client()
        self._name = collection or collection_name()
        existing = [c if isinstance(c, str) else c.name for c in self._client.list_collections()]
        if self._name not in existing:
            raise RuntimeError(f"集合 {self._name} 不存在，请先运行 ingest.py 建库")
        self._collection = self._client.get_collection(self._name)

    @property
    def collection(self):
        """暴露底层集合，供 HybridRetriever 构建 BM25 全量索引使用。"""
        return self._collection

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[Chunk]:
        query = query.strip()
        if not query:
            raise ValueError("query 不能为空")
        if top_k <= 0:
            raise ValueError("top_k 必须为正整数")
        embedding = embed_texts([query])[0]
        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]
        chunks: list[Chunk] = []
        for i, cid in enumerate(ids):
            meta = metas[i] or {}
            distance = float(dists[i]) if dists[i] is not None else 1.0
            chunks.append(
                Chunk(
                    chunk_id=str(meta.get("chunk_id") or cid),
                    doc_type=str(meta.get("doc_type", "")),
                    source_name=str(meta.get("source_name", "")),
                    page_num=int(meta.get("page_num", 0) or 0),
                    text=str(docs[i] or ""),
                    score=round(1.0 - distance, 4),  # cosine 空间：相似度 = 1 - 距离
                )
            )
        return chunks


def _tokenize(text: str) -> list[str]:
    """BM25 分词：英文/数字按词（保留连字符、点号），中文按连续汉字切二元组。

    不引入 jieba 等新依赖；中文二元组对“混合检索”“召回”这类双字词有近似词项匹配能力。
    """
    lowered = text.lower()
    tokens = ASCII_TOKEN_RE.findall(lowered)
    for seg in CJK_RE.findall(lowered):
        if len(seg) == 1:
            tokens.append(seg)
        else:
            tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


class _Bm25Index:
    """基于 ChromaDB 全量切片的 BM25 内存索引（首次检索时懒加载）。"""

    def __init__(self, collection):
        self._collection = collection
        self._ready = False
        self._bm25: BM25Okapi | None = None
        self._chunks: list[Chunk] = []

    def _ensure(self) -> None:
        if self._ready:
            return
        data = self._collection.get(include=["documents", "metadatas"])
        metas = data.get("metadatas") or []
        docs = data.get("documents") or []
        ids = data.get("ids") or []
        for cid, doc, meta in zip(ids, docs, metas):
            meta = meta or {}
            self._chunks.append(
                Chunk(
                    chunk_id=str(meta.get("chunk_id") or cid),
                    doc_type=str(meta.get("doc_type", "")),
                    source_name=str(meta.get("source_name", "")),
                    page_num=int(meta.get("page_num", 0) or 0),
                    text=str(doc or ""),
                    score=0.0,
                )
            )
        tokenized = [_tokenize(c.text) for c in self._chunks]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None
        self._ready = True

    def search(self, query: str, top_k: int) -> list[Chunk]:
        self._ensure()
        if self._bm25 is None or top_k <= 0:
            return []
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(range(len(self._chunks)), key=lambda i: float(scores[i]), reverse=True)
        hits: list[Chunk] = []
        for i in ranked[:top_k]:
            raw = float(scores[i])
            if raw <= 0:
                break  # 无任何词项命中，不让 BM25 噪声进入融合
            c = self._chunks[i]
            hits.append(
                Chunk(c.chunk_id, c.doc_type, c.source_name, c.page_num, c.text, round(raw, 4))
            )
        return hits


_BM25_CACHE: dict[str, tuple[int, _Bm25Index]] = {}


def _get_bm25_index(collection) -> _Bm25Index:
    """按集合名 + 当前条数缓存 BM25 索引：同一知识库多次检索不重复加载切块。"""
    name = str(getattr(collection, "name", "") or id(collection))
    try:
        count = int(collection.count())
    except Exception:
        count = -1
    cached = _BM25_CACHE.get(name)
    if cached is not None and count >= 0 and cached[0] == count:
        return cached[1]
    index = _Bm25Index(collection)
    _BM25_CACHE[name] = (count, index)
    return index


def clear_bm25_cache() -> None:
    """清空 BM25 索引缓存（入库后或测试使用）。"""
    _BM25_CACHE.clear()


def _weighted_rrf_fuse(
    vector_hits: list[Chunk],
    bm25_hits: list[Chunk],
    weight: float,
    rrf_k: int,
    top_k: int,
) -> list[Chunk]:
    """G2 固定权重 RRF 融合：score = weight/(k+rank_vec) + (1-weight)/(k+rank_bm25)。"""
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight 必须在 0~1 之间")
    fused: dict[str, dict] = {}

    def _add(chunk: Chunk, rank: int, w: float) -> None:
        entry = fused.setdefault(chunk.chunk_id, {"chunk": chunk, "score": 0.0})
        entry["score"] += w / (rrf_k + rank)

    for rank, chunk in enumerate(vector_hits, start=1):
        _add(chunk, rank, weight)
    for rank, chunk in enumerate(bm25_hits, start=1):
        _add(chunk, rank, 1.0 - weight)

    ordered = sorted(fused.values(), key=lambda e: (-e["score"], e["chunk"].chunk_id))
    result: list[Chunk] = []
    for entry in ordered[:top_k]:
        c: Chunk = entry["chunk"]
        result.append(
            Chunk(c.chunk_id, c.doc_type, c.source_name, c.page_num, c.text, round(float(entry["score"]), 6))
        )
    return result


class HybridRetriever:
    """G2：BM25 + 向量固定权重 RRF（k=60，向量 0.9 / BM25 0.1）。

    - 向量路与 BM25 路各召回 candidate_k（默认 50）个候选，合并后按加权 RRF 打分排序取 top_k；
      score(d) = weight/(k + rank_vec(d)) + (1 - weight)/(k + rank_bm25(d))，weight 固定为 0.9；
    - weight 是向量路权重，当前为固定值；按查询 / doc_type 自适应调整的动态权重暂不实现；
    - 返回的 Chunk.score 为 RRF 融合分（不是余弦相似度）。
    """

    def __init__(
        self,
        vector: VectorRetriever | None = None,
        weight: float = DEFAULT_VECTOR_WEIGHT,
        rrf_k: int = DEFAULT_RRF_K,
        candidate_k: int = DEFAULT_CANDIDATE_K,
    ):
        if not 0.0 <= weight <= 1.0:
            raise ValueError("weight 必须在 0~1 之间")
        self._vector = vector or VectorRetriever()
        self.weight = weight  # 向量路固定权重（BM25 路权重为 1 - weight）
        self._rrf_k = rrf_k
        self._candidate_k = candidate_k
        self._bm25 = _get_bm25_index(self._vector.collection)

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[Chunk]:
        query = query.strip()
        if not query:
            raise ValueError("query 不能为空")
        if top_k <= 0:
            raise ValueError("top_k 必须为正整数")
        pool = max(self._candidate_k, top_k)
        vector_hits = self._vector.retrieve(query, pool)
        bm25_hits = self._bm25.search(query, pool)
        return _weighted_rrf_fuse(vector_hits, bm25_hits, self.weight, self._rrf_k, top_k)


class RerankRetriever:
    """G3：对底层检索器（默认 G2 HybridRetriever）的 Top20 候选调用百炼 gte-rerank-v2 精排，取 Top5。

    - 复用 DASHSCOPE_API_KEY（不新增密钥变量）；接口：DashScope text-rerank；
    - 返回的 Chunk.score 为 rerank 相关性分数（0~1）。
    """

    def __init__(
        self,
        base: Retriever | None = None,
        model: str | None = None,
        candidate_k: int = DEFAULT_RERANK_CANDIDATE_K,
        url: str | None = None,
        retries: int = 3,
    ):
        self._base = base or HybridRetriever()
        self._model = model or (os.getenv("RERANK_MODEL", "").strip() or DEFAULT_RERANK_MODEL)
        self._url = url or (os.getenv("RERANK_URL", "").strip() or DEFAULT_RERANK_URL)
        self._candidate_k = candidate_k
        self._retries = retries

    @property
    def model(self) -> str:
        return self._model

    def retrieve(self, query: str, top_k: int = DEFAULT_RERANK_TOP_K) -> list[Chunk]:
        query = query.strip()
        if not query:
            raise ValueError("query 不能为空")
        if top_k <= 0:
            raise ValueError("top_k 必须为正整数")
        candidates = self._base.retrieve(query, max(self._candidate_k, top_k))
        if not candidates:
            return []
        results = self._call_rerank(query, [c.text for c in candidates], min(top_k, len(candidates)))

        reranked: list[Chunk] = []
        seen: set[str] = set()
        for item in results:
            idx = int(item.get("index", -1))
            if not (0 <= idx < len(candidates)):
                continue
            c = candidates[idx]
            if c.chunk_id in seen:
                continue
            seen.add(c.chunk_id)
            score = float(item.get("relevance_score", 0.0) or 0.0)
            reranked.append(Chunk(c.chunk_id, c.doc_type, c.source_name, c.page_num, c.text, round(score, 4)))
        reranked.sort(key=lambda c: c.score, reverse=True)

        # 接口返回不足 top_k 时，按原候选顺序补齐，保证送入生成的数量稳定
        for c in candidates:
            if len(reranked) >= top_k:
                break
            if c.chunk_id not in seen:
                seen.add(c.chunk_id)
                reranked.append(c)
        return reranked[:top_k]

    def _call_rerank(self, query: str, documents: list[str], top_n: int) -> list[dict]:
        api_key = _env("DASHSCOPE_API_KEY")
        payload = {
            "model": self._model,
            "input": {"query": query, "documents": documents},
            "parameters": {"return_documents": False, "top_n": top_n},
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(1, self._retries + 1):
            request = urllib.request.Request(
                self._url,
                data=body,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    data = json.loads(response.read().decode("utf-8"))
                output = data.get("output") or {}
                results = output.get("results")
                if not isinstance(results, list):
                    raise RuntimeError(f"Rerank 返回格式异常：{str(data)[:200]}")
                return results
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode("utf-8", errors="replace")[:300]
                if exc.code in (400, 401, 403):
                    raise RuntimeError(f"Rerank 请求被拒绝（HTTP {exc.code}）：{raw}") from exc
                last_err = RuntimeError(f"HTTP {exc.code}：{raw}")
            except Exception as exc:  # 网络抖动 / JSON 解析失败等，重试
                last_err = exc
            if attempt < self._retries:
                time.sleep(1.5 * attempt)
        raise RuntimeError(f"Rerank 请求连续 {self._retries} 次失败：{last_err}")


def build_retriever(choice: str = DEFAULT_RETRIEVER) -> Retriever:
    """按界面 / CLI 选项构造检索器：g1 纯向量、g2 混合检索、g3 精排（默认）。"""
    choice = (choice or DEFAULT_RETRIEVER).strip().lower()
    if choice == "g1":
        return VectorRetriever()
    if choice == "g2":
        return HybridRetriever()
    if choice == "g3":
        return RerankRetriever()
    raise ValueError(f"未知检索方式：{choice}（可选 g1 / g2 / g3）")


@dataclass
class AnswerResult:
    question: str
    answer: str
    refused: bool
    citations: list[str]
    citation_chunks: list[Chunk]
    retrieved: list[Chunk]
    invalid_citations: list[str] = field(default_factory=list)
    citation_missing: bool = False  # 非拒答但没有任何合法引用（不再兜底挂 Top1，交界面提示复核）
    search_query: str = ""        # 实际送入检索的查询（原问题 + 查询扩展关键词）


def _source_label(chunk: Chunk) -> str:
    if chunk.doc_type == "paper":
        return f"{chunk.source_name} 第 {chunk.page_num} 页"
    return f"{chunk.source_name}（笔记）"


def build_messages(question: str, chunks: list[Chunk]) -> list[dict]:
    """把检索到的切片拼成上下文，配合 System Prompt 三条硬约束。"""
    blocks = [f"[{c.chunk_id}]（来源：{_source_label(c)}）\n{c.text}" for c in chunks]
    context = "\n\n".join(blocks)
    user = (
        "【资料】\n" + context
        + "\n\n【问题】\n" + question
        + "\n\n请只依据上面的资料回答；若资料不足请按规则拒答；答案末尾标注 [chunk_id] 引用。"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


@lru_cache(maxsize=4)
def _llm_client(api_key: str, base_url: str) -> OpenAI:
    """按密钥与地址复用 DeepSeek 客户端（call_llm / call_llm_stream 共用）。"""
    return OpenAI(api_key=api_key, base_url=base_url, timeout=60)


def _get_llm_client() -> OpenAI:
    return _llm_client(_env("DEEPSEEK_API_KEY"), _env("DEEPSEEK_BASE_URL"))


def _is_non_retryable_llm_error(exc: Exception) -> bool:
    """鉴权失败 / 请求格式错误重试无意义，直接失败。"""
    status = getattr(exc, "status_code", None)
    if status in (400, 401, 403):
        return True
    return type(exc).__name__ in ("AuthenticationError", "PermissionDeniedError", "BadRequestError")


def call_llm(messages: list[dict], retries: int = LLM_MAX_RETRIES) -> str:
    """调用 DeepSeek 生成完整回答；网络/限流等可重试错误按线性退避重试。"""
    client = _get_llm_client()
    model = _env("DEEPSEEK_MODEL")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0,
            )
            if not resp.choices:
                raise RuntimeError("DeepSeek 返回为空")
            content = (resp.choices[0].message.content or "").strip()
            if not content:
                raise RuntimeError("DeepSeek 返回空答案")
            return content
        except Exception as exc:
            last_err = exc
            if _is_non_retryable_llm_error(exc):
                raise RuntimeError(f"DeepSeek 请求被拒绝：{exc}") from exc
            if attempt < retries:
                time.sleep(LLM_RETRY_BASE_DELAY * attempt)
    raise RuntimeError(f"DeepSeek 请求连续 {retries} 次失败：{last_err}") from last_err


def call_llm_stream(messages: list[dict], retries: int = LLM_MAX_RETRIES) -> Iterator[str]:
    """流式调用 DeepSeek，逐段产出生成文本；未输出任何内容前失败可重试，已输出后中断不重复生成。"""
    client = _get_llm_client()
    model = _env("DEEPSEEK_MODEL")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        got = False
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0,
                stream=True,
            )
            for chunk in stream:
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0].delta, "content", None) or ""
                if delta:
                    got = True
                    yield delta
            if not got:
                raise RuntimeError("DeepSeek 返回空答案")
            return
        except Exception as exc:
            if got:
                raise RuntimeError(f"流式生成中断：{exc}") from exc
            last_err = exc
            if _is_non_retryable_llm_error(exc):
                raise RuntimeError(f"DeepSeek 请求被拒绝：{exc}") from exc
            if attempt < retries:
                time.sleep(LLM_RETRY_BASE_DELAY * attempt)
    raise RuntimeError(f"DeepSeek 请求连续 {retries} 次失败：{last_err}") from last_err


@lru_cache(maxsize=256)
def _expand_query_cached(question: str) -> str:
    """调用 DeepSeek 生成检索补充关键词；失败时返回空串（由调用方回退原问题）。"""
    messages = [
        {"role": "system", "content": QUERY_REWRITE_PROMPT},
        {"role": "user", "content": question},
    ]
    try:
        extra = call_llm(messages)
    except Exception as exc:  # 网络/鉴权等失败不应阻塞主检索，回退原问题
        print(f"[warn] 查询扩展失败，回退原问题检索：{exc}", file=sys.stderr)
        return ""
    extra = re.sub(r"\s+", " ", extra).strip().strip('"\'“”')
    return extra[:200]


def build_search_query(question: str, enabled: bool = True) -> str:
    """构造检索查询：原问题 + 查询扩展关键词；关闭或失败时退回原问题。"""
    question = question.strip()
    if not enabled:
        return question
    extra = _expand_query_cached(question)
    return f"{question} {extra}".strip() if extra else question


def _finalize_answer(raw: str, chunks: list[Chunk]):
    """校验引用：引用只能来自检索结果，且统一放在答案末尾；拒答时不携带任何引用。

    规则：
    1. 只保留本次检索结果中真实存在的 chunk_id；不存在的一律删除并记入 invalid_citations；
    2. 正文中间的引用标记也统一移到答案末尾（归一化为末尾引用块），保证“答案末尾标注引用”；
    3. 拒答判定：出现拒答标记且没有任何合法引用，或拒答标记出现在首句时视为拒答，清空引用并删除
       所有引用标记（修复 BC-008 拒答带引用）；部分作答末尾用拒答标记说明缺失细节时不判拒答，保留引用；
    4. 非拒答但没有任何合法引用时，不再用检索 Top1 兜底（避免把无依据内容错误归因），
       而是置 citation_missing=True，由界面提示人工复核。
    """
    valid = {c.chunk_id for c in chunks}
    text = raw.strip()
    cited: list[str] = []
    invalid: list[str] = []
    for cid in CITATION_RE.findall(text):
        if cid in valid:
            if cid not in cited:
                cited.append(cid)
        elif cid not in invalid:
            invalid.append(cid)

    # 去掉文本中的全部引用标记（合法引用稍后统一附到末尾，非法引用直接丢弃）
    cleaned = CITATION_RE.sub("", text)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()

    # 拒答判定：无任何合法引用时，出现拒答标记即拒答；有合法引用时，只有拒答标记出现在首句
    # （整条回答以拒答开篇，如 BC-008 的 Q19）才判拒答；末尾用拒答标记说明缺失细节的部分作答
    # 不判拒答，保留引用（修复 Q03 这类“部分作答 + 资料不足说明”被整条误判）。
    first_sentence = re.split(r"[。！？\n]", cleaned, maxsplit=1)[0]
    refused = REFUSAL_MARKER in cleaned and (not cited or REFUSAL_MARKER in first_sentence)
    if refused:
        return cleaned, [], [], True, False

    citation_missing = False
    if cited:
        tail = "".join(f"[{cid}]" for cid in cited)
        cleaned = f"{cleaned}\n\n{tail}" if cleaned else tail
    else:
        citation_missing = True
    return cleaned, cited, invalid, False, citation_missing


def format_citation(chunk: Chunk) -> str:
    """前端展示用：同时给出 source_name 与 page_num（笔记页码记为“笔记”）。"""
    if chunk.doc_type == "paper":
        return f"{chunk.source_name} · 第 {chunk.page_num} 页 · {chunk.chunk_id}"
    return f"{chunk.source_name} · 笔记 · {chunk.chunk_id}"


def answer_question(
    question: str,
    retriever: Retriever | None = None,
    top_k: int = DEFAULT_TOP_K,
    rewrite: bool = True,
) -> AnswerResult:
    """完整在线链路：查询扩展 → Retriever.retrieve → 拼 Prompt → DeepSeek → 引用校验/拒答判定。"""
    question = question.strip()
    if not question:
        raise ValueError("问题不能为空")
    retriever = retriever or VectorRetriever()
    search_query = build_search_query(question, enabled=rewrite)
    chunks = retriever.retrieve(search_query, top_k)
    if not chunks:
        text = "根据现有资料无法回答该问题：知识库中未检索到任何相关片段。"
        return AnswerResult(question, text, True, [], [], [], search_query=search_query)
    raw = call_llm(build_messages(question, chunks))
    answer, cited, invalid, refused, citation_missing = _finalize_answer(raw, chunks)
    by_id = {c.chunk_id: c for c in chunks}
    return AnswerResult(
        question=question,
        answer=answer,
        refused=refused,
        citations=cited,
        citation_chunks=[by_id[c] for c in cited if c in by_id],
        retrieved=chunks,
        invalid_citations=invalid,
        citation_missing=citation_missing,
        search_query=search_query,
    )


def answer_question_stream(
    question: str,
    retriever: Retriever | None = None,
    top_k: int = DEFAULT_TOP_K,
    rewrite: bool = True,
) -> Iterator[tuple[str, object]]:
    """流式版在线链路：依次产出 ("search_query", str)、("chunks", list[Chunk])、("delta", str)、("result", AnswerResult)。

    - 事件与 answer_question 使用同一套查询扩展、检索、引用校验与拒答判定；
    - 检索为空时无 delta，直接产出 ("result", AnswerResult)；
    - 调用方（Streamlit / CLI）把 delta 逐段展示，收到 result 后按最终答案与引用渲染。
    """
    question = question.strip()
    if not question:
        raise ValueError("问题不能为空")
    retriever = retriever or RerankRetriever()
    search_query = build_search_query(question, enabled=rewrite)
    chunks = retriever.retrieve(search_query, top_k)
    yield ("search_query", search_query)
    yield ("chunks", chunks)
    if not chunks:
        text = "根据现有资料无法回答该问题：知识库中未检索到任何相关片段。"
        yield ("result", AnswerResult(question, text, True, [], [], [], search_query=search_query))
        return
    parts: list[str] = []
    for delta in call_llm_stream(build_messages(question, chunks)):
        parts.append(delta)
        yield ("delta", delta)
    raw = "".join(parts).strip()
    if not raw:
        raise RuntimeError("DeepSeek 返回空答案")
    answer, cited, invalid, refused, citation_missing = _finalize_answer(raw, chunks)
    by_id = {c.chunk_id: c for c in chunks}
    yield (
        "result",
        AnswerResult(
            question=question,
            answer=answer,
            refused=refused,
            citations=cited,
            citation_chunks=[by_id[c] for c in cited if c in by_id],
            retrieved=chunks,
            invalid_citations=invalid,
            citation_missing=citation_missing,
            search_query=search_query,
        ),
    )


DEMO_CASES = [
    {"question": "RAGAS 评估框架里 faithfulness、answer relevance 和 context relevance 分别指什么？", "expect_refuse": False},
    {"question": "法国巴黎埃菲尔铁塔有多高？", "expect_refuse": True},
]


def _print_chunks(chunks: list[Chunk]) -> None:
    print(f"检索 Top{len(chunks)}：")
    for c in chunks:
        preview = c.text.replace("\n", " ")[:60]
        print(f"  [{c.score:.4f}] {c.chunk_id} | {_source_label(c)} | {preview}")


def _print_verdict(result: AnswerResult) -> None:
    if result.refused:
        print("判定：拒答（答案含拒答标记，未引用资料）")
        return
    print("引用：")
    for c in result.citation_chunks:
        print(f"  - {format_citation(c)}")
    tail = ""
    if result.invalid_citations:
        tail += f"（已剔除不在检索结果中的引用：{result.invalid_citations}）"
    if result.citation_missing:
        tail += "（模型未标注任何合法引用，未做兜底，请人工复核答案依据）"
    print(f"判定：正常作答，引用均来自检索结果{tail}")


def _print_result(result: AnswerResult, show_chunks: bool = False) -> None:
    print("=" * 70)
    print(f"问题：{result.question}")
    if result.search_query and result.search_query != result.question:
        print(f"检索查询：{result.search_query}")
    if show_chunks:
        _print_chunks(result.retrieved)
    print("回答：")
    print(result.answer)
    _print_verdict(result)


def _run_stream_question(question: str, retriever: Retriever, top_k: int, rewrite: bool, show_chunks: bool) -> int:
    """CLI 流式问答：边生成边打印，结束后统一输出引用与判定。"""
    print("=" * 70)
    print(f"问题：{question}")
    result: AnswerResult | None = None
    printed_answer_header = False
    for kind, payload in answer_question_stream(question, retriever=retriever, top_k=top_k, rewrite=rewrite):
        if kind == "search_query":
            if payload and str(payload) != question:
                print(f"检索查询：{payload}")
        elif kind == "chunks":
            if show_chunks:
                _print_chunks(payload)  # type: ignore[arg-type]
        elif kind == "delta":
            if not printed_answer_header:
                print("回答：")
                printed_answer_header = True
            sys.stdout.write(str(payload))
            sys.stdout.flush()
        elif kind == "result":
            result = payload  # type: ignore[assignment]
    if result is None:
        raise RuntimeError("流式问答未返回最终结果")
    if printed_answer_header:
        print()
    else:
        print("回答：")
        print(result.answer)
    _print_verdict(result)
    return 0


def run_demo(retriever: Retriever, top_k: int, rewrite: bool = True) -> int:
    passed = 0
    for i, case in enumerate(DEMO_CASES, start=1):
        print(f"\n### 演示 {i}/{len(DEMO_CASES)}")
        res = answer_question(case["question"], retriever=retriever, top_k=top_k, rewrite=rewrite)
        _print_result(res, show_chunks=True)
        ok = res.refused == case["expect_refuse"]
        if not case["expect_refuse"]:
            ok = ok and bool(res.citations) and not res.invalid_citations
        expect = "拒答" if case["expect_refuse"] else "带引用作答"
        print(f"期望：{expect} -> " + ("通过" if ok else "未通过"))
        passed += 1 if ok else 0
    print(f"\n演示结果：{passed}/{len(DEMO_CASES)} 通过")
    return 0 if passed == len(DEMO_CASES) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG 知识库在线检索与问答（Retriever 接口 + DeepSeek）")
    parser.add_argument("question", nargs="?", help="要提问的问题")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="检索切片数（默认 5）")
    parser.add_argument("--show-chunks", action="store_true", help="打印检索到的候选片段")
    parser.add_argument("--demo", action="store_true", help="运行资料内问答与资料外拒答演示")
    parser.add_argument("--no-rewrite", action="store_true", help="关闭查询扩展（不使用 DeepSeek 补充检索关键词）")
    parser.add_argument(
        "--retriever",
        choices=["g1", "g2", "g3"],
        default=DEFAULT_RETRIEVER,
        help="检索方式：g1 纯向量 / g2 混合检索 / g3 精排（默认 g3）",
    )
    parser.add_argument("--no-stream", action="store_true", help="关闭流式输出（一次性打印完整回答）")
    args = parser.parse_args()
    retriever = build_retriever(args.retriever)
    rewrite = not args.no_rewrite
    if args.demo:
        return run_demo(retriever, args.top_k, rewrite=rewrite)
    if not args.question:
        parser.error("请提供问题，或使用 --demo")
    if args.no_stream:
        result = answer_question(args.question, retriever=retriever, top_k=args.top_k, rewrite=rewrite)
        _print_result(result, show_chunks=args.show_chunks)
        return 0
    return _run_stream_question(args.question, retriever, args.top_k, rewrite, show_chunks=args.show_chunks)


if __name__ == "__main__":
    sys.exit(main())
