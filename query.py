r"""在线检索与问答：Retriever 接口 + VectorRetriever + DeepSeek 生成 + 引用校验。

HybridRetriever（G2：BM25 + 向量固定权重 RRF，k=60，向量 0.9 / BM25 0.1）、
RerankRetriever（G3：百炼 gte-rerank-v2 对 G2 Top20 候选精排取 Top5）。

用法（在项目根目录）：
    .venv\Scripts\python.exe query.py "RAGAS 从哪几个维度评估 RAG 系统？"
    .venv\Scripts\python.exe query.py --top-k 5 --show-chunks "问题"
    .venv\Scripts\python.exe query.py --demo      # 资料内问答 + 资料外拒答演示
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
from dataclasses import dataclass, field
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
CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")

SYSTEM_PROMPT = """你是科研学习助手，只能依据检索到的资料回答用户问题。必须严格遵守三条规则：
1. 只依据给定资料作答，不使用资料之外的自身知识。
2. 资料不足以回答或与问题无关时，直接回答“根据现有资料无法回答该问题”，并说明缺少什么；不得猜测、不得编造。
3. 答案末尾用 [chunk_id] 标注实际使用的引用切片，只能引用资料里真实出现的 chunk_id，不得编造 ID。"""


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
        self._bm25 = _Bm25Index(self._vector.collection)

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[Chunk]:
        query = query.strip()
        if not query:
            raise ValueError("query 不能为空")
        if top_k <= 0:
            raise ValueError("top_k 必须为正整数")
        pool = max(self._candidate_k, top_k)
        vector_hits = self._vector.retrieve(query, pool)
        bm25_hits = self._bm25.search(query, pool)

        fused: dict[str, dict] = {}

        def _add(chunk: Chunk, rank: int, weight: float) -> None:
            entry = fused.setdefault(chunk.chunk_id, {"chunk": chunk, "score": 0.0})
            entry["score"] += weight / (self._rrf_k + rank)

        for rank, chunk in enumerate(vector_hits, start=1):
            _add(chunk, rank, self.weight)
        for rank, chunk in enumerate(bm25_hits, start=1):
            _add(chunk, rank, 1.0 - self.weight)

        ordered = sorted(fused.values(), key=lambda e: (-e["score"], e["chunk"].chunk_id))
        result: list[Chunk] = []
        for entry in ordered[:top_k]:
            c: Chunk = entry["chunk"]
            result.append(
                Chunk(c.chunk_id, c.doc_type, c.source_name, c.page_num, c.text, round(float(entry["score"]), 6))
            )
        return result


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


def call_llm(messages: list[dict]) -> str:
    client = OpenAI(
        api_key=_env("DEEPSEEK_API_KEY"),
        base_url=_env("DEEPSEEK_BASE_URL"),
        timeout=60,
    )
    resp = client.chat.completions.create(
        model=_env("DEEPSEEK_MODEL"),
        messages=messages,
        temperature=0,
    )
    if not resp.choices:
        raise RuntimeError("DeepSeek 返回为空")
    content = (resp.choices[0].message.content or "").strip()
    if not content:
        raise RuntimeError("DeepSeek 返回空答案")
    return content


def _finalize_answer(raw: str, chunks: list[Chunk]):
    """校验引用：引用只能来自检索结果，且统一放在答案末尾；拒答时不携带任何引用。

    规则：
    1. 只保留本次检索结果中真实存在的 chunk_id；不存在的一律删除并记入 invalid_citations；
    2. 正文中间的引用标记也统一移到答案末尾（归一化为末尾引用块），保证“答案末尾标注引用”；
    3. 包含拒答标记时视为拒答：清空引用并删除文本中的所有引用标记（修复 BC-008 拒答带引用）；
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

    refused = REFUSAL_MARKER in cleaned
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


def answer_question(question: str, retriever: Retriever | None = None, top_k: int = DEFAULT_TOP_K) -> AnswerResult:
    """完整在线链路：Retriever.retrieve → 拼 Prompt → DeepSeek → 引用校验/拒答判定。"""
    question = question.strip()
    if not question:
        raise ValueError("问题不能为空")
    retriever = retriever or VectorRetriever()
    chunks = retriever.retrieve(question, top_k)
    if not chunks:
        text = "根据现有资料无法回答该问题：知识库中未检索到任何相关片段。"
        return AnswerResult(question, text, True, [], [], [])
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
    )


DEMO_CASES = [
    {"question": "RAGAS 评估框架里 faithfulness、answer relevance 和 context relevance 分别指什么？", "expect_refuse": False},
    {"question": "法国巴黎埃菲尔铁塔有多高？", "expect_refuse": True},
]


def _print_result(result: AnswerResult, show_chunks: bool = False) -> None:
    print("=" * 70)
    print(f"问题：{result.question}")
    if show_chunks:
        print(f"检索 Top{len(result.retrieved)}：")
        for c in result.retrieved:
            preview = c.text.replace("\n", " ")[:60]
            print(f"  [{c.score:.4f}] {c.chunk_id} | {_source_label(c)} | {preview}")
    print("回答：")
    print(result.answer)
    if result.refused:
        print("判定：拒答（答案含拒答标记，未引用资料）")
    else:
        print("引用：")
        for c in result.citation_chunks:
            print(f"  - {format_citation(c)}")
        tail = ""
        if result.invalid_citations:
            tail += f"（已剔除不在检索结果中的引用：{result.invalid_citations}）"
        if result.citation_missing:
            tail += "（模型未标注任何合法引用，未做兜底，请人工复核答案依据）"
        print(f"判定：正常作答，引用均来自检索结果{tail}")


def run_demo(retriever: VectorRetriever, top_k: int) -> int:
    passed = 0
    for i, case in enumerate(DEMO_CASES, start=1):
        print(f"\n### 演示 {i}/{len(DEMO_CASES)}")
        res = answer_question(case["question"], retriever=retriever, top_k=top_k)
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
    args = parser.parse_args()
    retriever = VectorRetriever()
    if args.demo:
        return run_demo(retriever, args.top_k)
    if not args.question:
        parser.error("请提供问题，或使用 --demo")
    result = answer_question(args.question, retriever=retriever, top_k=args.top_k)
    _print_result(result, show_chunks=args.show_chunks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
