"""百炼 Embedding 封装（口径 1：生成用 DeepSeek，向量化用阿里云百炼 text-embedding-v3）。

配置只从 .env / 环境变量读取，代码中不出现任何密钥。
对外唯一入口：embed_texts(texts: list[str]) -> list[list[float]]
"""
from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env", encoding="utf-8-sig")

BATCH_SIZE = 10  # 百炼 text-embedding-v3 单次最多 10 条
MAX_RETRIES = 3
RETRY_BASE_DELAY = 2.0


def _require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value or value == "sk-xxxx":
        raise RuntimeError(f"环境变量 {name} 未配置（请在 .env 中填写真实值）")
    return value


def _embedding_dim() -> int:
    raw = _require_env("EMBEDDING_DIM")
    try:
        dim = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"EMBEDDING_DIM 不是整数: {raw!r}") from exc
    if dim <= 0:
        raise RuntimeError(f"EMBEDDING_DIM 必须为正整数: {dim}")
    return dim


@lru_cache(maxsize=4)
def _get_client(api_key: str, base_url: str) -> OpenAI:
    """按密钥与地址复用 OpenAI 兼容客户端，避免每次 embedding 调用重新创建。"""
    return OpenAI(api_key=api_key, base_url=base_url)


def _embed_batch(client: OpenAI, model: str, dim: int, batch: list[str]) -> list[list[float]]:
    last_err: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = client.embeddings.create(
                model=model,
                input=batch,
                dimensions=dim,
                encoding_format="float",
            )
            vectors = [item.embedding for item in sorted(resp.data, key=lambda x: x.index)]
            if len(vectors) != len(batch):
                raise RuntimeError(f"返回向量条数({len(vectors)})与输入条数({len(batch)})不一致")
            for vec in vectors:
                if len(vec) != dim:
                    raise RuntimeError(f"返回向量维度 {len(vec)} 与 EMBEDDING_DIM={dim} 不一致")
            return vectors
        except Exception as exc:
            last_err = exc
            if type(exc).__name__ == "AuthenticationError":
                raise RuntimeError("百炼鉴权失败：请检查 DASHSCOPE_API_KEY 与地域是否匹配") from exc
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BASE_DELAY * attempt)
    raise RuntimeError(f"Embedding 请求连续 {MAX_RETRIES} 次失败：{last_err}") from last_err


def embed_texts(texts: list[str]) -> list[list[float]]:
    """把一批文本转成向量；每 10 条调用一次百炼，返回结果与输入顺序一致。"""
    if not texts:
        return []
    if any(not text.strip() for text in texts):
        raise ValueError("embed_texts 不接受空文本")
    client = _get_client(_require_env("DASHSCOPE_API_KEY"), _require_env("EMBEDDING_BASE_URL"))
    model = _require_env("EMBEDDING_MODEL")
    dim = _embedding_dim()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        vectors.extend(_embed_batch(client, model, dim, texts[start : start + BATCH_SIZE]))
    return vectors


if __name__ == "__main__":
    vecs = embed_texts(["检索增强生成（RAG）先查资料再生成答案。", "BM25 擅长专有名词的精确匹配。"])
    print(f"model={os.getenv('EMBEDDING_MODEL')} dim={len(vecs[0])} count={len(vecs)}")
