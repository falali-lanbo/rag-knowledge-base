r"""离线建库：解析 → 切块 → 打元数据 → 向量化 → 写入 ChromaDB。

用法（在项目根目录）：
    .venv\Scripts\python.exe ingest.py            # 增量 upsert（可重复执行）
    .venv\Scripts\python.exe ingest.py --reset    # 清空集合后全量重建
    .venv\Scripts\python.exe ingest.py --stats    # 查看库内统计与样例
"""
from __future__ import annotations

import argparse
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from pypdf import PdfReader

from embedding import embed_texts

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env", encoding="utf-8-sig")

# 口径（docs/design.md 第 5 节）
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
PAPERS_DIR = ROOT / "data" / "raw" / "papers"
NOTES_DIR = ROOT / "data" / "raw" / "notes"
PAPER_SUFFIXES = {".pdf"}
NOTE_SUFFIXES = {".txt", ".md", ".markdown"}
SUFFIXES_BY_TYPE = {"paper": PAPER_SUFFIXES, "note": NOTE_SUFFIXES}
SUFFIX_LABELS = {"paper": "论文库只收 .pdf", "note": "笔记库只收 .txt/.md/.markdown"}
DEFAULT_CHROMA_DIR = "./data/chroma"
DEFAULT_COLLECTION = "rag_kb"
UPSERT_BATCH = 64
# 侧边栏统计缓存：键为 (集合名, 切片条数)，入库或重置集合时清空
_STATS_CACHE: dict[tuple[str, int], dict] = {}


def clear_stats_cache() -> None:
    """清空统计缓存（集合内容变化后调用）。"""
    _STATS_CACHE.clear()


@dataclass
class Chunk:
    chunk_id: str
    doc_type: str
    source_name: str
    page_num: int
    text: str

    def metadata(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_type": self.doc_type,
            "source_name": self.source_name,
            "page_num": self.page_num,
        }


def clean_text(text: str) -> str:
    """压缩空白并替换不换行空格，得到用于切块的纯文本。"""
    return re.sub(r"\s+", " ", text.replace("\u00a0", " ")).strip()


def split_chunks(text: str) -> list[str]:
    """固定长度切分：chunk_size=500 字符、overlap=50。"""
    pieces: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + CHUNK_SIZE, length)
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= length:
            break
        start = end - CHUNK_OVERLAP
    return pieces


def detect_doc_type(path: Path) -> str:
    """按后缀推断 doc_type：.pdf → paper；.txt/.md/.markdown → note。"""
    suffix = Path(path).suffix.lower()
    for doc_type, suffixes in SUFFIXES_BY_TYPE.items():
        if suffix in suffixes:
            return doc_type
    raise ValueError(f"不支持的文件类型：{Path(path).name}（论文仅 .pdf，笔记仅 .txt/.md/.markdown）")


def validate_suffix(path: Path, doc_type: str) -> None:
    """按口径 2 校验后缀（唯一校验入口）：论文仅 .pdf，笔记仅 .txt/.md/.markdown。"""
    if doc_type not in SUFFIXES_BY_TYPE:
        raise ValueError(f"未知 doc_type：{doc_type}")
    try:
        inferred = detect_doc_type(path)
    except ValueError:
        raise ValueError(f"{SUFFIX_LABELS[doc_type]}：{Path(path).name}") from None
    if inferred != doc_type:
        raise ValueError(f"{SUFFIX_LABELS[doc_type]}：{Path(path).name}")


def load_document(path: Path, doc_type: str) -> list[tuple[int, str]]:
    """返回 [(page_num, text)]：论文按页（页码从 1 开始，跳过空页），笔记整篇 page_num=0。"""
    path = Path(path)
    validate_suffix(path, doc_type)
    if doc_type == "paper":
        reader = PdfReader(str(path))
        pages: list[tuple[int, str]] = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = clean_text(page.extract_text() or "")
            if text:
                pages.append((page_num, text))
        return pages
    # doc_type == "note"（其他取值已被 validate_suffix 拒绝）
    text = clean_text(path.read_text(encoding="utf-8-sig"))
    return [(0, text)] if text else []


def build_chunks(path: Path, doc_type: str) -> list[Chunk]:
    """切块并生成元数据；idx 为文档内连续序号（从 0 开始）。"""
    stem = path.stem
    chunks: list[Chunk] = []
    idx = 0
    for page_num, text in load_document(path, doc_type):
        for piece in split_chunks(text):
            chunk_id = f"{doc_type}:{stem}:{page_num}:{idx}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_type=doc_type,
                    source_name=path.name,
                    page_num=page_num,
                    text=piece,
                )
            )
            idx += 1
    return chunks


def discover_files(papers_dir: Path = PAPERS_DIR, notes_dir: Path = NOTES_DIR) -> list[tuple[Path, str]]:
    """扫描两个原始目录；不符合口径 2 后缀的文件跳过并提示（校验统一走 validate_suffix）。"""
    found: list[tuple[Path, str]] = []
    for directory, doc_type in ((papers_dir, "paper"), (notes_dir, "note")):
        for path in sorted(Path(directory).glob("**/*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            try:
                validate_suffix(path, doc_type)
            except ValueError:
                print(f"[跳过] {path.relative_to(ROOT)}：{SUFFIX_LABELS[doc_type]}")
                continue
            found.append((path, doc_type))
    return found


def get_client():
    chroma_dir = Path(os.getenv("CHROMA_DIR", DEFAULT_CHROMA_DIR).strip() or DEFAULT_CHROMA_DIR)
    if not chroma_dir.is_absolute():
        chroma_dir = ROOT / chroma_dir
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=Settings(anonymized_telemetry=False),
    )


def collection_name() -> str:
    return os.getenv("COLLECTION_NAME", DEFAULT_COLLECTION).strip() or DEFAULT_COLLECTION


def get_collection(client, reset: bool = False):
    name = collection_name()
    if reset:
        existing = [c if isinstance(c, str) else c.name for c in client.list_collections()]
        if name in existing:
            client.delete_collection(name)
            clear_stats_cache()
            print(f"[reset] 已删除集合 {name}")
    try:
        return client.get_or_create_collection(
            name=name,
            configuration={"hnsw": {"space": "cosine"}},
        )
    except TypeError:
        return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


def upsert_chunks(collection, chunks: list[Chunk], embed_fn=embed_texts) -> int:
    if not chunks:
        return 0
    for start in range(0, len(chunks), UPSERT_BATCH):
        batch = chunks[start : start + UPSERT_BATCH]
        embeddings = embed_fn([chunk.text for chunk in batch])
        collection.upsert(
            ids=[chunk.chunk_id for chunk in batch],
            documents=[chunk.text for chunk in batch],
            embeddings=embeddings,
            metadatas=[chunk.metadata() for chunk in batch],
        )
    clear_stats_cache()
    return len(chunks)


def ingest_file(path: Path, doc_type: str) -> int:
    """对单个文件执行 解析→切块→向量化→upsert；供 CLI 与界面上传共用。"""
    path = Path(path)
    client = get_client()
    collection = get_collection(client)
    chunks = build_chunks(path, doc_type)
    if not chunks:
        return 0
    return upsert_chunks(collection, chunks)


def ingest_all(reset: bool = False) -> int:
    client = get_client()
    collection = get_collection(client, reset=reset)
    files = discover_files()
    if not files:
        print("data/raw 下没有可入库的文件")
        return 0
    total_written = 0
    for path, doc_type in files:
        chunks = build_chunks(path, doc_type)
        rel = path.relative_to(ROOT)
        if not chunks:
            print(f"[空] {rel}：未提取到文本，跳过")
            continue
        written = upsert_chunks(collection, chunks)
        total_written += written
        print(f"[入库] {rel} | {written} 块 | 首={chunks[0].chunk_id} | 尾={chunks[-1].chunk_id}")
        print(f"        首块预览: {chunks[0].text[:50]}")
    print(f"完成：{len(files)} 个文件，写入 {total_written} 个切片；集合 {collection_name()} 当前共 {collection.count()} 条")
    return total_written


def _stats_copy(stats: dict) -> dict:
    return {
        "collection": stats["collection"],
        "count": stats["count"],
        "by_type": dict(stats["by_type"]),
        "by_source": dict(stats["by_source"]),
    }


def get_stats() -> dict:
    """返回集合统计（给界面侧边栏用，界面不直接操作 ChromaDB）。

    按 (集合名, 切片条数) 做进程内缓存：Streamlit 每次交互都会重跑侧边栏，
    缓存可避免重复读取全部元数据；入库 / 重置集合时由 clear_stats_cache 失效。
    """
    client = get_client()
    name = collection_name()
    existing = [c if isinstance(c, str) else c.name for c in client.list_collections()]
    if name not in existing:
        return {"collection": name, "count": 0, "by_type": {}, "by_source": {}}
    collection = client.get_collection(name)
    count = collection.count()
    key = (name, count)
    cached = _STATS_CACHE.get(key)
    if cached is not None:
        return _stats_copy(cached)
    data = collection.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []
    by_type = Counter(m.get("doc_type") for m in metadatas if m)
    by_source = Counter(m.get("source_name") for m in metadatas if m)
    result = {
        "collection": name,
        "count": count,
        "by_type": dict(by_type),
        "by_source": dict(sorted(by_source.items())),
    }
    _STATS_CACHE.clear()
    _STATS_CACHE[key] = result
    return _stats_copy(result)


def show_stats() -> None:
    client = get_client()
    name = collection_name()
    existing = [c if isinstance(c, str) else c.name for c in client.list_collections()]
    if name not in existing:
        print(f"集合 {name} 尚不存在")
        return
    collection = client.get_collection(name)
    count = collection.count()
    print(f"集合 {name}：{count} 条切片")
    if count == 0:
        return
    data = collection.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []
    by_type = Counter(m.get("doc_type") for m in metadatas)
    by_source = Counter(m.get("source_name") for m in metadatas)
    print(f"按 doc_type：{dict(by_type)}")
    print("按来源：")
    for source, n in sorted(by_source.items()):
        print(f"  {source}: {n}")
    sample = collection.get(limit=2, include=["metadatas", "documents"])
    for i, cid in enumerate(sample.get("ids") or []):
        meta = sample["metadatas"][i]
        doc = (sample["documents"][i] or "")[:60]
        print(f"样例 {cid} | meta={meta}")
        print(f"         text={doc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 知识库离线建库（解析→切块→向量化→ChromaDB）")
    parser.add_argument("--reset", action="store_true", help="先清空集合再全量重建")
    parser.add_argument("--stats", action="store_true", help="只查看当前集合统计")
    args = parser.parse_args()
    if args.stats:
        show_stats()
        return
    ingest_all(reset=args.reset)
    show_stats()


if __name__ == "__main__":
    main()
