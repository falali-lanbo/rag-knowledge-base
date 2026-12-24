r"""Streamlit 界面：论文库 / 笔记库上传自动打标签入库 → 聊天问答 → 引用展示。

运行（项目根目录）：
    .venv\Scripts\python.exe -m streamlit run app.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import streamlit as st

from ingest import (
    NOTES_DIR,
    PAPERS_DIR,
    get_stats,
    ingest_file,
    validate_suffix,
)
from query import VectorRetriever, answer_question, format_citation

TOP_K = 5
MAX_UPLOAD_MB = 50


def _save_uploaded_file(uploaded, target_dir: Path, doc_type: str) -> tuple[Path, bool]:
    """校验后缀（统一走 ingest.validate_suffix）并保存上传文件；不覆盖 data/raw 中已有原始文件。"""
    original_name = Path(uploaded.name).name
    validate_suffix(Path(original_name), doc_type)
    data = uploaded.getvalue()
    if not data:
        raise ValueError(f"文件为空：{original_name}")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"文件超过 {MAX_UPLOAD_MB} MB 上限：{original_name}")
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / original_name
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != hashlib.sha256(data).hexdigest():
            raise ValueError(
                f"data/raw 中已存在同名但内容不同的文件“{original_name}”，为保护原始文件不覆盖，请改名后上传"
            )
        return target, True
    target.write_bytes(data)
    return target, False


def _handle_uploads(uploaded_files, target_dir: Path, doc_type: str) -> None:
    """把上传文件落盘到 data/raw 并入库；doc_type 由上传入口决定（自动打标签）。"""
    for uploaded in uploaded_files:
        try:
            path, reused = _save_uploaded_file(uploaded, target_dir, doc_type)
            with st.spinner(f"正在入库 {path.name} …"):
                n_chunks = ingest_file(path, doc_type)
            if n_chunks == 0:
                st.warning(f"{path.name} 未提取到文本，未入库")
                continue
            st.session_state.pop("retriever", None)
            note = "（与已有原件内容一致，已复用并重新入库）" if reused else ""
            st.success(f"已入库 {path.name}：{n_chunks} 个切片，doc_type={doc_type}{note}")
        except Exception as exc:
            st.error(f"入库失败：{exc}")


def _get_retriever() -> VectorRetriever:
    if "retriever" not in st.session_state:
        st.session_state.retriever = VectorRetriever()
    return st.session_state.retriever


def _render_assistant(msg: dict) -> None:
    st.markdown(msg["content"])
    if msg.get("refused"):
        st.caption("拒答：现有资料中没有足够依据，未引用任何切片。")
        return
    citations = msg.get("citations") or []
    if citations:
        with st.expander(f"引用来源（{len(citations)}）", expanded=True):
            for citation in citations:
                st.markdown(f"- {citation}")
    if msg.get("invalid"):
        st.caption(f"已剔除检索结果中不存在的引用：{msg['invalid']}")
    if msg.get("missing"):
        st.caption("提示：模型未标注任何合法引用，系统未做兜底，请人工核对答案依据。")


def main() -> None:
    st.set_page_config(page_title="RAG 知识库问答助手", page_icon="📚", layout="wide")

    with st.sidebar:
        st.title("📚 RAG 知识库")
        st.caption("学术论文 + 个人笔记 · 带引用溯源的问答")

        st.subheader("论文库上传")
        st.caption("仅支持 .pdf · 自动打标签 doc_type=paper")
        paper_files = st.file_uploader("选择论文 PDF", type=["pdf"], accept_multiple_files=True, key="paper_uploader")
        if st.button("保存并入库（论文）", key="ingest_papers", disabled=not paper_files):
            _handle_uploads(paper_files, PAPERS_DIR, "paper")

        st.divider()
        st.subheader("笔记库上传")
        st.caption("仅支持 .txt / .md / .markdown · 自动打标签 doc_type=note")
        note_files = st.file_uploader("选择笔记文件", type=["txt", "md", "markdown"], accept_multiple_files=True, key="note_uploader")
        if st.button("保存并入库（笔记）", key="ingest_notes", disabled=not note_files):
            _handle_uploads(note_files, NOTES_DIR, "note")

        st.divider()
        st.subheader("知识库概况")
        stats = get_stats()
        c1, c2 = st.columns(2)
        c1.metric("切片总数", stats["count"])
        c2.metric("来源文件", len(stats["by_source"]))
        st.caption(f"论文切片 {stats['by_type'].get('paper', 0)} · 笔记切片 {stats['by_type'].get('note', 0)}")
        with st.expander("查看来源明细"):
            if stats["by_source"]:
                for source, n in stats["by_source"].items():
                    st.write(f"- {source}：{n} 块")
            else:
                st.write("（知识库为空，请先上传资料）")

    st.title("RAG 知识库问答助手")
    st.caption("只依据检索到的论文与笔记作答；资料不足会明确拒答；答案末尾标注 [chunk_id] 引用。")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                _render_assistant(msg)
            else:
                st.markdown(msg["content"])

    question = st.chat_input("向论文库与笔记库提问…")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        result = None
        try:
            with st.spinner("正在检索资料并生成回答…"):
                result = answer_question(question, retriever=_get_retriever(), top_k=TOP_K)
        except Exception as exc:
            st.error(f"问答失败：{exc}")
        if result is not None:
            msg = {
                "role": "assistant",
                "content": result.answer,
                "refused": result.refused,
                "citations": [format_citation(c) for c in result.citation_chunks],
                "invalid": result.invalid_citations,
                "missing": result.citation_missing,
            }
            st.session_state.messages.append(msg)
            _render_assistant(msg)


if __name__ == "__main__":
    main()
