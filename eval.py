r"""检索对比评测脚本：G1 / G2 / G3 三组检索对比评测。

用法（在项目根目录）：
    .venv\Scripts\python.exe eval.py                 # 全量 20 题 × 3 组，写 eval/results.json 与 eval/report.md
    .venv\Scripts\python.exe eval.py --resume        # 续跑（跳过 results.json 中已完成的组×题）
    .venv\Scripts\python.exe eval.py --report        # 不调用模型，仅按已有 results.json 重新生成 report.md
    .venv\Scripts\python.exe eval.py --ids Q01,Q18 --output eval/results.smoke.json   # 调试用子集

口径见 docs/design.md §1.3 与 §9。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env", encoding="utf-8-sig")

from ingest import collection_name, get_client
from query import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_RERANK_CANDIDATE_K,
    DEFAULT_RERANK_TOP_K,
    DEFAULT_RRF_K,
    DEFAULT_VECTOR_WEIGHT,
    HybridRetriever,
    RerankRetriever,
    Retriever,
    VectorRetriever,
    answer_question,
    call_llm,
)

EVAL_DIR = ROOT / "eval"
QUESTIONS_PATH = EVAL_DIR / "questions.json"
RESULTS_PATH = EVAL_DIR / "results.json"
REPORT_PATH = EVAL_DIR / "report.md"

GROUP_SPECS = {
    "G1": {"label": "纯向量 Top5", "retriever": "VectorRetriever", "top_k": 5},
    "G2": {"label": "BM25 + 向量（加权 RRF k=60）Top5", "retriever": "HybridRetriever", "top_k": 5},
    "G3": {"label": "G2 Top20 + gte-rerank-v2 精排 Top5", "retriever": "RerankRetriever", "top_k": DEFAULT_RERANK_TOP_K},
}
REQUIRED_FIELDS = ("id", "question", "gold_answer", "gold_chunk_ids", "doc_type", "should_refuse")
JUDGE_PROMPT = """你是严格的评测员。请对照【标准答案】判断【模型回答】是否正确回答了【问题】。
只输出一行 JSON，不要输出其他任何内容：{"verdict": "correct 或 partial 或 wrong", "reason": "不超过30字的中文理由"}
判定口径：
- correct：与标准答案在事实要点上一致（措辞不同不扣分，补充无关紧要的细节不扣分）；
- partial：答对部分要点，但遗漏关键信息或夹带不准确表述；
- wrong：答错、答非所问、拒答或明显编造。"""


# ---------- 题库与校验 ----------

def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("questions.json 必须是非空数组")
    seen: set[str] = set()
    for q in data:
        missing = [f for f in REQUIRED_FIELDS if f not in q]
        if missing:
            raise ValueError(f"题目 {q.get('id', '?')} 缺少字段：{missing}")
        qid = str(q["id"])
        if qid in seen:
            raise ValueError(f"题号重复：{qid}")
        seen.add(qid)
        if not str(q["question"]).strip():
            raise ValueError(f"题目 {qid} 的 question 为空")
        if not isinstance(q["gold_chunk_ids"], list):
            raise ValueError(f"题目 {qid} 的 gold_chunk_ids 必须是数组")
    return data


def all_chunk_ids() -> set[str]:
    collection = get_client().get_collection(collection_name())
    data = collection.get(include=["metadatas"])
    ids: set[str] = set()
    for cid, meta in zip(data.get("ids") or [], data.get("metadatas") or []):
        meta = meta or {}
        ids.add(str(meta.get("chunk_id") or cid))
    return ids


def validate_questions(questions: list[dict], valid_ids: set[str]) -> list[str]:
    problems: list[str] = []
    for q in questions:
        qid = q["id"]
        gold = q.get("gold_chunk_ids") or []
        if q["should_refuse"]:
            if gold:
                problems.append(f"{qid} 是资料外题（should_refuse=true），gold_chunk_ids 应为空")
            continue
        if not gold:
            problems.append(f"{qid} 是资料内题，必须给出 gold_chunk_ids")
        for g in gold:
            if g not in valid_ids:
                problems.append(f"{qid} 的 gold_chunk_id 不在库中：{g}")
        if q.get("doc_type") not in ("paper", "note"):
            problems.append(f"{qid} 的 doc_type 必须是 paper 或 note")
        if not str(q.get("gold_answer", "")).strip():
            problems.append(f"{qid} 的 gold_answer 为空")
    return problems


# ---------- 判定与单题评测 ----------

def _parse_judge(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            verdict = str(data.get("verdict", "")).strip().lower()
            if verdict in ("correct", "partial", "wrong"):
                return {"verdict": verdict, "reason": str(data.get("reason", ""))[:80], "auto": True}
        except json.JSONDecodeError:
            pass
    return {"verdict": "unknown", "reason": f"判定输出无法解析：{raw[:60]}", "auto": True}


def judge_answer(question: str, gold_answer: str, answer: str) -> dict:
    """用 DeepSeek 对照 gold_answer 自动判定；失败重试 1 次，仍失败记 unknown。"""
    user = f"【问题】\n{question}\n\n【标准答案】\n{gold_answer}\n\n【模型回答】\n{answer}"
    messages = [
        {"role": "system", "content": JUDGE_PROMPT},
        {"role": "user", "content": user},
    ]
    last_err: Exception | None = None
    for _ in range(2):
        try:
            return _parse_judge(call_llm(messages))
        except Exception as exc:  # 网络/接口异常时重试一次
            last_err = exc
    return {"verdict": "unknown", "reason": f"判定调用失败：{last_err}"[:80], "auto": True}


def run_one(group: str, retriever: Retriever, q: dict, top_k: int) -> dict:
    result = answer_question(q["question"], retriever=retriever, top_k=top_k)
    retrieved = [c.chunk_id for c in result.retrieved]
    scores = [c.score for c in result.retrieved]
    gold = list(q.get("gold_chunk_ids") or [])
    hit: bool | None = None
    first_rank: int | None = None
    rr = 0.0
    if gold:
        hit = any(g in retrieved for g in gold)
        if hit:
            first_rank = min(retrieved.index(g) for g in gold if g in retrieved) + 1
            rr = round(1.0 / first_rank, 4)
    judge: dict | None = None
    if not q["should_refuse"]:
        if result.refused:
            judge = {"verdict": "wrong", "reason": "资料内题被拒答", "auto": True}
        else:
            judge = judge_answer(q["question"], q["gold_answer"], result.answer)
    return {
        "group": group,
        "id": q["id"],
        "question": q["question"],
        "search_query": result.search_query,
        "doc_type": q.get("doc_type"),
        "should_refuse": bool(q["should_refuse"]),
        "gold_chunk_ids": gold,
        "top_k": top_k,
        "retrieved_ids": retrieved,
        "retrieved_scores": scores,
        "hit": hit,
        "first_hit_rank": first_rank,
        "reciprocal_rank": rr,
        "answer": result.answer,
        "refused": bool(result.refused),
        "citations": list(result.citations),
        "invalid_citations": list(result.invalid_citations),
        "citation_missing": bool(result.citation_missing),
        "judge": judge,
        "human_verdict": None,
        "human_note": None,
    }


# ---------- 汇总与报告 ----------

def build_summary(records: list[dict], questions: list[dict], groups: list[str]) -> dict:
    summary: dict[str, dict] = {}
    for gid in groups:
        recs = {r["id"]: r for r in records if r["group"] == gid}
        if not all(q["id"] in recs for q in questions):
            continue  # 未跑完的组不写入汇总
        answers = [q for q in questions if not q["should_refuse"]]
        refusals = [q for q in questions if q["should_refuse"]]
        hits = sum(1 for q in answers if recs[q["id"]]["hit"])
        recall = hits / len(answers) if answers else 0.0
        mrr = sum(recs[q["id"]]["reciprocal_rank"] for q in answers) / len(answers) if answers else 0.0
        refused_answerable = sum(1 for q in answers if recs[q["id"]]["refused"])
        refused_refusal = sum(1 for q in refusals if recs[q["id"]]["refused"])
        verdicts = Counter(
            (recs[q["id"]].get("judge") or {}).get("verdict", "unknown") for q in answers
        )
        correct = verdicts.get("correct", 0)
        invalid = sum(len(recs[q["id"]].get("invalid_citations") or []) for q in questions)
        citation_missing = sum(1 for q in questions if recs[q["id"]].get("citation_missing"))
        summary[gid] = {
            "group": gid,
            "label": GROUP_SPECS[gid]["label"],
            "retriever": GROUP_SPECS[gid]["retriever"],
            "top_k": GROUP_SPECS[gid]["top_k"],
            "answerable_count": len(answers),
            "refusal_count": len(refusals),
            "recall": round(recall, 4),
            "recall_hits": hits,
            "mrr": round(mrr, 4),
            "refusal_accuracy": round(refused_refusal / len(refusals), 4) if refusals else 0.0,
            "false_refusal_rate": round(refused_answerable / len(answers), 4) if answers else 0.0,
            "answer_accuracy": round(correct / len(answers), 4) if answers else 0.0,
            "verdicts": {
                "correct": verdicts.get("correct", 0),
                "partial": verdicts.get("partial", 0),
                "wrong": verdicts.get("wrong", 0),
                "unknown": verdicts.get("unknown", 0),
            },
            "invalid_citations": invalid,
            "citation_missing": citation_missing,
        }
    return summary


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def summary_table_md(summary: dict) -> str:
    lines = [
        "| 组 | 检索方式 | 送入生成 | Recall@k | MRR | 拒答正确率 | 误拒率 | 答案准确率（正确/部分/错误） | 非法引用 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for gid in ("G1", "G2", "G3"):
        if gid not in summary:
            continue
        s = summary[gid]
        v = s["verdicts"]
        recall = s["recall_hits"] / s["answerable_count"] if s["answerable_count"] else 0.0
        accuracy = v["correct"] / s["answerable_count"] if s["answerable_count"] else 0.0
        lines.append(
            f"| {gid} | {GROUP_SPECS[gid]['label']} | Top{s['top_k']} | {_pct(recall)} ({s['recall_hits']}/{s['answerable_count']}) "
            f"| {s['mrr']:.4f} | {_pct(s['refusal_accuracy'])} | {_pct(s['false_refusal_rate'])} "
            f"| {_pct(accuracy)}（{v['correct']}/{v['partial']}/{v['wrong']}） | {s['invalid_citations']} |"
        )
    return "\n".join(lines)


def build_report_md(config: dict, summary: dict, records: list[dict], questions: list[dict]) -> str:
    gids = [g for g in ("G1", "G2", "G3") if g in summary]
    answerable = sum(1 for q in questions if not q["should_refuse"])
    refusals = len(questions) - answerable
    g2cfg = config["groups"]["G2"]
    g3cfg = config["groups"]["G3"]
    weight_note = (
        f"向量权重 {g2cfg.get('vector_weight', 0.5)}、BM25 权重 {g2cfg.get('bm25_weight', 0.5)}，"
        if "vector_weight" in g2cfg else ""
    )
    k_note = "、".join(f"{g} k={config['groups'][g]['top_k']}" for g in gids)
    lines: list[str] = [
        "# 检索对比评测报告（G1 / G2 / G3）",
        "",
        f"- 生成时间：{config['generated_at']}",
        f"- 题库：`eval/questions.json`，共 {config['question_count']} 题（资料内 {answerable} + 资料外 {refusals}）",
        f"- 查询改写：{config.get('query_rewrite', '未启用')}",
        f"- 向量模型：{config['embedding_model']}（{config['embedding_dim']} 维）；生成模型：{config['llm_model']}；精排模型：{g3cfg['rerank_model']}",
        f"- 切片：chunk_size={config['chunk_size']} 字符、overlap={config['chunk_overlap']}；集合 `{config['collection']}` 共 {config['chunk_count']} 条",
        f"- 融合口径：G2 使用固定权重 RRF（k={g2cfg['rrf_k']}，{weight_note}两路各取 Top{g2cfg['candidate_k']} 候选）；G3 对 G2 Top{g3cfg['candidate_k']} 精排取 Top{g3cfg['top_k']}",
        f"- 指标口径：Recall@k 与 MRR 只在资料内 {answerable} 题上计算，k 为各组送入生成的片段数（{k_note}）；答案准确率由 DeepSeek 对照标准答案自动判定（`results.json` 保留 `human_verdict` 供人工复核）",
        "",
        "## 1. 三组对比表",
        "",
        summary_table_md(summary),
        "",
        f"## 2. 分题检索明细（资料内 {answerable} 题，单元格为 gold 首个命中名次；✗ = 前 k 条未命中）",
        "",
    ]
    header = "| 题号 | 类型 | 问题 | " + " | ".join(f"{g} 名次" for g in gids) + " |"
    lines += [header, "|---" * (3 + len(gids)) + "|"]
    index: dict[tuple[str, str], dict] = {(r["group"], r["id"]): r for r in records}
    for q in questions:
        if q["should_refuse"]:
            continue
        cells = []
        for g in gids:
            r = index.get((g, q["id"]))
            if r is None:
                cells.append("—")
            elif r["hit"]:
                cells.append(str(r["first_hit_rank"]))
            else:
                cells.append("✗")
        question_cell = str(q["question"]).replace("|", "\\|")
        lines.append(f"| {q['id']} | {q['doc_type']} | {question_cell} | " + " | ".join(cells) + " |")

    lines += ["", "## 3. 资料外题拒答情况", "", "| 题号 | 问题 | " + " | ".join(gids) + " |", "|---" * (2 + len(gids)) + "|"]
    for q in questions:
        if not q["should_refuse"]:
            continue
        cells = []
        for g in gids:
            r = index.get((g, q["id"]))
            if r is None:
                cells.append("—")
            else:
                cells.append("拒答 ✓" if r["refused"] else "未拒答 ✗")
        lines.append(f"| {q['id']} | {q['question']} | " + " | ".join(cells) + " |")
    lines += ["", "> 逐题回答正文、引用、判定理由见 `eval/results.json`。", ""]
    return "\n".join(lines)


# ---------- 主流程 ----------

def build_retrievers() -> dict[str, Retriever]:
    g1 = VectorRetriever()
    g2 = HybridRetriever(vector=g1)
    g3 = RerankRetriever(base=g2)
    return {"G1": g1, "G2": g2, "G3": g3}


def build_config(questions: list[dict], groups: list[str], rerank_model: str) -> dict:
    collection = get_client().get_collection(collection_name())
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "embedding_model": os.getenv("EMBEDDING_MODEL", "").strip(),
        "embedding_dim": int(os.getenv("EMBEDDING_DIM", "0") or 0),
        "llm_model": os.getenv("DEEPSEEK_MODEL", "").strip(),
        "collection": collection_name(),
        "chunk_count": collection.count(),
        "chunk_size": 500,
        "chunk_overlap": 50,
        "question_count": len(questions),
        "questions_file": "eval/questions.json",
        "query_rewrite": "DeepSeek 关键词扩展（原问题 + 补充关键词，失败回退原问题）",
        "judge": "DeepSeek 自动对照 gold_answer 判定（正确/部分正确/错误），results.json 保留 human_verdict 人工复核位",
        "groups": {
            "G1": {"retriever": "VectorRetriever", "top_k": 5},
            "G2": {
                "retriever": "HybridRetriever",
                "fusion": "weighted RRF",
                "rrf_k": DEFAULT_RRF_K,
                "candidate_k": DEFAULT_CANDIDATE_K,
                "vector_weight": DEFAULT_VECTOR_WEIGHT,
                "bm25_weight": round(1.0 - DEFAULT_VECTOR_WEIGHT, 4),
                "top_k": 5,
            },
            "G3": {
                "retriever": "RerankRetriever",
                "base": "G2",
                "rerank_model": rerank_model,
                "candidate_k": DEFAULT_RERANK_CANDIDATE_K,
                "top_k": DEFAULT_RERANK_TOP_K,
            },
        },
    }


def save_results(path: Path, config: dict, records: list[dict], questions: list[dict], groups: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": config,
        "summary": build_summary(records, questions, groups),
        "records": records,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _record_brief(rec: dict) -> str:
    if rec["should_refuse"]:
        state = "正确拒答" if rec["refused"] else "未拒答"
    else:
        verdict = (rec.get("judge") or {}).get("verdict", "unknown")
        state = f"命中@{rec['first_hit_rank']}" if rec["hit"] else "未命中"
        state += f" 判定={verdict}"
        state += " 误拒答" if rec["refused"] else ""
    return f"[{rec['group']}] {rec['id']} {state} 引用={len(rec['citations'])}"


def main() -> int:
    parser = argparse.ArgumentParser(description="检索对比评测：G1/G2/G3 三组检索对比")
    parser.add_argument("--resume", action="store_true", help="跳过 results.json 中已完成的组×题")
    parser.add_argument("--report", action="store_true", help="不调用模型，仅按已有结果重新生成 report")
    parser.add_argument("--ids", default="", help="只跑指定题号，逗号分隔（调试用）")
    parser.add_argument("--groups", default="G1,G2,G3", help="要跑的组，逗号分隔（默认全部）")
    parser.add_argument("--output", default=str(RESULTS_PATH), help="结果 JSON 路径（默认 eval/results.json）")
    args = parser.parse_args()

    groups = [g.strip().upper() for g in args.groups.split(",") if g.strip()]
    unknown_groups = [g for g in groups if g not in GROUP_SPECS]
    if unknown_groups:
        parser.error(f"未知组：{unknown_groups}，可选 G1/G2/G3")
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = ROOT / output_path

    if args.report:
        if not output_path.exists():
            print(f"结果文件不存在：{output_path}", file=sys.stderr)
            return 1
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        questions = load_questions()
        summary = build_summary(payload.get("records") or [], questions, ["G1", "G2", "G3"])
        report_path = _report_path_for(output_path)
        report_path.write_text(build_report_md(payload["config"], summary, payload.get("records") or [], questions), encoding="utf-8")
        print(summary_table_md(summary))
        print(f"已生成报告：{report_path.relative_to(ROOT)}")
        return 0

    questions = load_questions()
    if args.ids.strip():
        wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
        known = {q["id"] for q in questions}
        unknown = sorted(wanted - known)
        if unknown:
            parser.error(f"未知题号：{unknown}")
        questions = [q for q in questions if q["id"] in wanted]

    problems = validate_questions(questions, all_chunk_ids())
    if problems:
        print("题库校验未通过：", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1

    records: list[dict] = []
    if args.resume and output_path.exists():
        try:
            old = json.loads(output_path.read_text(encoding="utf-8"))
            keep_ids = {q["id"] for q in questions}
            records = [r for r in old.get("records", []) if r.get("group") in groups and r.get("id") in keep_ids]
        except Exception as exc:
            print(f"[警告] 读取旧结果失败，按全新运行处理：{exc}")
    completed = {(r["group"], r["id"]) for r in records}
    total_pairs = len(questions) * len(groups)
    todo = total_pairs - len(completed)
    print(f"题库 {len(questions)} 题 × 组 {groups} = {total_pairs} 次；已完成 {len(completed)}，待跑 {todo}")

    retrievers = build_retrievers()
    rerank_model = getattr(retrievers["G3"], "model", "gte-rerank-v2")
    config = build_config(questions, groups, rerank_model)

    failed: list[str] = []
    for qi, q in enumerate(questions, start=1):
        for gid in groups:
            if (gid, q["id"]) in completed:
                continue
            try:
                rec = run_one(gid, retrievers[gid], q, GROUP_SPECS[gid]["top_k"])
            except Exception as exc:
                failed.append(f"{gid}/{q['id']}: {exc}")
                print(f"[失败] {gid} {q['id']}: {exc}", flush=True)
                continue
            records.append(rec)
            completed.add((gid, q["id"]))
            print(f"({qi}/{len(questions)}) {_record_brief(rec)}", flush=True)
            save_results(output_path, config, records, questions, groups)

    summary = build_summary(records, questions, [g for g in ("G1", "G2", "G3") if g in groups])
    save_results(output_path, config, records, questions, groups)
    report_path = _report_path_for(output_path)
    report_path.write_text(build_report_md(config, summary, records, questions), encoding="utf-8")

    print("\n" + summary_table_md(summary))
    print(f"\n结果：{output_path.relative_to(ROOT)}")
    print(f"报告：{report_path.relative_to(ROOT)}")
    if failed:
        print(f"\n有 {len(failed)} 次评测失败，可用 --resume 重试：")
        for f in failed:
            print("  - " + f)
        return 1
    return 0


def _report_path_for(output_path: Path) -> Path:
    if output_path.name == "results.json":
        return output_path.with_name("report.md")
    return output_path.with_name(output_path.stem + ".report.md")


if __name__ == "__main__":
    sys.exit(main())
