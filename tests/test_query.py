"""query.py 离线单元测试：不访问 DeepSeek、百炼与 ChromaDB（全部使用桩对象 / mock）。"""
from __future__ import annotations

import io
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import query
from query import Chunk


def _chunk(cid: str, text: str = "正文", score: float = 0.0) -> Chunk:
    return Chunk(cid, "paper", "a.pdf", 1, text, score)


def _resp(text: str):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def _delta(text: str):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])


class _FakeCompletions:
    def __init__(self, effects):
        self.effects = list(effects)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        effect = self.effects.pop(0)
        if isinstance(effect, Exception):
            raise effect
        return effect


class _FakeLLMClient:
    def __init__(self, effects):
        self.completions = _FakeCompletions(effects)
        self.chat = SimpleNamespace(completions=self.completions)


class _StubRetriever:
    def __init__(self, chunks):
        self._chunks = chunks
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, query_text: str, top_k: int = 5):
        self.calls.append((query_text, top_k))
        return list(self._chunks[:top_k])


class _StubCollection:
    name = "unit_test_collection"

    def count(self):
        return 0


class _StubVector:
    def __init__(self, hits):
        self._hits = hits
        self.collection = _StubCollection()

    def retrieve(self, query_text: str, top_k: int = 5):
        return list(self._hits[:top_k])


class _StubBm25:
    def __init__(self, hits):
        self._hits = hits

    def search(self, query_text: str, top_k: int):
        return list(self._hits[:top_k])


class TokenizeTest(unittest.TestCase):
    def test_mixed_text(self):
        tokens = query._tokenize("RAGAS 评估 v2.0 in-batch 检索增强 的")
        self.assertIn("ragas", tokens)
        self.assertIn("v2.0", tokens)
        self.assertIn("in-batch", tokens)
        self.assertIn("评估", tokens)
        self.assertIn("检索", tokens)
        self.assertIn("索增", tokens)
        self.assertIn("增强", tokens)
        self.assertIn("的", tokens)

    def test_empty(self):
        self.assertEqual(query._tokenize(""), [])


class FinalizeAnswerTest(unittest.TestCase):
    def setUp(self):
        self.chunks = [_chunk("paper:a:1:0"), _chunk("paper:a:1:1")]

    def test_valid_citations_moved_deduped_and_invalid_removed(self):
        raw = "结论A[paper:a:1:0]。结论B[paper:a:1:1][paper:a:1:0]，编造[paper:x:9:9]"
        answer, cited, invalid, refused, missing = query._finalize_answer(raw, self.chunks)
        self.assertFalse(refused)
        self.assertFalse(missing)
        self.assertEqual(cited, ["paper:a:1:0", "paper:a:1:1"])
        self.assertEqual(invalid, ["paper:x:9:9"])
        self.assertTrue(answer.endswith("[paper:a:1:0][paper:a:1:1]"))
        self.assertNotIn("paper:x:9:9", answer)
        self.assertNotIn("[paper:", answer.split("\n\n")[0])

    def test_pure_refusal(self):
        raw = "根据现有资料无法回答该问题：资料中没有相关内容。"
        answer, cited, invalid, refused, missing = query._finalize_answer(raw, self.chunks)
        self.assertTrue(refused)
        self.assertEqual(cited, [])
        self.assertFalse(missing)
        self.assertIn("根据现有资料无法回答", answer)

    def test_refusal_opening_with_citation_is_cleared(self):
        # BC-008：整条拒答开篇但模型顺手带了引用 → 仍判拒答并清空引用
        raw = "根据现有资料无法回答该问题：资料未提及红烧肉的做法。[paper:a:1:0]"
        answer, cited, invalid, refused, missing = query._finalize_answer(raw, self.chunks)
        self.assertTrue(refused)
        self.assertEqual(cited, [])
        self.assertEqual(invalid, [])
        self.assertNotIn("[paper:", answer)

    def test_partial_answer_with_trailing_refusal_keeps_citations(self):
        # Q03 类：先给出带引用的部分回答，末尾用拒答标记说明缺失细节 → 不判整条拒答
        raw = (
            "根据现有资料，WikiEval 数据集的构建过程只能部分还原：先选取 50 个页面。"
            "后续细节根据现有资料无法回答。\n\n[paper:a:1:0]"
        )
        answer, cited, invalid, refused, missing = query._finalize_answer(raw, self.chunks)
        self.assertFalse(refused)
        self.assertFalse(missing)
        self.assertEqual(cited, ["paper:a:1:0"])
        self.assertTrue(answer.endswith("[paper:a:1:0]"))

    def test_no_citation_non_refusal_marks_missing(self):
        answer, cited, invalid, refused, missing = query._finalize_answer("RAGAS 有三个维度。", self.chunks)
        self.assertFalse(refused)
        self.assertTrue(missing)
        self.assertEqual(cited, [])

    def test_only_invalid_citation_marks_missing(self):
        answer, cited, invalid, refused, missing = query._finalize_answer(
            "答案[paper:x:9:9]", self.chunks
        )
        self.assertFalse(refused)
        self.assertEqual(invalid, ["paper:x:9:9"])
        self.assertTrue(missing)


class WeightedRrfFuseTest(unittest.TestCase):
    def test_scores_and_order(self):
        a, b, c = _chunk("paper:a:1:0"), _chunk("paper:a:1:1"), _chunk("paper:a:1:2")
        out = query._weighted_rrf_fuse([a, b], [b, c], weight=0.9, rrf_k=60, top_k=3)
        self.assertEqual([x.chunk_id for x in out], ["paper:a:1:1", "paper:a:1:0", "paper:a:1:2"])
        self.assertAlmostEqual(out[0].score, round(0.9 / 62 + 0.1 / 61, 6))
        self.assertAlmostEqual(out[1].score, round(0.9 / 61, 6))
        self.assertAlmostEqual(out[2].score, round(0.1 / 62, 6))

    def test_top_k_limit_and_tie_break(self):
        a, b = _chunk("paper:b:1:0"), _chunk("paper:a:1:0")
        out = query._weighted_rrf_fuse([a], [b], weight=0.5, rrf_k=60, top_k=1)
        self.assertEqual([x.chunk_id for x in out], ["paper:a:1:0"])  # 同分按 chunk_id 升序

    def test_weight_bounds(self):
        with self.assertRaises(ValueError):
            query._weighted_rrf_fuse([], [], weight=1.1, rrf_k=60, top_k=5)

    def test_weight_extremes(self):
        a, b = _chunk("paper:a:1:0"), _chunk("paper:a:1:1")
        vec_only = query._weighted_rrf_fuse([a, b], [b], weight=1.0, rrf_k=60, top_k=2)
        self.assertEqual([x.chunk_id for x in vec_only], ["paper:a:1:0", "paper:a:1:1"])
        bm25_only = query._weighted_rrf_fuse([a, b], [b], weight=0.0, rrf_k=60, top_k=2)
        # 权重为 0 的路不加分：BM25 命中的 b 排第一，向量路独有的 a 以 0 分保留在后
        self.assertEqual([x.chunk_id for x in bm25_only], ["paper:a:1:1", "paper:a:1:0"])
        self.assertEqual(bm25_only[1].score, 0.0)


class HybridRetrieverTest(unittest.TestCase):
    def tearDown(self):
        query.clear_bm25_cache()

    def test_retrieve_uses_weighted_fuse(self):
        a, b, c = _chunk("paper:a:1:0"), _chunk("paper:a:1:1"), _chunk("paper:a:1:2")
        h = query.HybridRetriever(vector=_StubVector([a, b]), weight=0.9, candidate_k=50)
        h._bm25 = _StubBm25([b, c])
        out = h.retrieve("问题", 3)
        self.assertEqual([x.chunk_id for x in out], ["paper:a:1:1", "paper:a:1:0", "paper:a:1:2"])

    def test_invalid_weight(self):
        with self.assertRaises(ValueError):
            query.HybridRetriever(vector=_StubVector([]), weight=1.5)


class RerankRetrieverTest(unittest.TestCase):
    def _make_reranker(self, base_chunks):
        base = _StubRetriever(base_chunks)
        rr = query.RerankRetriever(base=base)
        return rr, base

    def test_sort_dedup_and_fill(self):
        chunks = [_chunk(f"paper:a:1:{i}") for i in range(6)]
        rr, base = self._make_reranker(chunks)
        rr._call_rerank = lambda q, docs, top_n: [
            {"index": 3, "relevance_score": 0.9},
            {"index": 1, "relevance_score": 0.8},
            {"index": 3, "relevance_score": 0.7},
            {"index": 99, "relevance_score": 0.5},
        ]
        out = rr.retrieve("问题", 3)
        self.assertEqual([x.chunk_id for x in out], ["paper:a:1:3", "paper:a:1:1", "paper:a:1:0"])
        self.assertEqual(base.calls, [("问题", 20)])  # 候选池默认 Top20

    def test_empty_candidates(self):
        rr, base = self._make_reranker([])
        self.assertEqual(rr.retrieve("问题", 5), [])
        self.assertEqual(base.calls, [("问题", 20)])


class SearchQueryTest(unittest.TestCase):
    def setUp(self):
        query._expand_query_cached.cache_clear()

    def tearDown(self):
        query._expand_query_cached.cache_clear()

    def test_disabled_returns_question(self):
        self.assertEqual(query.build_search_query("  原问题  ", enabled=False), "原问题")

    def test_enabled_appends_keywords(self):
        with mock.patch.object(query, "call_llm", return_value='"RAGAS faithfulness"') as m:
            out = query.build_search_query("问题")
        self.assertEqual(out, "问题 RAGAS faithfulness")
        self.assertEqual(m.call_count, 1)

    def test_expansion_cached(self):
        with mock.patch.object(query, "call_llm", return_value="kw") as m:
            self.assertEqual(query.build_search_query("同一问题"), "同一问题 kw")
            self.assertEqual(query.build_search_query("同一问题"), "同一问题 kw")
        self.assertEqual(m.call_count, 1)

    def test_failure_falls_back_to_question(self):
        with mock.patch.object(query, "call_llm", side_effect=RuntimeError("boom")), mock.patch.object(
            query.sys, "stderr", io.StringIO()
        ) as fake_err:
            out = query.build_search_query("问题")
        self.assertEqual(out, "问题")
        self.assertIn("查询扩展失败", fake_err.getvalue())


class BuildRetrieverTest(unittest.TestCase):
    def test_default_is_g3(self):
        with mock.patch.object(query, "VectorRetriever") as v, mock.patch.object(
            query, "HybridRetriever"
        ) as h, mock.patch.object(query, "RerankRetriever") as r:
            self.assertIs(query.build_retriever("g1"), v.return_value)
            self.assertIs(query.build_retriever("g2"), h.return_value)
            self.assertIs(query.build_retriever("g3"), r.return_value)
            self.assertIs(query.build_retriever(), r.return_value)

    def test_unknown_choice(self):
        with self.assertRaises(ValueError):
            query.build_retriever("g9")


class LLMClientTest(unittest.TestCase):
    ENV = {
        "DEEPSEEK_API_KEY": "sk-test",
        "DEEPSEEK_BASE_URL": "https://example.test",
        "DEEPSEEK_MODEL": "deepseek-chat",
    }

    def setUp(self):
        query._llm_client.cache_clear()

    def tearDown(self):
        query._llm_client.cache_clear()

    def test_client_reused_for_same_config(self):
        with mock.patch.dict(os.environ, self.ENV), mock.patch.object(
            query, "OpenAI", side_effect=[object(), object()]
        ) as openai_cls:
            c1 = query._get_llm_client()
            c2 = query._get_llm_client()
        self.assertIs(c1, c2)
        self.assertEqual(openai_cls.call_count, 1)

    def test_call_llm_retries_then_succeeds(self):
        fake = _FakeLLMClient([TimeoutError("t1"), _resp("  答案  ")])
        with mock.patch.dict(os.environ, self.ENV), mock.patch.object(
            query, "_llm_client", return_value=fake
        ), mock.patch.object(query.time, "sleep") as sleep:
            out = query.call_llm([{"role": "user", "content": "hi"}])
        self.assertEqual(out, "答案")
        self.assertEqual(len(fake.chat.completions.calls), 2)
        sleep.assert_called_once()

    def test_call_llm_exhausts_retries(self):
        fake = _FakeLLMClient([TimeoutError("t1"), TimeoutError("t2"), TimeoutError("t3")])
        with mock.patch.dict(os.environ, self.ENV), mock.patch.object(
            query, "_llm_client", return_value=fake
        ), mock.patch.object(query.time, "sleep") as sleep:
            with self.assertRaises(RuntimeError) as ctx:
                query.call_llm([{"role": "user", "content": "hi"}])
        self.assertIn("连续 3 次失败", str(ctx.exception))
        self.assertEqual(len(fake.chat.completions.calls), 3)
        self.assertEqual(sleep.call_count, 2)

    def test_call_llm_auth_error_not_retried(self):
        err = RuntimeError("unauthorized")
        err.status_code = 401
        fake = _FakeLLMClient([err])
        with mock.patch.dict(os.environ, self.ENV), mock.patch.object(
            query, "_llm_client", return_value=fake
        ), mock.patch.object(query.time, "sleep") as sleep:
            with self.assertRaises(RuntimeError) as ctx:
                query.call_llm([{"role": "user", "content": "hi"}])
        self.assertIn("被拒绝", str(ctx.exception))
        self.assertEqual(len(fake.chat.completions.calls), 1)
        sleep.assert_not_called()

    def test_stream_retries_before_any_delta(self):
        fake = _FakeLLMClient([TimeoutError("t1"), [_delta("你"), _delta("好")]])
        with mock.patch.dict(os.environ, self.ENV), mock.patch.object(
            query, "_llm_client", return_value=fake
        ), mock.patch.object(query.time, "sleep") as sleep:
            out = list(query.call_llm_stream([{"role": "user", "content": "hi"}]))
        self.assertEqual(out, ["你", "好"])
        self.assertEqual(len(fake.chat.completions.calls), 2)
        self.assertEqual(sleep.call_count, 1)

    def test_stream_does_not_retry_after_partial_output(self):
        def failing_stream():
            yield _delta("部分")
            raise TimeoutError("mid-stream")

        fake = _FakeLLMClient([failing_stream()])
        with mock.patch.dict(os.environ, self.ENV), mock.patch.object(
            query, "_llm_client", return_value=fake
        ), mock.patch.object(query.time, "sleep") as sleep:
            with self.assertRaises(RuntimeError) as ctx:
                list(query.call_llm_stream([{"role": "user", "content": "hi"}]))
        self.assertIn("流式生成中断", str(ctx.exception))
        self.assertEqual(len(fake.chat.completions.calls), 1)
        sleep.assert_not_called()


class AnswerStreamTest(unittest.TestCase):
    def test_stream_events_and_final_result(self):
        chunk = _chunk("paper:a:1:0")
        retriever = _StubRetriever([chunk])
        with mock.patch.object(query, "call_llm_stream", return_value=iter(["你好", "[paper:a:1:0]"])):
            events = list(
                query.answer_question_stream("问题", retriever=retriever, top_k=5, rewrite=False)
            )
        kinds = [k for k, _ in events]
        self.assertEqual(kinds, ["search_query", "chunks", "delta", "delta", "result"])
        result = events[-1][1]
        self.assertEqual([c.chunk_id for c in result.citation_chunks], ["paper:a:1:0"])
        self.assertFalse(result.refused)
        self.assertEqual(result.search_query, "问题")

    def test_stream_empty_retrieval_refuses(self):
        retriever = _StubRetriever([])
        events = list(query.answer_question_stream("问题", retriever=retriever, rewrite=False))
        self.assertEqual([k for k, _ in events], ["search_query", "chunks", "result"])
        result = events[-1][1]
        self.assertTrue(result.refused)
        self.assertEqual(result.citations, [])


if __name__ == "__main__":
    unittest.main()
