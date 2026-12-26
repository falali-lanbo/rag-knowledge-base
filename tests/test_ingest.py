"""ingest.py 离线单元测试：切块、后缀校验、统计缓存与入库缓存失效。"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ingest


class SplitChunksTest(unittest.TestCase):
    def test_chunk_size_and_overlap(self):
        text = "a" * 1200
        pieces = ingest.split_chunks(text)
        self.assertEqual([len(p) for p in pieces], [500, 500, 300])
        self.assertEqual(pieces[1][:50], pieces[0][-50:])  # overlap=50
        self.assertEqual(pieces[2][:50], pieces[1][-50:])

    def test_short_text_single_chunk(self):
        self.assertEqual(ingest.split_chunks("  hello  "), ["hello"])

    def test_empty(self):
        self.assertEqual(ingest.split_chunks(""), [])


class SuffixTest(unittest.TestCase):
    def test_detect_doc_type(self):
        self.assertEqual(ingest.detect_doc_type(Path("a.PDF")), "paper")
        self.assertEqual(ingest.detect_doc_type(Path("a.md")), "note")
        self.assertEqual(ingest.detect_doc_type(Path("a.markdown")), "note")
        with self.assertRaises(ValueError):
            ingest.detect_doc_type(Path("a.docx"))

    def test_validate_suffix(self):
        ingest.validate_suffix(Path("a.pdf"), "paper")
        ingest.validate_suffix(Path("a.txt"), "note")
        with self.assertRaises(ValueError) as ctx:
            ingest.validate_suffix(Path("a.pdf"), "note")
        self.assertIn("笔记库只收", str(ctx.exception))
        with self.assertRaises(ValueError):
            ingest.validate_suffix(Path("a.pdf"), "video")


class BuildChunksTest(unittest.TestCase):
    def test_note_chunk_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "测试笔记.md"
            path.write_text("向量" * 60, encoding="utf-8")
            chunks = ingest.build_chunks(path, "note")
        self.assertEqual(len(chunks), 1)
        c = chunks[0]
        self.assertEqual(c.chunk_id, "note:测试笔记:0:0")
        self.assertEqual(c.doc_type, "note")
        self.assertEqual(c.source_name, "测试笔记.md")
        self.assertEqual(c.page_num, 0)
        self.assertEqual(
            set(c.metadata().keys()), {"chunk_id", "doc_type", "source_name", "page_num"}
        )


class _FakeCollection:
    def __init__(self):
        self.count_value = 2
        self.get_calls = 0
        self.upserts: list[dict] = []

    def count(self):
        return self.count_value

    def get(self, include=None):
        self.get_calls += 1
        return {
            "metadatas": [
                {"doc_type": "paper", "source_name": "a.pdf"},
                {"doc_type": "note", "source_name": "n.md"},
            ]
        }

    def upsert(self, **kwargs):
        self.upserts.append(kwargs)


class _FakeClient:
    def __init__(self, collection):
        self.collection = collection

    def list_collections(self):
        return ["rag_kb"]

    def get_collection(self, name):
        return self.collection


class StatsCacheTest(unittest.TestCase):
    def setUp(self):
        ingest.clear_stats_cache()
        self.collection = _FakeCollection()
        self.patches = [
            mock.patch.object(
                ingest, "get_client", return_value=_FakeClient(self.collection)
            ),
            mock.patch.object(ingest, "collection_name", return_value="rag_kb"),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        ingest.clear_stats_cache()

    def test_cached_by_name_and_count(self):
        first = ingest.get_stats()
        second = ingest.get_stats()
        self.assertEqual(self.collection.get_calls, 1)
        self.assertEqual(first["count"], 2)
        self.assertEqual(first["by_type"], {"paper": 1, "note": 1})
        self.assertEqual(second["by_source"], {"a.pdf": 1, "n.md": 1})

    def test_returns_copy(self):
        first = ingest.get_stats()
        first["by_type"]["paper"] = 99
        self.assertEqual(ingest.get_stats()["by_type"]["paper"], 1)

    def test_count_change_invalidates(self):
        ingest.get_stats()
        self.collection.count_value = 3
        ingest.get_stats()
        self.assertEqual(self.collection.get_calls, 2)

    def test_clear_cache_forces_reload(self):
        ingest.get_stats()
        ingest.clear_stats_cache()
        ingest.get_stats()
        self.assertEqual(self.collection.get_calls, 2)


class UpsertTest(unittest.TestCase):
    def setUp(self):
        ingest.clear_stats_cache()

    def tearDown(self):
        ingest.clear_stats_cache()

    def test_upsert_clears_stats_cache(self):
        ingest._STATS_CACHE[("rag_kb", 2)] = {
            "collection": "rag_kb",
            "count": 2,
            "by_type": {},
            "by_source": {},
        }
        col = _FakeCollection()
        chunks = [ingest.Chunk("note:a:0:0", "note", "a.md", 0, "内容")]
        written = ingest.upsert_chunks(col, chunks, embed_fn=lambda texts: [[0.0, 0.0] for _ in texts])
        self.assertEqual(written, 1)
        self.assertEqual(ingest._STATS_CACHE, {})
        self.assertEqual(col.upserts[0]["ids"], ["note:a:0:0"])
        self.assertEqual(col.upserts[0]["metadatas"][0]["page_num"], 0)

    def test_upsert_empty_noop(self):
        col = _FakeCollection()
        self.assertEqual(ingest.upsert_chunks(col, []), 0)
        self.assertEqual(col.upserts, [])


if __name__ == "__main__":
    unittest.main()
