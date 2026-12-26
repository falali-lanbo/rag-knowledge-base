"""embedding.py 离线单元测试：客户端复用。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import embedding


class EmbeddingClientTest(unittest.TestCase):
    def setUp(self):
        embedding._get_client.cache_clear()

    def tearDown(self):
        embedding._get_client.cache_clear()

    def test_client_reused_by_key_and_base_url(self):
        with mock.patch.object(embedding, "OpenAI", side_effect=[object(), object()]) as openai_cls:
            c1 = embedding._get_client("sk-a", "https://example.test")
            c2 = embedding._get_client("sk-a", "https://example.test")
            c3 = embedding._get_client("sk-b", "https://example.test")
        self.assertIs(c1, c2)
        self.assertIsNot(c1, c3)
        self.assertEqual(openai_cls.call_count, 2)


if __name__ == "__main__":
    unittest.main()
