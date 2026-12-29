"""Offline tests for cache recovery; no OpenRouter credentials required."""

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=object)}):
    memory_agent = importlib.import_module("memory_agent")


class MemoryCacheTests(unittest.TestCase):
    def test_invalid_cache_shape_is_rebuilt(self):
        with tempfile.TemporaryDirectory() as directory:
            kb = Path(directory) / "kb.txt"
            cache = Path(directory) / "memory.json"
            kb.write_text("Shipping is free.", encoding="utf-8")
            for saved in ([], {"memory": "bad", "kb_sha256": memory_agent.sha256(kb),
                               "embedding_model": memory_agent.EMBED_MODEL},
                          {"memory": [{"text": "incomplete"}], "kb_sha256": memory_agent.sha256(kb),
                           "embedding_model": memory_agent.EMBED_MODEL}):
                with self.subTest(saved=saved):
                    cache.write_text(json.dumps(saved), encoding="utf-8")
                    with patch.object(memory_agent, "KB_PATH", kb), \
                            patch.object(memory_agent, "MEMORY_PATH", cache), \
                            patch.object(memory_agent, "embed_texts", return_value=[[1.0, 0.0]]):
                        result = memory_agent.load_or_build_memory(None)
                    self.assertEqual(result[0]["text"], "Shipping is free.")
                    self.assertIsInstance(json.loads(cache.read_text(encoding="utf-8"))["memory"], list)

    def test_current_cache_is_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            kb = Path(directory) / "kb.txt"
            cache = Path(directory) / "memory.json"
            kb.write_text("Shipping is free.", encoding="utf-8")
            chunks = [{"id": "chunk-001", "text": "Shipping is free.",
                       "source": "kb.txt", "embedding": [1.0, 0.0]}]
            cache.write_text(json.dumps({"kb_sha256": memory_agent.sha256(kb),
                                         "embedding_model": memory_agent.EMBED_MODEL,
                                         "memory": chunks}), encoding="utf-8")
            with patch.object(memory_agent, "KB_PATH", kb), \
                    patch.object(memory_agent, "MEMORY_PATH", cache), \
                    patch.object(memory_agent, "embed_texts", side_effect=AssertionError("unexpected API call")):
                self.assertEqual(memory_agent.load_or_build_memory(None), chunks)


    def test_cosine_similarity_returns_expected_score(self):
        self.assertAlmostEqual(memory_agent.cosine_similarity([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(memory_agent.cosine_similarity([1, 0], [0, 1]), 0.0)

    def test_cosine_similarity_rejects_invalid_vectors(self):
        invalid_vectors = ([], [True, 0], [1, float("nan")], [1, float("inf")], ["1", 0])
        for vector in invalid_vectors:
            with self.subTest(vector=vector):
                with self.assertRaises(ValueError):
                    memory_agent.cosine_similarity(vector, [1, 0])

    def test_cosine_similarity_rejects_dimension_mismatch(self):
        with self.assertRaisesRegex(ValueError, "dimensions do not match"):
            memory_agent.cosine_similarity([1, 0], [1, 0, 0])


if __name__ == "__main__":
    unittest.main()
