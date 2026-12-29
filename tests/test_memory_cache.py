"""Offline tests for cache recovery; no OpenRouter credentials required."""

import importlib
import json
import math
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
                           "embedding_model": memory_agent.EMBED_MODEL},
                          {"memory": [{"id": "a", "text": "x", "source": "kb.txt",
                                       "embedding": [1.0, float("nan")]}],
                           "kb_sha256": memory_agent.sha256(kb),
                           "embedding_model": memory_agent.EMBED_MODEL},
                          {"memory": [{"id": "a", "text": "x", "source": "kb.txt",
                                       "embedding": [1.0, 0.0]},
                                      {"id": "b", "text": "y", "source": "kb.txt",
                                       "embedding": [1.0]}],
                           "kb_sha256": memory_agent.sha256(kb),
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

    def test_vector_validator_rejects_invalid_numeric_values_and_dimensions(self):
        def chunk(vector, chunk_id="chunk-001"):
            return {"id": chunk_id, "text": "A valid chunk", "source": "kb.txt",
                    "embedding": vector}

        valid = [chunk([0.25, 0.75])]
        self.assertTrue(memory_agent._is_valid_memory(valid))

        invalid_memories = (
            [chunk([1.0, True])],
            [chunk([1.0, float("nan")])],
            [chunk([1.0, float("inf")])],
            [chunk([1.0, float("-inf")])],
            [chunk([1.0, 0.0]), chunk([1.0], "chunk-002")],
            [chunk([1.0, 0.0], "")],
            [chunk([1.0, 0.0]) , chunk([0.0, 1.0], "chunk-001")],
        )
        for memory in invalid_memories:
            with self.subTest(memory=memory):
                self.assertFalse(memory_agent._is_valid_memory(memory))


if __name__ == "__main__":
    unittest.main()
