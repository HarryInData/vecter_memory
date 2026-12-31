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


    def test_embedding_response_is_sorted_by_input_index(self):
        rows = [
            SimpleNamespace(index=1, embedding=[0.0, 1.0]),
            SimpleNamespace(index=0, embedding=[1.0, 0.0]),
        ]
        client = SimpleNamespace(embeddings=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(data=rows)
        ))
        self.assertEqual(memory_agent.embed_texts(client, ["first", "second"]),
                         [[1.0, 0.0], [0.0, 1.0]])

    def test_incomplete_embedding_response_is_rejected(self):
        rows = [SimpleNamespace(index=0, embedding=[1.0, 0.0])]
        client = SimpleNamespace(embeddings=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(data=rows)
        ))
        with self.assertRaisesRegex(RuntimeError, "exactly one result per input text"):
            memory_agent.embed_texts(client, ["first", "second"])

    def test_duplicate_embedding_indices_are_rejected(self):
        rows = [
            SimpleNamespace(index=0, embedding=[1.0, 0.0]),
            SimpleNamespace(index=0, embedding=[0.0, 1.0]),
        ]
        client = SimpleNamespace(embeddings=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(data=rows)
        ))
        with self.assertRaisesRegex(RuntimeError, "exactly one result per input text"):
            memory_agent.embed_texts(client, ["first", "second"])


if __name__ == "__main__":
    unittest.main()
