"""Offline validation tests for cached vector-memory records."""

import importlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=object)}):
    memory_agent = importlib.import_module("memory_agent")


class MemoryValidationTests(unittest.TestCase):
    def test_accepts_consistent_finite_vectors_and_metadata(self):
        memory = [
            {"id": "chunk-001", "text": "Returns are accepted.", "source": "kb.txt",
             "embedding": [0.25, -0.5]},
            {"id": "chunk-002", "text": "Shipping is free.", "source": "kb.txt",
             "embedding": [0.1, 0.9]},
        ]
        self.assertTrue(memory_agent.valid_memory(memory))

    def test_rejects_empty_cache(self):
        self.assertFalse(memory_agent.valid_memory([]))

    def test_rejects_missing_or_blank_metadata(self):
        for field in ("id", "text", "source"):
            with self.subTest(field=field):
                item = {"id": "chunk-001", "text": "A fact.", "source": "kb.txt",
                        "embedding": [1.0, 0.0]}
                item[field] = " "
                self.assertFalse(memory_agent.valid_memory([item]))

    def test_rejects_inconsistent_vector_dimensions(self):
        memory = [
            {"id": "chunk-001", "text": "A.", "source": "kb.txt", "embedding": [1.0, 0.0]},
            {"id": "chunk-002", "text": "B.", "source": "kb.txt", "embedding": [1.0]},
        ]
        self.assertFalse(memory_agent.valid_memory(memory))

    def test_rejects_non_finite_and_boolean_values(self):
        for vector in ([float("nan"), 0.0], [float("inf"), 0.0], [True, 0.0]):
            with self.subTest(vector=vector):
                item = {"id": "chunk-001", "text": "A.", "source": "kb.txt",
                        "embedding": vector}
                self.assertFalse(memory_agent.valid_memory([item]))


if __name__ == "__main__":
    unittest.main()
