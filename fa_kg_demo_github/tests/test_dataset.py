from __future__ import annotations

from pathlib import Path
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fa_kg.dataset_builder import load_jsonl  # noqa: E402
from fa_kg.settings import Settings  # noqa: E402


class SampleDatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = Settings()
        cls.objects = load_jsonl(cls.settings.objects_path)
        cls.edges = load_jsonl(cls.settings.edges_path)

    def test_sample_object_types_present(self):
        object_types = {obj["object_type"] for obj in self.objects}
        self.assertEqual(
            {"Chapter", "KnowledgePoint", "Theorem", "Example", "Question"},
            object_types,
        )

    def test_sample_size_is_intentionally_small(self):
        self.assertGreaterEqual(len(self.objects), 8)
        self.assertLessEqual(len(self.objects), 20)

    def test_belongs_to_exists_once(self):
        belongs_to = {}
        for edge in self.edges:
            if edge["relation_type"] == "BELONGS_TO":
                belongs_to.setdefault(edge["source_id"], 0)
                belongs_to[edge["source_id"]] += 1
        for obj in self.objects:
            if obj["object_type"] == "Chapter":
                continue
            self.assertEqual(belongs_to.get(obj["object_id"]), 1)

    def test_content_normalized_not_empty(self):
        for obj in self.objects:
            self.assertTrue(obj["content_normalized"])


if __name__ == "__main__":
    unittest.main()
