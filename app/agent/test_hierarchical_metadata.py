import json
import tempfile
import unittest
from pathlib import Path

from app.hierarchical_metadata import (
    HierarchicalMetadataRouter,
    build_hierarchical_metadata,
)


class FakeEmbeddingModel:
    def embed_documents(self, texts):
        import numpy as np
        vectors = []
        for text in texts:
            token = str(text)
            vectors.append([1.0, 0.0] if "కురుక్షేత్ర" in token else [0.0, 1.0])
        return np.asarray(vectors, dtype="float32")

    def embed_query(self, text):
        import numpy as np
        return np.asarray([[1.0, 0.0] if "కురుక్షేత్ర" in text else [0.0, 1.0]], dtype="float32")


class HierarchicalMetadataTests(unittest.TestCase):
    def test_builds_grantha_and_chapter_summaries(self):
        chunks = [
            {"grantha": "భగవద్గీత", "chapter": "1", "verse": "1.1",
             "chunk_type": "translation", "text": "కురుక్షేత్రంలో ధృతరాష్ట్రుడు సంజయుడిని ప్రశ్నించాడు."},
            {"grantha": "భగవద్గీత", "chapter": "1", "verse": "1.1",
             "chunk_type": "shloka", "text": "ధర్మ క్షేత్రే కురుక్షేత్రే"},
            {"grantha": "భగవద్గీత", "chapter": "2", "verse": "2.1",
             "chunk_type": "translation", "text": "అర్జునుడు శోకంతో కృష్ణునితో మాట్లాడాడు."},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hierarchical_metadata.json"
            result = build_hierarchical_metadata(chunks, path)
            self.assertTrue(path.exists())
            self.assertEqual(len(result["grantha"]), 1)
            self.assertEqual({x["chapter"] for x in result["grantha"][0]["chapters"]}, {"1", "2"})
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(saved["grantha"][0]["keywords"])

    def test_router_returns_relevant_chapter_scope(self):
        data = {
            "grantha": [{
                "grantha": "భగవద్గీత", "summary": "కురుక్షేత్ర యుద్ధం",
                "keywords": ["కురుక్షేత్ర"], "chapters": [
                    {"chapter": "1", "summary": "కురుక్షేత్రంలో ధృతరాష్ట్రుడు సంజయుడిని అడిగాడు.", "keywords": ["కురుక్షేత్ర"]},
                    {"chapter": "2", "summary": "అర్జునుని శోకం మరియు కృష్ణుని బోధన.", "keywords": ["అర్జునుడు"]},
                ]
            }]
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metadata.json"
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            router = HierarchicalMetadataRouter(
                path, FakeEmbeddingModel(), min_grantha_score=0.1, min_chapter_score=0.1
            )
            result = router.route("కురుక్షేత్రంలో ఏమి జరిగింది?")
            self.assertIsNotNone(result["filters"])
            self.assertEqual(result["filters"][0]["chapter"], "1")


if __name__ == "__main__":
    unittest.main()
