"""
Structure-aware context expansion.

The retriever works on chunks, but the knowledge unit for scripture is
usually larger: a verse record can contain shloka + translation +
commentary.  This component reconnects retrieved chunks using metadata.

No question-specific rules are used here.
"""

from collections import OrderedDict
from typing import Dict, List, Any


class ContextBuilder:
    def __init__(self, all_chunks=None):
        # Optional complete chunk list.  If supplied, expansion can recover
        # sibling chunks that were not in the rerank top-k.
        self.all_chunks = all_chunks or []

        self.by_key = {}
        for chunk in self.all_chunks:
            key = self._logical_key(chunk)
            if key is not None:
                self.by_key.setdefault(key, []).append(chunk)

    @staticmethod
    def _logical_key(chunk: Dict[str, Any]):
        grantha = chunk.get("grantha")
        chapter = chunk.get("chapter")
        verse = chunk.get("verse")

        if grantha is None or chapter is None or verse is None:
            return None

        return (str(grantha), str(chapter), str(verse))

    def expand(self, reranked_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Expand each retrieved hit to its logical verse/document unit.

        If complete chunk metadata is unavailable, the original hit is
        retained. Duplicate chunks are removed while preserving order.
        """
        output = OrderedDict()

        for hit in reranked_results:
            key = self._logical_key(hit)

            if key is None or not self.by_key:
                output[hit.get("chunk_id", id(hit))] = hit
                continue

            siblings = self.by_key.get(key, [])
            if not siblings:
                output[hit.get("chunk_id", id(hit))] = hit
                continue

            for sibling in siblings:
                chunk_id = sibling.get("chunk_id", id(sibling))
                output[chunk_id] = dict(sibling)

        return list(output.values())

    def merge_task_results(self, task_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Merge expanded contexts from multiple search tasks.

        Order is task order, then expansion order.  Duplicate chunk IDs
        are retained only once.
        """
        output = OrderedDict()

        for task_result in task_results:
            # SearchExecutor currently exposes the expanded chunks as
            # `results`; older callers may use `expanded`.
            chunks = task_result.get("expanded")
            if chunks is None:
                chunks = task_result.get("results", [])

            for chunk in chunks:
                chunk_id = chunk.get("chunk_id", id(chunk))
                output[chunk_id] = chunk

        return list(output.values())

    @staticmethod
    def format_context(chunks: List[Dict[str, Any]]) -> str:
        """
        Convert chunks into deterministic LLM context.
        """
        blocks = []

        for chunk in chunks:
            header = []

            if chunk.get("grantha"):
                header.append(f"గ్రంథం: {chunk['grantha']}")
            if chunk.get("chapter"):
                header.append(f"అధ్యాయం: {chunk['chapter']}")
            if chunk.get("verse"):
                header.append(f"శ్లోకం: {chunk['verse']}")
            if chunk.get("chunk_type"):
                header.append(f"రకం: {chunk['chunk_type']}")
            if chunk.get("speaker"):
                header.append(f"వక్త: {chunk['speaker']}")

            text = chunk.get("text", "").strip()
            blocks.append("\n".join(header) + "\n\n" + text)

        return "\n\n---\n\n".join(blocks)
