"""Build and query compact Grantha/chapter summaries for hierarchical retrieval.

Summaries are retrieval hints only. Final answers must always cite/rely on
original verse, translation, or commentary chunks.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


TELUGU_STOPWORDS = {
    "మరియు", "అని", "అది", "ఈ", "ఆ", "ఒక", "తో", "లో", "కు", "నుండి",
    "చేసి", "చేసిన", "అయిన", "అతడు", "ఆమె", "వారు", "వారి", "తన", "యొక్క",
    "కూడా", "కాని", "కావున", "అప్పుడు", "ఇట్లు", "అందు", "గల", "ఉన్న",
    "ఉంది", "ఉన్నారు", "చెప్పెను", "పలికెను", "శ్రీ", "ఓ", "నేను", "నీవు",
}


def _norm(value: Any) -> str:
    return str(value or "").strip()


def _content_for_group(chunks: list[dict]) -> str:
    """Use distinct translation/commentary content; avoid repeated headers/shlokas."""
    seen, parts = set(), []
    for item in chunks:
        kind = str(item.get("chunk_type", "")).lower()
        if kind not in {"translation", "commentary", "text", "general"}:
            continue
        body = str(item.get("text", "")).strip()
        if "\n\n" in body:
            body = body.split("\n\n", 1)[1].strip()
        if body and body not in seen:
            seen.add(body)
            parts.append(body)
    if not parts:
        for item in chunks:
            body = str(item.get("text", "")).strip()
            if body and body not in seen:
                seen.add(body)
                parts.append(body)
    return "\n".join(parts)


def _keywords(text: str, limit: int = 12) -> list[str]:
    tokens = re.findall(r"[\u0C00-\u0C7F]{2,}|[A-Za-z][A-Za-z0-9_-]{2,}", text or "")
    counts = Counter(t for t in tokens if t not in TELUGU_STOPWORDS)
    return [word for word, _ in counts.most_common(limit)]


def _fallback_summary(text: str, max_chars: int = 420) -> str:
    """Extractive fallback used when no LLM is available during indexing."""
    clean = re.sub(r"\s+", " ", text or "").strip()
    if len(clean) <= max_chars:
        return clean
    # Retain representative opening and ending material without inventing facts.
    first = clean[: max_chars - 100].rsplit(" ", 1)[0]
    tail = clean[-90:]
    return f"{first} … {tail}"


def _parse_json_object(response: str) -> dict | None:
    text = (response or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def _llm_summary(llm, label: str, content: str) -> tuple[str, list[str]] | None:
    if llm is None or not content.strip():
        return None
    prompt = f"""మీరు తెలుగు గ్రంథాల కోసం retrieval metadata తయారు చేస్తున్నారు.
క్రింది మూలపాఠ్యాన్ని మాత్రమే ఆధారంగా తీసుకోండి. ఊహలు లేదా బాహ్య జ్ఞానం చేర్చవద్దు.
{label}

పని:
- 2 నుండి 4 వాక్యాలలో, గరిష్ఠంగా 450 అక్షరాలలో సంక్షిప్త సారాంశం రాయండి.
- పాఠ్యంలో నిజంగా కనిపించే 6 నుండి 12 ముఖ్య పదాలు/పేర్లను keywords గా ఇవ్వండి.
- ఫలితాన్ని JSON రూపంలో మాత్రమే ఇవ్వండి: {{"summary":"...", "keywords":["...", ...]}}

మూలపాఠ్యం:
{content[:18000]}
"""
    try:
        data = _parse_json_object(llm.generate(prompt, temperature=0.1, max_tokens=350))
        if data and isinstance(data.get("summary"), str) and isinstance(data.get("keywords"), list):
            kws = [str(x).strip() for x in data["keywords"] if str(x).strip()]
            return data["summary"].strip()[:700], kws[:16]
    except Exception as exc:
        print(f"[Metadata] LLM summary fallback for {label}: {exc}")
    return None


def build_hierarchical_metadata(chunks: list[dict], output_path: str | Path,
                               llm=None) -> dict:
    """Create persistent Grantha and chapter summaries from indexed chunks."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    chapter_groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for chunk in chunks:
        grantha = _norm(chunk.get("grantha")) or _norm(chunk.get("source")) or "తెలియని గ్రంథం"
        chapter = _norm(chunk.get("chapter")) or "సాధారణం"
        grouped[grantha].append(chunk)
        chapter_groups[(grantha, chapter)].append(chunk)

    grantha_records = []
    for grantha, grantha_chunks in sorted(grouped.items()):
        chapters = []
        for (g_name, chapter), items in sorted(chapter_groups.items(), key=lambda x: (x[0][0], x[0][1])):
            if g_name != grantha:
                continue
            content = _content_for_group(items)
            generated = _llm_summary(llm, f"గ్రంథం: {grantha}\nఅధ్యాయం: {chapter}", content)
            summary, keywords = generated or (_fallback_summary(content), _keywords(content))
            verses = sorted({str(x.get("verse")) for x in items if x.get("verse")})
            chapters.append({
                "chapter": chapter,
                "summary": summary,
                "keywords": keywords,
                "verse_ids": verses,
                "chunk_count": len(items),
            })

        grantha_content = "\n".join(
            f"అధ్యాయం {c['chapter']}: {c['summary']} ముఖ్య పదాలు: {', '.join(c['keywords'])}"
            for c in chapters
        )
        generated = _llm_summary(llm, f"గ్రంథం: {grantha}", grantha_content)
        summary, keywords = generated or (_fallback_summary(grantha_content, 600), _keywords(grantha_content, 16))
        grantha_records.append({
            "grantha": grantha,
            "summary": summary,
            "keywords": keywords,
            "chapter_count": len(chapters),
            "chapters": chapters,
        })

    metadata = {
        "schema_version": 1,
        "description": "Retrieval-only summaries; source chunks remain the answer evidence.",
        "grantha": grantha_records,
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Metadata] Saved {len(grantha_records)} Grantha summaries and "
          f"{sum(len(g['chapters']) for g in grantha_records)} chapter summaries: {path}")
    return metadata


class HierarchicalMetadataRouter:
    """Embeds the cached summaries once and maps a query to likely chapters."""

    def __init__(self, metadata_path: str | Path, embedding_model,
                 min_grantha_score: float = 0.34, min_chapter_score: float = 0.36,
                 max_chapters: int = 3):
        self.metadata_path = Path(metadata_path)
        self.embedding_model = embedding_model
        self.min_grantha_score = min_grantha_score
        self.min_chapter_score = min_chapter_score
        self.max_chapters = max_chapters
        self.grantha_records = []
        self.chapter_records = []
        self.grantha_vectors = None
        self.chapter_vectors = None
        if not self.metadata_path.exists():
            print(f"[Metadata] Not found; hierarchical routing disabled: {self.metadata_path}")
            return
        data = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.grantha_records = data.get("grantha", [])
        for grantha in self.grantha_records:
            for chapter in grantha.get("chapters", []):
                self.chapter_records.append({
                    "grantha": grantha.get("grantha"),
                    "chapter": str(chapter.get("chapter")),
                    "summary": chapter.get("summary", ""),
                    "keywords": chapter.get("keywords", []),
                })
        if self.grantha_records:
            texts = [self._record_text(x) for x in self.grantha_records]
            self.grantha_vectors = self.embedding_model.embed_documents(texts)
        if self.chapter_records:
            texts = [self._record_text(x) for x in self.chapter_records]
            self.chapter_vectors = self.embedding_model.embed_documents(texts)
        print(f"[Metadata] Router ready: {len(self.grantha_records)} Grantha, "
              f"{len(self.chapter_records)} chapters")

    @staticmethod
    def _record_text(record: dict) -> str:
        return " ".join([
            str(record.get("grantha", "")), str(record.get("chapter", "")),
            str(record.get("summary", "")), " ".join(record.get("keywords", [])),
        ]).strip()

    def route(self, query: str) -> dict:
        if self.chapter_vectors is None or not self.chapter_records:
            return {"filters": None, "matches": [], "enabled": False}
        q = self.embedding_model.embed_query(query)[0]
        grantha_scores = []
        if self.grantha_vectors is not None:
            grantha_scores = (self.grantha_vectors @ q).tolist()
        selected_grantha = None
        if grantha_scores:
            best_g = max(range(len(grantha_scores)), key=lambda i: grantha_scores[i])
            if grantha_scores[best_g] >= self.min_grantha_score:
                selected_grantha = self.grantha_records[best_g].get("grantha")

        eligible = [
            (i, rec) for i, rec in enumerate(self.chapter_records)
            if selected_grantha is None or rec.get("grantha") == selected_grantha
        ]
        scored = [(float(self.chapter_vectors[i] @ q), rec) for i, rec in eligible]
        scored.sort(key=lambda x: x[0], reverse=True)
        matches = [
            {"grantha": rec.get("grantha"), "chapter": rec.get("chapter"), "score": score}
            for score, rec in scored[:self.max_chapters]
        ]
        if not matches or matches[0]["score"] < self.min_chapter_score:
            return {"filters": None, "matches": matches, "enabled": True}
        filters = [{"grantha": x["grantha"], "chapter": x["chapter"]} for x in matches]
        return {"filters": filters, "matches": matches, "enabled": True}
