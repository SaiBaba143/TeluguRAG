# Hierarchical Grantha / Chapter Metadata

The indexing pipeline now creates `storage/hierarchical_metadata.json` alongside
`storage/chunks.json` and `storage/faiss.index`.

For every Grantha and chapter, the metadata stores:

- A short Telugu summary
- Important keywords / named entities
- Chapter verse IDs and chunk counts

## Build

Run the normal indexing command:

```bash
python index_documents.py
```

When `GROQ_API_KEY` is available, indexing uses the configured Groq model to
write concise, source-grounded summaries once per chapter and once per Grantha.
These summaries are cached; they are not regenerated for every question. If the
API key is unavailable, indexing creates extractive fallback summaries and
keyword lists from the indexed text.

To force extractive metadata generation without LLM calls:

```powershell
$env:BUILD_HIERARCHICAL_METADATA_WITH_LLM="0"
python index_documents.py
```

## Query flow

For semantic and multi-hop retrieval, `HierarchicalMetadataRouter` embeds the
cached Grantha/chapter metadata once at application startup. Each question is
compared with these compact summaries to identify likely chapters. The hybrid
retriever then searches a candidate pool and applies the chapter scope when
there are enough candidates; otherwise it falls back to corpus-wide retrieval.

The summaries are routing hints only. They are never inserted as scriptural
proof and must not be used as the source of a generated answer. Answer context
continues to come from original shloka, translation, and commentary chunks.

After adding new scripture files or changing the parsed corpus, rerun
`python index_documents.py` to rebuild both the vector index and this metadata.
