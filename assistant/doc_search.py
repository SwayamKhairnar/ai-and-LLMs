import glob
import hashlib
import json
import os

import numpy as np

from assistant.client import client
from assistant.config import (
    CACHE_DIR,
    CACHE_META_PATH,
    CACHE_NPZ_PATH,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOCS_DIR,
    EMBED_MODEL,
)

# Each entry: {"source": str, "chunk_id": int, "text": str, "embedding": np.ndarray}
DOCUMENTS = []


# ==========================================
# 1. CHUNKING & HASHING
# ==========================================

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """Splits text into overlapping chunks on whitespace/newline boundaries."""
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        if end < text_len:
            split_at = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
            if split_at > start:
                end = split_at

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        start = max(end - overlap, start + 1)

    return chunks


def compute_file_fingerprint(raw_text: str) -> str:
    """Hashes content plus embedding/chunk settings so config changes invalidate cache."""
    payload = json.dumps(
        {
            "model": EMBED_MODEL,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "text": raw_text,
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ==========================================
# 2. EMBEDDING
# ==========================================

def get_embedding(text: str) -> np.ndarray:
    """Converts text into a float32 vector using Ollama."""
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text,
    )
    return np.array(response.data[0].embedding, dtype=np.float32)


# ==========================================
# 3. CACHE LOAD / SAVE
# ==========================================

def _load_cache():
    """Loads cached file hashes and chunk records if both cache files exist."""
    if not (os.path.exists(CACHE_META_PATH) and os.path.exists(CACHE_NPZ_PATH)):
        return {}, []

    try:
        with open(CACHE_META_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)

        npz = np.load(CACHE_NPZ_PATH)
        vectors = npz["embeddings"] if "embeddings" in npz else np.empty((0, 0), dtype=np.float32)

        files_meta = meta.get("files", {})
        chunks_meta = meta.get("chunks", [])

        if len(chunks_meta) != len(vectors):
            return {}, []

        records = []
        for item, vec in zip(chunks_meta, vectors):
            records.append(
                {
                    "source": item["source"],
                    "chunk_id": item["chunk_id"],
                    "text": item["text"],
                    "embedding": np.asarray(vec, dtype=np.float32),
                }
            )

        return files_meta, records
    except Exception as exc:
        print(f"[CACHE] Ignoring corrupt cache ({exc}); rebuilding.")
        return {}, []


def _save_cache(files_meta: dict, records: list):
    """Persists file fingerprints, chunk metadata, and embeddings to disk."""
    os.makedirs(CACHE_DIR, exist_ok=True)

    if records:
        matrix = np.vstack([r["embedding"] for r in records]).astype(np.float32)
    else:
        matrix = np.empty((0, 0), dtype=np.float32)

    np.savez_compressed(CACHE_NPZ_PATH, embeddings=matrix)

    chunks_meta = [
        {
            "source": r["source"],
            "chunk_id": r["chunk_id"],
            "text": r["text"],
        }
        for r in records
    ]

    with open(CACHE_META_PATH, "w", encoding="utf-8") as f:
        json.dump({"files": files_meta, "chunks": chunks_meta}, f, indent=2)


# ==========================================
# 4. INCREMENTAL INDEXING
# ==========================================

def load_and_embed_docs(folder: str = DOCS_DIR, force_rebuild: bool = False):
    """Loads .txt docs and only embeds new, modified, or config-changed files."""
    global DOCUMENTS

    if not os.path.isdir(folder):
        print(f"[ERROR] Folder '{folder}/' does not exist.")
        DOCUMENTS = []
        return

    txt_files = sorted(glob.glob(os.path.join(folder, "*.txt")))
    current_sources = {os.path.basename(p): p for p in txt_files}

    if force_rebuild:
        cached_files, cached_records = {}, []
    else:
        cached_files, cached_records = _load_cache()

    # Keep chunks only for files that still exist and haven't changed
    unchanged_sources = set()
    new_files_meta = {}
    files_to_embed = []

    for filename, filepath in current_sources.items():
        with open(filepath, "r", encoding="utf-8") as f:
            raw_text = f.read()

        fingerprint = compute_file_fingerprint(raw_text)
        prev_fp = cached_files.get(filename)

        if prev_fp == fingerprint:
            unchanged_sources.add(filename)
            new_files_meta[filename] = fingerprint
        else:
            files_to_embed.append((filename, raw_text, fingerprint))

    removed_sources = set(cached_files.keys()) - set(current_sources.keys())

    # Reuse existing vectors for unchanged files
    records = [r for r in cached_records if r["source"] in unchanged_sources]

    # Embed only changed or newly added files
    for filename, raw_text, fingerprint in files_to_embed:
        chunks = chunk_text(raw_text)
        if not chunks:
            print(f"  - Skipped empty file: {filename}")
            continue

        print(f"  - Embedding {filename} ({len(chunks)} chunks)...")
        for idx, chunk in enumerate(chunks, start=1):
            vec = get_embedding(f"search_document: {chunk}")
            records.append(
                {
                    "source": filename,
                    "chunk_id": idx,
                    "text": chunk,
                    "embedding": vec,
                }
            )

        new_files_meta[filename] = fingerprint

    # Save cache if anything changed (added, updated, or deleted)
    if files_to_embed or removed_sources or force_rebuild:
        _save_cache(new_files_meta, records)
        print(
            f"[CACHE] Updated ({len(files_to_embed)} re-embedded, "
            f"{len(removed_sources)} removed, {len(unchanged_sources)} reused)."
        )
    else:
        print(f"[CACHE] Hit! Reused all {len(records)} cached chunks.")

    DOCUMENTS = records


# ==========================================
# 5. RETRIEVAL
# ==========================================

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def search_docs(query: str, top_k: int = 3):
    """Returns the top_k matching chunks for a user query."""
    if not DOCUMENTS:
        load_and_embed_docs(DOCS_DIR)
    if not DOCUMENTS:
        return []

    query_vec = get_embedding(f"search_query: {query}")

    scored = []
    for doc in DOCUMENTS:
        score = cosine_similarity(query_vec, doc["embedding"])
        scored.append(
            {
                "source": doc["source"],
                "chunk_id": doc["chunk_id"],
                "score": round(score, 4),
                "text": doc["text"],
            }
        )

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def search_knowledge_base(query: str, top_k: int = 3):
    """Tool-friendly wrapper for your assistant's function map."""
    matches = search_docs(query, top_k=top_k)
    if not matches:
        return {"results": [], "note": "No matching documents found."}
    return {"results": matches}


# ==========================================
# 6. INTERACTIVE TESTER
# ==========================================

def test_search():
    load_and_embed_docs(DOCS_DIR)
    if not DOCUMENTS:
        return

    print("=== Chunked RAG Search Tester ===")
    print("Type a query to see top 3 chunks (or 'exit' to quit).\n")

    while True:
        query = input("Query: ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue

        matches = search_docs(query, top_k=3)
        print("\n--- Top 3 Matches ---")
        for rank, match in enumerate(matches, start=1):
            preview = match["text"].replace("\n", " ")
            print(
                f"\n#{rank} | Score: {match['score']:.4f} | "
                f"{match['source']} (chunk {match['chunk_id']})"
            )
            print(f"{preview}")
        print("\n" + "-" * 40 + "\n")


if __name__ == "__main__":
    test_search()
