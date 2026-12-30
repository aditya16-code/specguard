"""Demo-lite hybrid retrieval: BM25 + API embeddings, in-memory cosine.

Render free-tier variant of app/retrieval.py. No torch, no
sentence-transformers, no pgvector: embeddings come from the Gemini
API and vectors live in a small numpy array, so the whole process
stays well under the 512 MB limit. Public interface matches main:
hybrid_search(), rerank(), available_doc_ids(), reload_index(),
initialize(), last_timings.
"""
import hashlib
import os
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi

from app.ingestion import chunk_document, current_documents

load_dotenv()

STOPWORDS = {"what", "is", "the", "of", "a", "an", "in", "on", "for", "to", "and", "or"}
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "jina").strip().lower()
if EMBEDDING_PROVIDER == "jina":
    EMBEDDING_MODEL = os.getenv("JINA_EMBEDDING_MODEL", "jina-embeddings-v3")
    EMBEDDING_DIM = int(os.getenv("JINA_EMBEDDING_DIM", "1024"))
else:
    EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    EMBEDDING_DIM = int(os.getenv("GEMINI_EMBEDDING_DIM", "768"))
CACHE_PATH = Path(__file__).resolve().parent.parent / ".cache" / "embeddings.npz"

last_timings = {}
index_version = 0
_initialized = False
_gemini_client = None
_query_cache = {}


def tokenize(text):
    words = text.lower().replace("?", "").split()
    return [word for word in words if word not in STOPWORDS]


all_chunks = []
for doc in current_documents:
    all_chunks.extend(chunk_document(doc))

bm25 = BM25Okapi([tokenize(chunk["text"]) for chunk in all_chunks])
chunk_embeddings = np.zeros((0, EMBEDDING_DIM), dtype="float32")


def _client():
    global _gemini_client
    if _gemini_client is None:
        from google import genai
        _gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"), http_options={"timeout": 15000})
    return _gemini_client


def _normalize(vectors):
    vectors = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype("float32")


def _text_key(text):
    return hashlib.sha256(f"{EMBEDDING_MODEL}\n{text}".encode()).hexdigest()


def _load_disk_cache():
    if not CACHE_PATH.exists():
        return {}
    try:
        data = np.load(CACHE_PATH, allow_pickle=False)
        return {str(k): v for k, v in zip(data["keys"], data["vectors"])}
    except Exception as error:
        print("Embedding cache unreadable, ignoring:", error)
        return {}


def _save_disk_cache(cache):
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        keys = np.array(sorted(cache), dtype="U64")
        vectors = np.stack([cache[k] for k in keys]).astype("float32")
        np.savez_compressed(CACHE_PATH, keys=keys, vectors=vectors)
    except Exception as error:
        print("Embedding cache save failed:", error)


def _embed_batch_jina(batch):
    """One Jina embeddings call. Raises on failure (caller retries)."""
    import requests
    key = os.getenv("JINA_API_KEY")
    if not key:
        raise RuntimeError("JINA_API_KEY not set")
    response = requests.post(
        "https://api.jina.ai/v1/embeddings",
        json={"model": EMBEDDING_MODEL, "task": "text-matching",
              "dimensions": EMBEDDING_DIM, "input": batch},
        timeout=20,
        headers={"Authorization": f"Bearer {key}",
                 "Content-Type": "application/json"},
    )
    response.raise_for_status()
    data = sorted(response.json()["data"], key=lambda item: item["index"])
    return _normalize([item["embedding"] for item in data])


def embed_texts(texts):
    """Embed texts via API (Jina by default); L2-normalized float32 array.

    Chunk embeddings are cached on disk keyed by SHA-256 of
    model + text, so cold starts reuse vectors instead of burning
    free-tier embedding quota.
    """
    texts = list(texts)
    if not texts:
        return np.zeros((0, EMBEDDING_DIM), dtype="float32")
    cache = _load_disk_cache()
    missing = list(dict.fromkeys(t for t in texts if _text_key(t) not in cache))
    if missing:
        # Jina: generous free quota, no pacing needed. Gemini: max
        # 100 texts/batch and 100 requests/minute, so pace batches.
        batch_size = 100 if EMBEDDING_PROVIDER == "jina" else 50
        total_batches = (len(missing) + batch_size - 1) // batch_size
        for start in range(0, len(missing), batch_size):
            print(f"Embedding batch {start // batch_size + 1}/{total_batches}...", flush=True)
            batch = missing[start:start + batch_size]
            for attempt in range(3):
                try:
                    if EMBEDDING_PROVIDER == "jina":
                        vectors = _embed_batch_jina(batch)
                    else:
                        from google.genai import types
                        response = _client().models.embed_content(
                            model=EMBEDDING_MODEL,
                            contents=batch,
                            config=types.EmbedContentConfig(
                                output_dimensionality=EMBEDDING_DIM),
                        )
                        vectors = _normalize([e.values for e in response.embeddings])
                    break
                except Exception as error:
                    if "429" not in str(error) or attempt == 2:
                        raise
                    wait = 60 if len(missing) > 10 else 3
                    print(f"Embedding rate limit, waiting {wait}s...", flush=True)
                    time.sleep(wait)
            for text, vector in zip(batch, vectors):
                cache[_text_key(text)] = vector
            _save_disk_cache(cache)
            if EMBEDDING_PROVIDER != "jina" and start + batch_size < len(missing):
                time.sleep(31)
    return _normalize(np.stack([cache[_text_key(t)] for t in texts]))


def _embed_query(question):
    if question not in _query_cache:
        if len(_query_cache) > 256:
            _query_cache.clear()
        _query_cache[question] = embed_texts([question])[0]
    return _query_cache[question]


def initialize():
    """Warm the chunk embedding cache. Safe to call once at startup."""
    global chunk_embeddings, _initialized
    if _initialized:
        return True
    chunk_embeddings = embed_texts([c["text"] for c in all_chunks])
    _initialized = True
    return True


def available_doc_ids():
    return sorted({chunk["doc_id"] for chunk in all_chunks if chunk.get("doc_id")})


HINGLISH = {
    "chhutti": "leave", "bimari": "sick leave", "ghar": "work from home remote", "kaam": "work",
    "khana": "meal food", "kharcha": "expense claim", "aakhri": "deadline",
    "tareekh": "deadline date", "yatra": "travel", "bima": "insurance",
    "kahan": "where sent", "bheja": "sent", "saal": "annual year",
    "roz": "per day daily", "kitna": "how much limit", "kitni": "how many",
    "paisa": "fare amount", "pehle": "advance before", "din": "days",
    "aayega": "issued within", "mangni": "apply submit advance",
    "sakta": "allowed may", "sakte": "allowed may", "milta": "allowance entitled",
    "milti": "entitled days", "return": "product return window refund", "period": "window days", "seema": "window limit", "samay": "time window",
}


def expand_query(question):
    words = question.lower().replace("?", "").split()
    extra = [HINGLISH[w] for w in words if w in HINGLISH]
    return question + " " + " ".join(extra) if extra else question


def hybrid_search(question, top_k=20, chunks=None, embeddings=None, doc_id=None):
    """BM25 + cosine fused with RRF. doc_id filters before search."""
    start = time.time()
    question = expand_query(question)
    if chunks is None:
        initialize()
        if doc_id is not None:
            scoped = [i for i, c in enumerate(all_chunks) if c.get("doc_id") == doc_id]
            chunks = [all_chunks[i] for i in scoped]
            embeddings = chunk_embeddings[scoped] if scoped else chunk_embeddings[:0]
        else:
            chunks, embeddings = all_chunks, chunk_embeddings
    if not chunks:
        last_timings["retrieval_ms"] = round((time.time() - start) * 1000, 1)
        return []
    local_bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    bm25_scores = local_bm25.get_scores(tokenize(question))
    bm25_ranking = sorted(range(len(chunks)), key=lambda i: bm25_scores[i], reverse=True)
    cosine = embeddings @ _embed_query(question)
    vector_ranking = list(np.argsort(cosine)[::-1][:50])
    fused = {}
    for ranking in (bm25_ranking, vector_ranking):
        for rank, index in enumerate(ranking):
            fused[index] = fused.get(index, 0) + 1 / (60 + rank + 1)
    best = sorted(fused, key=lambda i: fused[i], reverse=True)[:top_k]
    last_timings["retrieval_ms"] = round((time.time() - start) * 1000, 1)
    return [(chunks[i], fused[i]) for i in best]


def _api_rerank(provider, question, candidates, top_k):
    import requests
    documents = [chunk["title"] + ": " + chunk["text"] for chunk, _ in candidates]
    if provider == "jina":
        url = "https://api.jina.ai/v1/rerank"
        key = os.getenv("JINA_API_KEY")
        body = {"model": "jina-reranker-v2-base-multilingual",
                "query": question, "documents": documents, "top_n": top_k}
    else:
        url = "https://api.cohere.com/v2/rerank"
        key = os.getenv("COHERE_API_KEY")
        body = {"model": "rerank-v3.5",
                "query": question, "documents": documents, "top_n": top_k}
    if not key:
        raise RuntimeError(f"{provider} API key not set")
    response = requests.post(
        url, json=body, timeout=10,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    response.raise_for_status()
    results = response.json()["results"]
    return [(candidates[item["index"]][0], float(item["relevance_score"]))
            for item in results[:top_k]]


def rerank(question, candidates, top_k=3):
    """API reranker if configured, else cosine similarity ranking.

    Scores are 0.0-1.0 in both paths; last_timings["rerank_backend"]
    records which scale generation must threshold against.
    """
    if not candidates:
        return []
    start = time.time()
    question = expand_query(question)
    provider = os.getenv("RERANK_PROVIDER", "none").strip().lower()
    ranked = None
    if provider in ("jina", "cohere"):
        try:
            ranked = _api_rerank(provider, question, candidates, top_k)
            last_timings["rerank_backend"] = provider
        except Exception as error:
            print(f"{provider} rerank failed, cosine fallback:", error)
    if ranked is None:
        q = _embed_query(question)
        scored = [(chunk, float(embed_texts([chunk["text"]])[0] @ q))
                  for chunk, _ in candidates]
        ranked = sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]
        last_timings["rerank_backend"] = "cosine_fallback"
    last_timings["rerank_ms"] = round((time.time() - start) * 1000, 1)
    return ranked


def reload_index():
    """Re-read documents and rebuild BM25 + embeddings live."""
    global all_chunks, bm25, chunk_embeddings, _initialized, index_version
    from app.ingestion import load_documents, select_current_documents
    docs = load_documents()
    digest = hashlib.sha256(
        "".join(sorted(d.get("body", "") for d in docs)).encode()
    ).hexdigest()
    if getattr(reload_index, "_digest", None) == digest:
        return False
    reload_index._digest = digest
    chunks = []
    for doc in select_current_documents(docs):
        chunks.extend(chunk_document(doc))
    all_chunks = chunks
    bm25 = BM25Okapi([tokenize(c["text"]) for c in all_chunks])
    chunk_embeddings = embed_texts([c["text"] for c in all_chunks])
    _query_cache.clear()
    _initialized = True
    index_version += 1
    return True
