"""Hybrid retrieval: BM25 + pgvector search fused with RRF, then reranking.

Importing this module does not touch the database. Call initialize() once
at startup (FastAPI lifespan does this) to sync chunks into pgvector.
If the database is unavailable, vector search falls back to in-memory
cosine similarity so tests and CI can run without Postgres.
"""
import os
import time

import numpy as np
import psycopg
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.ingestion import chunk_document, current_documents

load_dotenv()

STOPWORDS = {"what", "is", "the", "of", "a", "an", "in", "on", "for", "to", "and", "or"}

_pool = None
_initialized = False
last_timings = {}


def tokenize(text):
    words = text.lower().replace("?", "").split()
    return [word for word in words if word not in STOPWORDS]


all_chunks = []
for doc in current_documents:
    all_chunks.extend(chunk_document(doc))

bm25 = BM25Okapi([tokenize(chunk["text"]) for chunk in all_chunks])

embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
chunk_embeddings = embedding_model.encode(
    [chunk["text"] for chunk in all_chunks],
    normalize_embeddings=True,
).astype("float32")

reranker = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")


def vector_literal(embedding):
    return "[" + ",".join(str(float(value)) for value in embedding) + "]"


def _get_pool():
    global _pool
    if _pool is None:
        from psycopg_pool import ConnectionPool
        _pool = ConnectionPool(os.environ["DATABASE_URL"], min_size=1, max_size=5, open=True)
    return _pool


def initialize():
    """Sync chunks into pgvector. Safe to call once at startup."""
    global _initialized
    if _initialized:
        return True
    if not os.getenv("DATABASE_URL"):
        print("DATABASE_URL not set; using in-memory vector search")
        _initialized = True
        return False
    try:
        pool = _get_pool()
        with pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chunks (
                        id SERIAL PRIMARY KEY,
                        title TEXT NOT NULL,
                        text TEXT NOT NULL,
                        version TEXT NOT NULL,
                        embedding vector(384) NOT NULL
                    )
                    """
                )
                cursor.execute("ALTER TABLE chunks ADD COLUMN IF NOT EXISTS parent_text TEXT")
                cursor.execute("DELETE FROM chunks")
                for chunk, embedding in zip(all_chunks, chunk_embeddings):
                    cursor.execute(
                        "INSERT INTO chunks (title, text, parent_text, version, embedding) "
                        "VALUES (%s, %s, %s, %s, %s::vector) RETURNING id",
                        (chunk["title"], chunk["text"], chunk["parent_text"], chunk["version"], vector_literal(embedding)),
                    )
                    chunk["id"] = cursor.fetchone()[0]
            connection.commit()
        _initialized = True
        return True
    except Exception as error:
        print("Database unavailable, using in-memory vector search:", error)
        _initialized = True
        return False


def _vector_search_memory(question_embedding, top_k):
    scores = chunk_embeddings @ question_embedding
    best = np.argsort(scores)[::-1][:top_k]
    return [(all_chunks[i], float(scores[i])) for i in best]


def vector_search(question, top_k=2):
    question_embedding = embedding_model.encode(
        [question], normalize_embeddings=True
    ).astype("float32")[0]
    if not os.getenv("DATABASE_URL"):
        return _vector_search_memory(question_embedding, top_k)
    try:
        initialize()
        pool = _get_pool()
        with pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT id, 1 - (embedding <=> %s::vector) AS score "
                    "FROM chunks ORDER BY embedding <=> %s::vector LIMIT %s",
                    (vector_literal(question_embedding), vector_literal(question_embedding), top_k),
                )
                rows = cursor.fetchall()
        chunk_by_id = {chunk["id"]: chunk for chunk in all_chunks if "id" in chunk}
        return [(chunk_by_id[row[0]], float(row[1])) for row in rows if row[0] in chunk_by_id]
    except Exception as error:
        print("Vector DB search failed, falling back to memory:", error)
        return _vector_search_memory(question_embedding, top_k)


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


def available_doc_ids():
    """doc_ids present in the current (active-version) index."""
    return sorted({chunk["doc_id"] for chunk in all_chunks if chunk.get("doc_id")})


def hybrid_search(question, top_k=20, chunks=None, embeddings=None, doc_id=None):
    """Hybrid BM25 + vector search.

    doc_id scopes the search to one document: the pool is filtered
    BEFORE searching (like the version filter), so chunks from other
    documents can never enter the ranking or the answer context.
    """
    start = time.time()
    question = expand_query(question)
    if chunks is None and doc_id is not None:
        scoped = [i for i, c in enumerate(all_chunks) if c.get("doc_id") == doc_id]
        chunks = [all_chunks[i] for i in scoped]
        embeddings = chunk_embeddings[scoped] if scoped else chunk_embeddings[:0]
    pool_chunks = chunks if chunks is not None else all_chunks
    if not pool_chunks:
        last_timings["retrieval_ms"] = round((time.time() - start) * 1000, 1)
        return []
    if chunks is None:
        bm25_scores = bm25.get_scores(tokenize(question))
        vector_results = vector_search(question, top_k=min(50, len(pool_chunks)))
        index_by_id = {id(chunk): i for i, chunk in enumerate(pool_chunks)}
        vector_ranking = [index_by_id[id(chunk)] for chunk, _ in vector_results]
    else:
        local_bm25 = BM25Okapi([tokenize(c["text"]) for c in pool_chunks])
        bm25_scores = local_bm25.get_scores(tokenize(question))
        q = embedding_model.encode([question], normalize_embeddings=True).astype("float32")[0]
        scores = embeddings @ q
        vector_ranking = list(np.argsort(scores)[::-1][:50])
    bm25_ranking = sorted(range(len(pool_chunks)), key=lambda i: bm25_scores[i], reverse=True)
    fused = {}
    for ranking in (bm25_ranking, vector_ranking):
        for rank, index in enumerate(ranking):
            fused[index] = fused.get(index, 0) + 1 / (60 + rank + 1)
    best = sorted(fused, key=lambda i: fused[i], reverse=True)[:top_k]
    last_timings["retrieval_ms"] = round((time.time() - start) * 1000, 1)
    return [(pool_chunks[i], fused[i]) for i in best]


def rerank(question, candidates, top_k=3):
    if not candidates:
        return []
    start = time.time()
    question = expand_query(question)
    pairs = [(question, chunk["title"] + ": " + chunk["text"]) for chunk, _ in candidates]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda item: item[1], reverse=True)
    last_timings["rerank_ms"] = round((time.time() - start) * 1000, 1)
    return [(chunk, float(score)) for (chunk, _), score in ranked[:top_k]]


def reload_index():
    """Hot-reload: re-read documents and rebuild BM25 + embeddings live.

    Content-hash check skips the rebuild when nothing changed, so calling
    this after every ingest is cheap. No server restart needed.
    """
    global all_chunks, bm25, chunk_embeddings, _initialized
    import hashlib
    from app.ingestion import load_documents

    docs = load_documents()
    digest = hashlib.sha256(
        "".join(sorted(d.get("body", "") for d in docs)).encode()
    ).hexdigest()
    if getattr(reload_index, "_digest", None) == digest:
        return False
    reload_index._digest = digest
    from app.ingestion import select_current_documents
    active = select_current_documents(docs)
    chunks = []
    for doc in active:
        chunks.extend(chunk_document(doc))
    all_chunks = chunks
    bm25 = BM25Okapi([tokenize(c["text"]) for c in all_chunks])
    chunk_embeddings = embedding_model.encode(
        [c["text"] for c in all_chunks], normalize_embeddings=True
    ).astype("float32")
    _initialized = False
    initialize()
    return True
