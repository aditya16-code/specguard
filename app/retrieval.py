"""Hybrid retrieval: BM25 + pgvector search fused with RRF, then reranking."""
import os

import psycopg
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.ingestion import chunk_document, current_documents

load_dotenv()

STOPWORDS = {"what", "is", "the", "of", "a", "an", "in", "on", "for", "to", "and", "or"}


def tokenize(text):
    words = text.lower().replace("?", "").split()
    return [word for word in words if word not in STOPWORDS]


all_chunks = []
for doc in current_documents:
    all_chunks.extend(chunk_document(doc))

tokenized_chunks = [tokenize(chunk["text"]) for chunk in all_chunks]
bm25 = BM25Okapi(tokenized_chunks)

embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
chunk_embeddings = embedding_model.encode(
    [chunk["text"] for chunk in all_chunks],
    normalize_embeddings=True,
).astype("float32")


def vector_literal(embedding):
    return "[" + ",".join(str(float(value)) for value in embedding) + "]"


def connect():
    return psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=5)


def store_chunks_in_database():
    with connect() as connection:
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
            cursor.execute(
                "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS parent_text TEXT"
            )
            cursor.execute("DELETE FROM chunks")
            for chunk, embedding in zip(all_chunks, chunk_embeddings):
                cursor.execute(
                    "INSERT INTO chunks (title, text, parent_text, version, embedding) "
                    "VALUES (%s, %s, %s, %s, %s::vector) RETURNING id",
                    (chunk["title"], chunk["text"], chunk["parent_text"], chunk["version"], vector_literal(embedding)),
                )
                chunk["id"] = cursor.fetchone()[0]
        connection.commit()


store_chunks_in_database()


def vector_search(question, top_k=2):
    question_embedding = embedding_model.encode(
        [question], normalize_embeddings=True
    ).astype("float32")[0]
    with connect() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT id, 1 - (embedding <=> %s::vector) AS score "
                "FROM chunks ORDER BY embedding <=> %s::vector LIMIT %s",
                (vector_literal(question_embedding), vector_literal(question_embedding), top_k),
            )
            rows = cursor.fetchall()
    chunk_by_id = {chunk["id"]: chunk for chunk in all_chunks}
    return [(chunk_by_id[row[0]], float(row[1])) for row in rows]


def hybrid_search(question, top_k=2):
    bm25_scores = bm25.get_scores(tokenize(question))
    bm25_ranking = sorted(
        range(len(all_chunks)), key=lambda i: bm25_scores[i], reverse=True
    )

    vector_results = vector_search(question, top_k=len(all_chunks))
    index_by_id = {chunk["id"]: i for i, chunk in enumerate(all_chunks)}
    vector_ranking = [index_by_id[chunk["id"]] for chunk, _ in vector_results]

    fused_scores = {}
    for ranking in (bm25_ranking, vector_ranking):
        for rank, index in enumerate(ranking):
            fused_scores[index] = fused_scores.get(index, 0) + 1 / (60 + rank + 1)

    best_indexes = sorted(
        fused_scores, key=lambda i: fused_scores[i], reverse=True
    )[:top_k]
    return [(all_chunks[index], fused_scores[index]) for index in best_indexes]


reranker = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")


def rerank(question, candidates, top_k=2):
    pairs = [(question, chunk["text"]) for chunk, _ in candidates]
    scores = reranker.predict(pairs)
    ranked = sorted(
        zip(candidates, scores), key=lambda item: item[1], reverse=True
    )
    return [(chunk, float(score)) for (chunk, _), score in ranked[:top_k]]
