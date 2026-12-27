"""Hybrid retrieval: BM25 + vector search fused with RRF, then reranking."""
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.ingestion import chunk_document, current_documents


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

vector_index = faiss.IndexFlatIP(chunk_embeddings.shape[1])
vector_index.add(chunk_embeddings)


def vector_search(question, top_k=2):
    question_embedding = embedding_model.encode(
        [question], normalize_embeddings=True
    ).astype("float32")
    scores, indexes = vector_index.search(question_embedding, top_k)
    return [
        (all_chunks[index], float(scores[0][rank]))
        for rank, index in enumerate(indexes[0])
    ]


def hybrid_search(question, top_k=2):
    bm25_scores = bm25.get_scores(tokenize(question))
    bm25_ranking = sorted(
        range(len(all_chunks)), key=lambda i: bm25_scores[i], reverse=True
    )

    question_embedding = embedding_model.encode(
        [question], normalize_embeddings=True
    ).astype("float32")
    _, vector_indexes = vector_index.search(
        question_embedding, len(all_chunks)
    )
    vector_ranking = list(vector_indexes[0])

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

