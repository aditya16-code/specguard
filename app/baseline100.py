"""Naive RAG baseline on the same 100 questions, same Groq model.

Naive = all versions indexed, vector-only top-3, no rerank, no
translation, no citation verification, no abstention gate.
Usage: python -m app.baseline100 0 25
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from app.generation import LLM_MODEL, llm_client
from app.ingestion import chunk_document, documents
from app.retrieval import embedding_model

DATA = Path(__file__).resolve().parent.parent / "golden_dataset_100.json"

_all_chunks = []
for doc in documents:
    _all_chunks.extend(chunk_document(doc))
_embeddings = embedding_model.encode(
    [c["text"] for c in _all_chunks], normalize_embeddings=True
)


def naive_answer(question):
    q = embedding_model.encode([question], normalize_embeddings=True)[0]
    scores = _embeddings @ q
    top = np.argsort(scores)[::-1][:3]
    context = "\n\n".join(_all_chunks[i]["text"] for i in top)
    response = llm_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": (
            f"Answer the question using the document text below.\n\n"
            f"Document:\n{context}\n\nQuestion: {question}"
        )}],
        temperature=0,
    )
    return response.choices[0].message.content.strip()


def main():
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    items = json.loads(DATA.read_text(encoding="utf-8"))[start:start + count]
    passed = 0
    for item in items:
        answer = naive_answer(item["question"])
        if item["should_answer"]:
            expected = item["expected_contains"]
            if isinstance(expected, str):
                expected = [expected]
            ok = any(w.lower() in answer.lower() for w in expected)
        else:
            ok = "don't know" in answer.lower() or "do not know" in answer.lower()
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} | {item['category']} | {item['question']} | {answer[:110]}")
        time.sleep(3)
    print(f"\nBaseline batch score: {passed}/{len(items)}")


if __name__ == "__main__":
    main()
