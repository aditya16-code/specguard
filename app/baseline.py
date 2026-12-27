"""Naive RAG baseline: all versions, vector search only, no verification.

Runs the same golden dataset as SpecGuard so the scores are comparable.
"""
import json
import time
from pathlib import Path

import numpy as np

from app.generation import llm_client
from app.ingestion import chunk_document, documents
from app.retrieval import embedding_model

# No version filter: old and new documents are mixed together.
all_version_chunks = []
for doc in documents:
    all_version_chunks.extend(chunk_document(doc))

chunk_embeddings = embedding_model.encode(
    [chunk["text"] for chunk in all_version_chunks],
    normalize_embeddings=True,
).astype("float32")


def naive_answer(question):
    question_embedding = embedding_model.encode(
        [question], normalize_embeddings=True
    ).astype("float32")[0]
    scores = chunk_embeddings @ question_embedding
    top_indexes = np.argsort(scores)[::-1][:3]
    context = "\n\n".join(all_version_chunks[i]["parent_text"] for i in top_indexes)
    prompt = f"""Answer the question using the document text below.

Document:
{context}

Question: {question}"""
    for attempt in range(3):
        try:
            response = llm_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            return response.text.strip()
        except Exception as error:
            if attempt == 2:
                raise
            print("LLM busy, retrying...", error)
            time.sleep(5 * (attempt + 1))


def main():
    dataset = json.loads(Path("golden_dataset.json").read_text(encoding="utf-8"))
    passed = 0
    for item in dataset:
        answer = naive_answer(item["question"])
        if item["should_answer"]:
            expected = item["expected_contains"]
            if isinstance(expected, str):
                expected = [expected]
            ok = any(word.lower() in answer.lower() for word in expected)
        else:
            lowered = answer.lower()
            ok = "don't know" in lowered or "do not contain" in lowered or "not contain" in lowered
        passed += ok
        print("PASS" if ok else "FAIL", "|", item["question"], "|", answer.replace("\n", " ")[:120])
        time.sleep(3)  # free-tier limit is 15 LLM requests per minute
    print(f"Naive baseline score: {passed}/{len(dataset)}")


if __name__ == "__main__":
    main()
