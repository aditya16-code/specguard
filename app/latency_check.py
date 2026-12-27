"""Latency check: SpecGuard vs naive on 3 questions."""
import time

import numpy as np

from app.generation import answer_question, llm_client
from app.ingestion import chunk_document, documents
from app.retrieval import embedding_model

QUESTIONS = [
    "How do I convert a Pydantic model to a dict?",
    "How do I write a field validator in Pydantic?",
    "How do I make a Pydantic model immutable?",
]

chunks = []
for d in documents:
    if d["metadata"]["doc_id"] == "pydantic-guide":
        chunks.extend(chunk_document(d))
embeddings = embedding_model.encode([c["text"] for c in chunks], normalize_embeddings=True).astype("float32")

def naive(question):
    q = embedding_model.encode([question], normalize_embeddings=True).astype("float32")[0]
    top = np.argsort(embeddings @ q)[::-1][:3]
    context = "\n\n".join(chunks[i]["parent_text"] for i in top)
    prompt = f"Answer the question using the document text below.\n\nDocument:\n{context}\n\nQuestion: {question}"
    r = llm_client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return r.text.strip()

spec_times, naive_times = [], []
for question in QUESTIONS:
    start = time.time()
    answer_question(question)
    spec_times.append(time.time() - start)
    time.sleep(3)
    start = time.time()
    naive(question)
    naive_times.append(time.time() - start)
    time.sleep(3)
    print(question)
    print(f"  SpecGuard {spec_times[-1]:.2f}s | Naive {naive_times[-1]:.2f}s")

print(f"Avg latency SpecGuard: {sum(spec_times)/len(spec_times):.2f}s | Naive: {sum(naive_times)/len(naive_times):.2f}s")
