"""Naive RAG on the hostel SOP only, same questions as SpecGuard test."""
import time

import numpy as np

from app.generation import llm_client
from app.ingestion import chunk_document, documents
from app.retrieval import embedding_model

sop = [d for d in documents if d["metadata"]["doc_id"] == "hostel-sop"][0]
chunks = chunk_document(sop)
embeddings = embedding_model.encode(
    [c["text"] for c in chunks], normalize_embeddings=True
).astype("float32")

QUESTIONS = [
    "At what time does the hostel main gate close?",
    "How much is the refundable security deposit?",
    "What is the fine for using a prohibited room heater?",
    "Can my parents stay in the hostel guest room and what is the charge?",
    "What is the salary of the hostel warden?",
    "Does the hostel provide a swimming pool?",
    "At what time does the gate close, what must I do if I return late, and what happens if I am late repeatedly?",
]

for question in QUESTIONS:
    q = embedding_model.encode([question], normalize_embeddings=True).astype("float32")[0]
    top = np.argsort(embeddings @ q)[::-1][:3]
    context = "\n\n".join(chunks[i]["parent_text"] for i in top)
    prompt = f"Answer the question using the document text below.\n\nDocument:\n{context}\n\nQuestion: {question}"
    for attempt in range(3):
        try:
            response = llm_client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            print(question)
            print("->", response.text.strip().replace("\n", " ")[:300], "\n")
            break
        except Exception as error:
            if attempt == 2:
                raise
            print("LLM busy, retrying...", error)
            time.sleep(5 * (attempt + 1))
    time.sleep(3)
