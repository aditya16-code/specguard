"""Compare SpecGuard vs naive RAG on the real PSIT hostel SOP."""
import time

import numpy as np

from app.generation import answer_question, llm_client
from app.ingestion import chunk_document, documents
from app.retrieval import embedding_model

# (question, expected keyword groups, should_answer)
QUESTIONS = [
    # Normal
    ("What are the silent hours of the hostel?", [["10:30"], ["5:00", "5 am"]], True),
    ("How much laundry is allowed and how often?", [["6 kg"], ["10 days", "three times"]], True),
    ("How much internet data does each student get per day?", [["4gb", "4 gb"]], True),
    ("Can I celebrate my birthday in my room?", [["common room", "canteen"]], True),
    # Confusing similar numbers
    ("I am a girl hosteller. By what time must I return from a short outing?", [["7:00", "7 pm", "7:00pm"]], True),
    ("I am a boy hosteller. How many times a week can I go out and by what time must I return?", [["three", "3"], ["9:00", "9 pm", "9:00pm"]], True),
    ("What attendance do I need for a long out pass?", [["95"]], True),
    ("What happens if I return late from a short out pass?", [["15 days", "suspension"]], True),
    # Multi-citation / multi-part
    ("Which electrical gadgets are not permitted in rooms, and which are allowed?", [["heater"], ["laptop"]], True),
    ("If I am expelled from the hostel for negligence, will my hostel fees be refunded, and what attendance do I need for hostel allocation next session?", [["not", "neither", "no refund", "nor"], ["90"]], True),
    # Should abstain
    ("What is the salary of the chief warden?", [], False),
    ("What are the swimming pool timings in the hostel?", [], False),
]

sop = [d for d in documents if d["metadata"]["doc_id"] == "psit-hostel-sop"][0]
chunks = chunk_document(sop)
embeddings = embedding_model.encode(
    [c["text"] for c in chunks], normalize_embeddings=True
).astype("float32")


def naive_answer(question):
    q = embedding_model.encode([question], normalize_embeddings=True).astype("float32")[0]
    top = np.argsort(embeddings @ q)[::-1][:3]
    context = "\n\n".join(chunks[i]["parent_text"] for i in top)
    prompt = f"Answer the question using the document text below.\n\nDocument:\n{context}\n\nQuestion: {question}"
    for attempt in range(3):
        try:
            r = llm_client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            return r.text.strip()
        except Exception as error:
            if attempt == 2:
                raise
            print("LLM busy, retrying...", error)
            time.sleep(5 * (attempt + 1))


def score(answer, groups, should_answer):
    lowered = answer.lower()
    if not should_answer:
        return any(p in lowered for p in ["don't know", "do not contain", "no mention", "not mention", "not specified", "no information"])
    return all(any(word in lowered for word in group) for group in groups)


spec_pass = naive_pass = 0
for question, groups, should_answer in QUESTIONS:
    spec = answer_question(question)
    spec_ok = score(spec["answer"], groups, should_answer) and (spec["verified"] or not should_answer)
    time.sleep(3)
    naive = naive_answer(question)
    naive_ok = score(naive, groups, should_answer)
    spec_pass += spec_ok
    naive_pass += naive_ok
    print("=" * 80)
    print("Q:", question)
    print(f"SpecGuard {'PASS' if spec_ok else 'FAIL'} verified={spec['verified']} citations={len(spec.get('citations', []))}")
    print(" ", spec["answer"][:250])
    print(f"Naive     {'PASS' if naive_ok else 'FAIL'}")
    print(" ", naive.replace("\n", " ")[:250])
    time.sleep(3)

total = len(QUESTIONS)
print("=" * 80)
print(f"SpecGuard: {spec_pass}/{total} = {spec_pass/total*100:.1f}%")
print(f"Naive RAG: {naive_pass}/{total} = {naive_pass/total*100:.1f}%")
