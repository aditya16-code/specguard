"""Final check: 10 Pydantic v1->v2 breaking changes, SpecGuard vs naive."""
import time

import numpy as np

from app.generation import answer_question, llm_client
from app.ingestion import chunk_document, documents
from app.retrieval import embedding_model

QUESTIONS = [
    # (question, expected v2 term, deprecated v1 term that must NOT appear)
    ("How do I convert a Pydantic model to a dict?", "model_dump", ".dict()"),
    ("How do I convert a Pydantic model to a JSON string?", "model_dump_json", ".json()"),
    ("How do I create a Pydantic model from a dictionary?", "model_validate", "parse_obj"),
    ("How do I create a Pydantic model from a JSON string?", "model_validate_json", "parse_raw"),
    ("How do I get the JSON schema of a Pydantic model?", "model_json_schema", ".schema()"),
    ("How do I write a field validator in Pydantic?", "field_validator", "@validator"),
    ("How do I validate the whole Pydantic model?", "model_validator", "root_validator"),
    ("How do I validate function arguments with Pydantic?", "validate_call", "validate_arguments"),
    ("How do I configure a Pydantic model?", "model_config", "class Config"),
    ("How do I create a Pydantic model from an ORM object?", "from_attributes", "orm_mode"),
    ("Where do I import BaseSettings from in Pydantic?", "pydantic_settings", "from pydantic import"),
    ("Does an Optional field get a default value automatically in Pydantic?", "no longer", "does get an implicit"),
    ("Which config option lets me populate Pydantic fields by name?", "populate_by_name", "allow_population_by_field_name"),
    ("Which config option strips whitespace from strings in Pydantic?", "str_strip_whitespace", "anystr_strip_whitespace"),
    ("Which config option validates default values in Pydantic?", "validate_default", "validate_all"),
    ("How do I make a Pydantic model immutable?", "frozen", "allow_mutation"),
    ("Which config option adds extra JSON schema information in Pydantic?", "json_schema_extra", "schema_extra in class"),
    ("Which Field parameter sets a regex pattern in Pydantic?", "pattern", "regex="),
    ("Which Field parameter sets minimum list items in Pydantic?", "min_length", "min_items"),
    ("How do I copy a Pydantic model instance?", "model_copy", ".copy()"),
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

spec_pass = naive_pass = 0
spec_times = []
naive_times = []
for question, expected, deprecated in QUESTIONS:
    start = time.time()
    spec = answer_question(question)
    spec_times.append(time.time() - start)
    spec_ok = expected in spec["answer"] and deprecated not in spec["answer"] and spec["verified"]
    time.sleep(3)
    start = time.time()
    base = naive(question)
    naive_times.append(time.time() - start)
    naive_ok = expected in base and deprecated not in base
    spec_pass += spec_ok
    naive_pass += naive_ok
    print("=" * 80)
    print("Q:", question, "| expected:", expected)
    print(f"SpecGuard {'PASS' if spec_ok else 'FAIL'} verified={spec['verified']} version={spec.get('version')}")
    print(" ", spec["answer"][:200])
    print(f"Naive     {'PASS' if naive_ok else 'FAIL'}")
    print(" ", base.replace("\n", " ")[:200])
    time.sleep(3)

print("=" * 80)
print(f"SpecGuard: {spec_pass}/20 = {spec_pass*5}%")
print(f"Naive RAG: {naive_pass}/20 = {naive_pass*5}%")
print(f"Avg latency SpecGuard: {sum(spec_times)/len(spec_times):.2f}s | Naive: {sum(naive_times)/len(naive_times):.2f}s")
