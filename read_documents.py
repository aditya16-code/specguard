from pathlib import Path
import json
from rank_bm25 import BM25Okapi
import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer
import os
import time
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, ValidationError
from pypdf import PdfReader

load_dotenv()
llm_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def parse_document(path):
    text = path.read_text(encoding="utf-8")
    parts = text.split("---")
    frontmatter = parts[1].strip()
    body = parts[2].strip()

    metadata = {}
    for line in frontmatter.splitlines():
        key, value = line.split(":", 1)
        metadata[key.strip()] = value.strip()

    return metadata, body

def extract_pdf_text(path):
    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


documents = []
for file_path in sorted(Path("sample_data").glob("*.md")):
    metadata, body = parse_document(file_path)
    documents.append({"metadata": metadata, "body": body})

registry = json.loads(Path("sample_data/documents.json").read_text(encoding="utf-8"))
for file_path in sorted(Path("sample_data").glob("*.pdf")):
    metadata = registry.get(file_path.name)
    if metadata is None:
        print("Skipping PDF without metadata:", file_path.name)
        continue
    documents.append({"metadata": metadata, "body": extract_pdf_text(file_path)})

current_documents = [
    doc for doc in documents
    if doc["metadata"]["status"] == "active"
]

for doc in current_documents:
    print("Current version:", doc["metadata"]["version"])


def is_heading(line):
    words = line.strip().split()
    return (
        1 <= len(words) <= 5
        and not line.strip().endswith((".", ",", ":"))
        and all(word[0].isupper() for word in words)
    )


def chunk_document(document):
    chunks = []
    current_title = "Introduction"
    current_lines = []

    def save_chunk():
        text = "\n".join(current_lines).strip()
        if text:
            chunks.append({
                "title": current_title,
                "text": text,
                "version": document["metadata"]["version"],
            })

    for line in document["body"].splitlines():
        if line.startswith("## ") or is_heading(line):
            save_chunk()
            current_title = line.replace("## ", "").strip()
            current_lines = []
        else:
            current_lines.append(line)

    save_chunk()
    return chunks

STOPWORDS = {"what", "is", "the", "of", "a", "an", "in", "on", "for", "to", "and", "or"}

def tokenize(text):
    words = text.lower().replace("?", "").split()
    return [word for word in words if word not in STOPWORDS]

all_chunks = []
for doc in current_documents:
    all_chunks.extend(chunk_document(doc))

tokenized_chunks = [tokenize(chunk["text"]) for chunk in all_chunks]
bm25 = BM25Okapi(tokenized_chunks)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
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


reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank(question, candidates, top_k=2):
    pairs = [(question, chunk["text"]) for chunk, _ in candidates]
    scores = reranker.predict(pairs)
    ranked = sorted(
        zip(candidates, scores), key=lambda item: item[1], reverse=True
    )
    return [(chunk, float(score)) for (chunk, _), score in ranked[:top_k]]

question = "What is the return window?"

def verify_citation(quote, chunk_text):
    clean_quote = " ".join(quote.lower().split())
    clean_chunk = " ".join(chunk_text.lower().split())
    return clean_quote in clean_chunk


class LLMAnswer(BaseModel):
    answerable: bool
    answer: str | None
    quote: str | None


def generate_answer(question, chunk_text):
    prompt = f"""Answer the question using ONLY the document text below.
Reply in JSON format with exactly three fields:
"answerable": true if the document contains the answer, false if it does not
"answer": your answer in your own words, or null if not answerable
"quote": the exact sentence from the document that supports your answer, copied word for word, or null if not answerable

Document:
{chunk_text}

Question: {question}"""

    for attempt in range(3):
        try:
            response = llm_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config={"response_mime_type": "application/json"},
            )
            parsed = LLMAnswer.model_validate_json(response.text)
            return parsed.model_dump()
        except Exception as error:
            if attempt == 2:
                raise
            print("LLM busy, retrying...", error)
            time.sleep(5 * (attempt + 1))


def answer_question(question):
    candidates = hybrid_search(question, top_k=len(all_chunks))
    best_chunk, best_score = rerank(question, candidates, top_k=1)[0]

    if best_score < -5:
        return {
            "question": question,
            "answer": "I don't know. The documents do not contain this information.",
            "citation": None,
            "verified": False,
            "rerank_score": round(best_score, 3),
        }

    generated = generate_answer(question, best_chunk["text"])

    if not generated.get("answerable"):
        return {
            "question": question,
            "answer": "I don't know. The documents do not contain this information.",
            "citation": None,
            "verified": False,
            "rerank_score": round(best_score, 3),
        }

    quote = generated["quote"]
    verified = verify_citation(quote, best_chunk["text"])

    if not verified:
        return {
            "question": question,
            "answer": "I don't know. The citation could not be verified.",
            "citation": quote,
            "verified": False,
        }

    return {
        "question": question,
        "answer": generated["answer"],
        "citation": quote,
        "section": best_chunk["title"],
        "version": best_chunk["version"],
        "verified": True,
    }

def evaluate():
    dataset = json.loads(Path("golden_dataset.json").read_text(encoding="utf-8"))
    passed = 0
    for item in dataset:
        result = answer_question(item["question"])
        if item["should_answer"]:
            expected = item["expected_contains"]
            if isinstance(expected, str):
                expected = [expected]
            ok = result["verified"] and any(word.lower() in result["answer"].lower() for word in expected)
        else:
            ok = not result["verified"]
        passed += ok
        print("PASS" if ok else "FAIL", "|", item["question"], "|", result.get("rerank_score", "-"), "|", result["answer"])
    print(f"Score: {passed}/{len(dataset)}")


if __name__ == "__main__":
    evaluate()

