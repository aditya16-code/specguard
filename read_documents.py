from pathlib import Path
import json
from rank_bm25 import BM25Okapi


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

documents = []
for file_path in sorted(Path("sample_data").glob("*.md")):
    metadata, body = parse_document(file_path)
    documents.append({"metadata": metadata, "body": body})

current_documents = [
    doc for doc in documents
    if doc["metadata"]["status"] == "active"
]

for doc in current_documents:
    print("Current version:", doc["metadata"]["version"])


def chunk_document(document):
    chunks = []
    current_title = "Introduction"
    current_lines = []

    for line in document["body"].splitlines():
        if line.startswith("## "):
            if current_lines:
                chunks.append({
                    "title": current_title,
                    "text": "\n".join(current_lines).strip(),
                    "version": document["metadata"]["version"],
                })
            current_title = line.replace("## ", "").strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        chunks.append({
            "title": current_title,
            "text": "\n".join(current_lines).strip(),
            "version": document["metadata"]["version"],
        })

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

question = "What is the return window?"

def verify_citation(quote, chunk_text):
    clean_quote = " ".join(quote.lower().split())
    clean_chunk = " ".join(chunk_text.lower().split())
    return clean_quote in clean_chunk


def answer_question(question):
    scores = bm25.get_scores(tokenize(question))
    best_index = scores.argmax()
    best_score = scores[best_index]
    best_chunk = all_chunks[best_index]

    if best_score <= 0:
        return {
            "question": question,
            "answer": "I don't know. The documents do not contain this information.",
            "citation": None,
            "verified": False,
        }

    quote = best_chunk["text"]
    return {
        "question": question,
        "answer": best_chunk["text"],
        "citation": quote,
        "section": best_chunk["title"],
        "version": best_chunk["version"],
        "verified": verify_citation(quote, best_chunk["text"]),
    }

print(json.dumps(answer_question("What is the return window?"), indent=2))
print(json.dumps(answer_question("What is the salary of the CEO?"), indent=2))