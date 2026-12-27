"""Document loading and chunking: Markdown frontmatter, DOCX + registry, PDF + registry."""
import json
import re
from collections import Counter
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DATA = BASE_DIR / "sample_data"


def parse_document(path):
    text = path.read_text(encoding="utf-8")
    parts = text.split("---", 2)
    if len(parts) < 3:
        raise ValueError(f"Missing frontmatter in {path}")
    frontmatter = parts[1].strip()
    body = parts[2].strip()

    metadata = {}
    for line in frontmatter.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        metadata[key.strip()] = value.strip()

    return metadata, body


def extract_pdf_text(path):
    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def extract_docx_text(path):
    document = DocxDocument(path)
    lines = [paragraph.text for paragraph in document.paragraphs]
    return "\n".join(lines)


EXTRACTORS = {".pdf": extract_pdf_text, ".docx": extract_docx_text}


def load_documents(sample_data=SAMPLE_DATA):
    documents = []
    for file_path in sorted(sample_data.glob("*.md")):
        metadata, body = parse_document(file_path)
        documents.append({"metadata": metadata, "body": body})

    registry = json.loads((sample_data / "documents.json").read_text(encoding="utf-8"))
    for file_path in sorted(sample_data.iterdir()):
        extractor = EXTRACTORS.get(file_path.suffix)
        if extractor is None:
            continue
        metadata = registry.get(file_path.name)
        if metadata is None:
            print("Skipping document without metadata:", file_path.name)
            continue
        documents.append({"metadata": metadata, "body": extractor(file_path)})
    return documents


def select_current_documents(documents):
    current = [doc for doc in documents if doc["metadata"]["status"] == "active"]
    counts = Counter(doc["metadata"]["doc_id"] for doc in current)
    duplicates = [doc_id for doc_id, count in counts.items() if count > 1]
    if duplicates:
        raise ValueError(f"Multiple active versions for doc_id(s): {duplicates}")
    return current


documents = load_documents()
current_documents = select_current_documents(documents)

for doc in current_documents:
    print("Current version:", doc["metadata"]["doc_id"], doc["metadata"]["version"])


def is_heading(line):
    stripped = line.strip()
    if re.match(r"^\d+(\.\d+)*\.?\s+[A-Z]", stripped) and len(stripped.split()) <= 8:
        return True
    words = stripped.split()
    return (
        2 <= len(words) <= 5
        and not stripped.endswith((".", ",", ":"))
        and all(word[0].isupper() for word in words)
    )


def chunk_document(document):
    chunks = []
    current_title = "Introduction"
    current_lines = []

    def save_chunk():
        parent_text = "\n".join(current_lines).strip()
        if not parent_text:
            return
        sentences = re.split(r"(?<=[.!?])\s+", parent_text.replace("\n", " "))
        child_text = ""
        for sentence in sentences:
            if child_text and len(child_text) + len(sentence) > 300:
                chunks.append({
                    "title": current_title,
                    "text": child_text.strip(),
                    "parent_text": parent_text,
                    "doc_id": document["metadata"]["doc_id"],
                    "document_title": document["metadata"].get("title", document["metadata"]["doc_id"]),
                    "version": document["metadata"]["version"],
                })
                child_text = ""
            child_text += sentence + " "
        if child_text.strip():
            chunks.append({
                "title": current_title,
                "text": child_text.strip(),
                "parent_text": parent_text,
                "doc_id": document["metadata"]["doc_id"],
                "document_title": document["metadata"].get("title", document["metadata"]["doc_id"]),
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
