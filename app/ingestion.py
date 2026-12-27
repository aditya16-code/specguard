"""Document loading and chunking: Markdown frontmatter, DOCX + registry and  PDF + registry."""
import json
import re
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader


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

def extract_docx_text(path):
    document = DocxDocument(path)
    lines = [paragraph.text for paragraph in document.paragraphs]
    return "\n".join(lines)


EXTRACTORS = {".pdf": extract_pdf_text, ".docx": extract_docx_text}

registry = json.loads(Path("sample_data/documents.json").read_text(encoding="utf-8"))
for file_path in sorted(Path("sample_data").iterdir()):
    extractor = EXTRACTORS.get(file_path.suffix)
    if extractor is None:
        continue
    metadata = registry.get(file_path.name)
    if metadata is None:
        print("Skipping document without metadata:", file_path.name)
        continue
    documents.append({"metadata": metadata, "body": extractor(file_path)})

current_documents = [
    doc for doc in documents
    if doc["metadata"]["status"] == "active"
]

for doc in current_documents:
    print("Current version:", doc["metadata"]["version"])

def is_heading(line):
    stripped = line.strip()
    # Numbered headings like "3. Entry, Exit and Attendance"
    if re.match(r"^\d+(\.\d+)*\.?\s+[A-Z]", stripped) and len(stripped.split()) <= 8:
        return True
    words = stripped.split()
    return (
        1 <= len(words) <= 5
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
        # Parent-child chunking: small child chunks for precise search,
        # the full parent section for LLM context.
        sentences = re.split(r"(?<=[.!?])\s+", parent_text.replace("\n", " "))
        child_text = ""
        for sentence in sentences:
            if child_text and len(child_text) + len(sentence) > 300:
                chunks.append({
                    "title": current_title,
                    "text": child_text.strip(),
                    "parent_text": parent_text,
                    "version": document["metadata"]["version"],
                })
                child_text = ""
            child_text += sentence + " "
        if child_text.strip():
            chunks.append({
                "title": current_title,
                "text": child_text.strip(),
                "parent_text": parent_text,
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

