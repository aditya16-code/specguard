import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.generation import answer_question
from app.retrieval import initialize

SAMPLE_DATA = Path(__file__).resolve().parent / "sample_data"


@asynccontextmanager
async def lifespan(app):
    initialize()
    yield


app = FastAPI(title="SpecGuard", lifespan=lifespan)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    as_of: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    # Optional document scope: only this doc_id is searched.
    doc_id: str | None = Field(default=None, min_length=1, max_length=100)


class Citation(BaseModel):
    quote: str
    section: str
    version: str
    doc_id: str | None = None
    document_title: str | None = None


class AnswerResponse(BaseModel):
    question: str
    answer: str
    citation: str | None = None
    citations: list[Citation] = []
    section: str | None = None
    version: str | None = None
    doc_id: str | None = None
    verified: bool
    rerank_score: float | None = None
    cached: bool = False


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest):
    return answer_question(request.question, as_of=request.as_of, doc_id=request.doc_id)


@app.post("/ingest")
async def ingest(
    file: UploadFile = File(...),
    doc_id: str = Form(...),
    title: str = Form(...),
    version: str = Form(...),
    effective_date: str = Form(...),
    status: str = Form("active"),
):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".pdf", ".docx", ".md"}:
        raise HTTPException(400, "Only .pdf, .docx and .md files are supported")
    if status not in {"active", "superseded"}:
        raise HTTPException(400, "status must be active or superseded")
    destination = SAMPLE_DATA / Path(file.filename).name
    destination.write_bytes(await file.read())
    if suffix in {".pdf", ".docx"}:
        registry_path = SAMPLE_DATA / "documents.json"
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        registry[destination.name] = {
            "doc_id": doc_id,
            "title": title,
            "version": version,
            "effective_date": effective_date,
            "status": status,
        }
        registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return {
        "saved": destination.name,
        "doc_id": doc_id,
        "version": version,
        "note": "Restart the server to index the new document",
    }
