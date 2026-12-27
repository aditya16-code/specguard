from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.generation import answer_question

app = FastAPI(title="SpecGuard")


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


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


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest):
    return answer_question(request.question)
