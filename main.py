from fastapi import FastAPI
from pydantic import BaseModel

from read_documents import answer_question

app = FastAPI(title="SpecGuard")


class QuestionRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(request: QuestionRequest):
    return answer_question(request.question)
