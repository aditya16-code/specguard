"""Compatibility entry point.

The implementation now lives in the app package (ingestion, retrieval,
generation, evaluation). This file re-exports the public names so existing
commands keep working: python read_documents.py runs the evaluation.
"""
from app.evaluation import evaluate
from app.generation import LLMAnswer, answer_question, generate_answer, verify_citation
from app.ingestion import chunk_document, current_documents, documents, parse_document
from app.retrieval import all_chunks, hybrid_search, rerank, tokenize, vector_search

__all__ = [
    "LLMAnswer",
    "all_chunks",
    "answer_question",
    "chunk_document",
    "current_documents",
    "documents",
    "evaluate",
    "generate_answer",
    "hybrid_search",
    "parse_document",
    "rerank",
    "tokenize",
    "vector_search",
    "verify_citation",
]

if __name__ == "__main__":
    evaluate()
