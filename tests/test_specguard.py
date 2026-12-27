import pytest
from pydantic import ValidationError

from app.generation import LLMAnswer, answer_question, verify_citation
from app.ingestion import current_documents
from app.retrieval import all_chunks, hybrid_search, rerank, tokenize


def test_only_active_versions_are_searchable():
    assert current_documents
    assert all(doc["metadata"]["status"] == "active" for doc in current_documents)
    assert all(doc["metadata"]["version"] == "v2.0" for doc in current_documents)


def test_stale_numbers_not_in_chunks():
    all_text = " ".join(chunk["text"] for chunk in all_chunks)
    assert "30 days return window" not in all_text
    assert "20 days of annual leave" not in all_text
    assert "500 rupees per day" not in all_text


def test_verify_citation_accepts_real_quote():
    chunk = "Customers may return any product within a 15 days return window."
    assert verify_citation("15 days return window", chunk) is True


def test_verify_citation_rejects_fake_quote():
    chunk = "Customers may return any product within a 15 days return window."
    assert verify_citation("90 days return window", chunk) is False


def test_tokenize_removes_stopwords():
    assert tokenize("What is the return window?") == ["return", "window"]


def test_semantic_question_finds_return_window():
    candidates = hybrid_search(
        "How many days do I have to send the product back?", top_k=len(all_chunks)
    )
    best_chunk, _ = rerank(
        "How many days do I have to send the product back?", candidates, top_k=1
    )[0]
    assert best_chunk["title"] == "Return Window"


def test_unknown_question_abstains_without_llm():
    result = answer_question("What is the salary of the CEO?")
    assert result["verified"] is False
    assert "I don't know" in result["answer"]


def test_llm_answer_schema_accepts_valid_json():
    parsed = LLMAnswer.model_validate_json(
        '{"answerable": true, "answer": "15 days", "quote": "15 days return window"}'
    )
    assert parsed.answerable is True


def test_llm_answer_schema_rejects_bad_json():
    with pytest.raises(ValidationError):
        LLMAnswer.model_validate_json('{"answer": "15 days"}')


def test_pdf_policy_is_ingested():
    titles = [chunk["title"] for chunk in all_chunks]
    assert "Advance Booking" in titles
    assert "Travel Insurance" in titles


def test_stale_pdf_numbers_not_in_chunks():
    all_text = " ".join(chunk["text"] for chunk in all_chunks)
    assert "at least 14 days" not in all_text
    assert "500000 rupees" not in all_text
    assert "at least 7 days" in all_text


def test_docx_policy_is_ingested():
    titles = [chunk["title"] for chunk in all_chunks]
    assert "Password Length" in titles
    assert "Two Factor Authentication" in titles


def test_stale_docx_numbers_not_in_chunks():
    all_text = " ".join(chunk["text"] for chunk in all_chunks)
    assert "at least 8 characters" not in all_text
    assert "every 90 days" not in all_text
    assert "at least 12 characters" in all_text


def test_parent_child_chunking():
    for chunk in all_chunks:
        assert chunk["parent_text"]
        assert len(chunk["parent_text"]) >= len(chunk["text"])
