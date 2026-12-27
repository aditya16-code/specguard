"""LLM generation with structured output and citation verification."""
import os
import re
import time

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, ValidationError

from app.retrieval import hybrid_search, rerank

load_dotenv()
llm_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

TRANSIENT_MARKERS = ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "timeout", "Timeout")


def _tokens(text):
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())


def verify_citation(quote, chunk_text):
    """Check the quote's token sequence exists in the chunk.

    Token-based comparison tolerates PDF spacing quirks ("Minimum95%"
    vs "Minimum 95%") while keeping numbers intact ("15" != "1.5")
    and rejecting empty or punctuation-only quotes.
    """
    quote_tokens = _tokens(quote or "")
    if len(quote_tokens) < 3:
        return False
    chunk_tokens = _tokens(chunk_text)
    # Also allow merged tokens: "minimum95" should match ["minimum", "95"]
    merged_chunk = "".join(chunk_tokens)
    merged_quote = "".join(quote_tokens)
    if merged_quote in merged_chunk and any(ch.isalpha() for ch in merged_quote):
        # Guard against pure-number merges like 15 inside 150
        if merged_quote.isdigit():
            return quote_tokens[0] in chunk_tokens
        return True
    return False


class LLMAnswer(BaseModel):
    answerable: bool
    answer: str | None
    quotes: list[str]


def generate_answer(question, chunk_text):
    prompt = f"""Answer the question using ONLY the document text below.
Reply in JSON format with exactly three fields:
"answerable": true if the document contains information that answers the question, even partially, false only if it contains no relevant information
"answer": your answer in your own words, or null if not answerable
"quotes": a list of exact sentences from the document that support your answer, each copied word for word. If your answer combines information from different parts of the document, include one quote for each part. Empty list if not answerable

If any sentence in the document directly relates to the question, set "answerable" to true and answer from that sentence. Do not refuse just because step-by-step instructions or extra details are missing.

Document:
{chunk_text}

Question: {question}"""

    for attempt in range(3):
        try:
            response = llm_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": LLMAnswer,
                },
            )
            parsed = LLMAnswer.model_validate_json(response.text)
            return parsed.model_dump()
        except (ValidationError, ValueError) as error:
            if attempt == 2:
                raise
            print("Malformed LLM output, retrying...", error)
            time.sleep(2 * (attempt + 1))
        except Exception as error:
            transient = any(marker in str(error) for marker in TRANSIENT_MARKERS)
            if not transient or attempt == 2:
                raise
            print("LLM busy, retrying...", error)
            time.sleep(5 * (attempt + 1))


def _abstain(question, answer, citation=None, rerank_score=None):
    return {
        "question": question,
        "answer": answer,
        "citation": citation,
        "citations": [],
        "section": None,
        "version": None,
        "doc_id": None,
        "verified": False,
        "rerank_score": rerank_score,
    }


def answer_question(question):
    candidates = hybrid_search(question, top_k=20)
    top_chunks = rerank(question, candidates, top_k=3)
    best_chunk, best_score = top_chunks[0]

    if best_score < -5:
        return _abstain(
            question,
            "I don't know. The documents do not contain this information.",
            rerank_score=round(best_score, 3),
        )

    parents = []
    for chunk, _ in top_chunks:
        if chunk["parent_text"] not in parents:
            parents.append(chunk["parent_text"])
    context = "\n\n".join(parents)
    generated = generate_answer(question, context)

    if not generated.get("answerable"):
        return _abstain(
            question,
            "I don't know. The documents do not contain this information.",
            rerank_score=round(best_score, 3),
        )

    quotes = generated["quotes"] or []
    citations = []
    for quote in quotes:
        source_chunk = next(
            (chunk for chunk, _ in top_chunks if verify_citation(quote, chunk["parent_text"])),
            None,
        )
        if source_chunk is None:
            citations = None
            break
        citations.append({
            "quote": quote,
            "section": source_chunk["title"],
            "version": source_chunk["version"],
            "doc_id": source_chunk.get("doc_id"),
            "document_title": source_chunk.get("document_title"),
        })

    if not citations:
        return _abstain(
            question,
            "I don't know. The citation could not be verified.",
            citation=quotes[0] if quotes else None,
            rerank_score=round(best_score, 3),
        )

    return {
        "question": question,
        "answer": generated["answer"],
        "citation": citations[0]["quote"],
        "citations": citations,
        "section": citations[0]["section"],
        "version": citations[0]["version"],
        "doc_id": citations[0]["doc_id"],
        "verified": True,
        "rerank_score": round(best_score, 3),
    }
