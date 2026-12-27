"""LLM generation with structured output and citation verification."""
import os
import time

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel

from app.retrieval import all_chunks, hybrid_search, rerank

load_dotenv()
llm_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def verify_citation(quote, chunk_text):
    # Compare letters and digits only, so PDF spacing/punctuation quirks
    # like "Minimum95%" vs "Minimum 95%" do not reject a real quote.
    clean_quote = "".join(ch for ch in quote.lower() if ch.isalnum())
    clean_chunk = "".join(ch for ch in chunk_text.lower() if ch.isalnum())
    return clean_quote in clean_chunk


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
    top_chunks = rerank(question, candidates, top_k=3)
    best_chunk, best_score = top_chunks[0]

    if best_score < -5:
        return {
            "question": question,
            "answer": "I don't know. The documents do not contain this information.",
            "citation": None,
            "verified": False,
            "rerank_score": round(best_score, 3),
        }

    parents = []
    for chunk, _ in top_chunks:
        if chunk["parent_text"] not in parents:
            parents.append(chunk["parent_text"])
    context = "\n\n".join(parents)
    generated = generate_answer(question, context)

    if not generated.get("answerable"):
        return {
            "question": question,
            "answer": "I don't know. The documents do not contain this information.",
            "citation": None,
            "verified": False,
            "rerank_score": round(best_score, 3),
        }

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
        })

    if not citations:
        return {
            "question": question,
            "answer": "I don't know. The citation could not be verified.",
            "citation": quotes[0] if quotes else None,
            "verified": False,
        }

    return {
        "question": question,
        "answer": generated["answer"],
        "citation": citations[0]["quote"],
        "citations": citations,
        "section": citations[0]["section"],
        "version": citations[0]["version"],
        "verified": True,
    }
