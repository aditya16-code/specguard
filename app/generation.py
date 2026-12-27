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
    clean_quote = " ".join(quote.lower().split())
    clean_chunk = " ".join(chunk_text.lower().split())
    return clean_quote in clean_chunk


class LLMAnswer(BaseModel):
    answerable: bool
    answer: str | None
    quote: str | None


def generate_answer(question, chunk_text):
    prompt = f"""Answer the question using ONLY the document text below.
Reply in JSON format with exactly three fields:
"answerable": true if the document contains information that answers the question, even partially, false only if it contains no relevant information
"answer": your answer in your own words, or null if not answerable
"quote": the exact sentence from the document that supports your answer, copied word for word, or null if not answerable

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

    quote = generated["quote"] or ""
    source_chunk = next(
        (chunk for chunk, _ in top_chunks if verify_citation(quote, chunk["parent_text"])),
        None,
    )
    verified = source_chunk is not None

    if not verified:
        return {
            "question": question,
            "answer": "I don't know. The citation could not be verified.",
            "citation": quote,
            "verified": False,
        }

    return {
        "question": question,
        "answer": generated["answer"],
        "citation": quote,
        "section": source_chunk["title"],
        "version": source_chunk["version"],
        "verified": True,
    }
