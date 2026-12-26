# SpecGuard — Version-Aware, Citation-Grounded RAG Engine

A version-aware, citation-grounded RAG engine that prevents stale policy
answers and unverified hallucinations through metadata filtering, hybrid
retrieval, cross-encoder reranking, and deterministic citation verification.

## Problem

Enterprise policies, SOPs and API specs update constantly. Normal RAG mixes
old and new versions into one pool and can return outdated answers or fake
citations. SpecGuard filters to the active document version *before*
retrieval, so stale clauses never enter the candidate pool.

Example: Refund Policy v1.0 said 30 days, v2.0 says 15 days. SpecGuard
answers **15 days** with a verified citation from v2.0 — never the stale 30.

## How it works

1. **Metadata + version filter** — each document carries `doc_id`, `version`,
   `effective_date`, `status`. Only the active version is searchable.
2. **Section chunking** — documents split on `##` headings so policy clauses
   are never cut in half; version metadata travels with every chunk.
3. **Hybrid search** — BM25 (exact terms, codes, version numbers) + vector
   search (meaning, via sentence-transformers + FAISS), fused with
   Reciprocal Rank Fusion.
4. **Cross-encoder reranking** — a cross-encoder reads the question and each
   candidate together and re-orders them for precision.
5. **LLM generation** — Gemini answers using only the retrieved chunk and
   returns structured JSON (`answerable`, `answer`, `quote`), validated
   against a Pydantic schema. Malformed output triggers a retry instead of
   a crash; transient API errors are retried with backoff.
6. **Citation verification** — backend code checks that the quoted text
   actually exists in the source chunk. No unverified quotes.
7. **Two-layer abstention** — a reranker score threshold stops unrelated
   questions before the LLM call, and the LLM's `answerable` flag stops
   similar-looking questions whose answer is not in the documents. SpecGuard
   says "I don't know" instead of hallucinating.

## API

FastAPI backend (`main.py`):

- `GET /health` — returns `{"status": "ok"}`
- `POST /ask` — body `{"question": "..."}`, returns the answer with its
  citation, section, document version, and `verified` flag

Run it with:

```bash
uvicorn main:app --reload
```

Then open `http://127.0.0.1:8000/docs` to try the endpoints.
Requires a `GEMINI_API_KEY` in a local `.env` file.

## Evaluation

A golden dataset (`golden_dataset.json`) of 27 answerable, stale-version-trap,
semantic-paraphrase, and should-abstain questions over the sample refund,
leave, and expense policies. Current score: **25/27** (run
`python read_documents.py`). One failure was an overly strict expected-answer
check (fixed, to be re-confirmed on the next run); the other is a known
limitation — Hinglish queries abstain because the retrieval models are
English-only.

Unit tests (`tests/test_specguard.py`, run `pytest -v`) cover version
filtering, stale-number exclusion, citation verification, stopword removal,
semantic retrieval, abstention, and Pydantic schema validation: **9 passed**.

## Tech stack

Python · rank-bm25 · sentence-transformers (`all-MiniLM-L6-v2`) · FAISS ·
cross-encoder (`ms-marco-MiniLM-L-6-v2`) · Gemini (`gemini-2.5-flash`) ·
Pydantic · FastAPI

## Status

🚧 Under construction — full pipeline working end to end
(version filter → chunking → hybrid search → reranking → LLM generation →
verified citation → FastAPI), scoring 25/27 on the golden dataset with
9 unit tests passing.
Next: RAGAS evaluation, PDF ingestion, pgvector, multilingual retrieval.
