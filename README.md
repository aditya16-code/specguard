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

1. **Ingestion** — Markdown (frontmatter metadata), PDF and DOCX (metadata
   from a registry file, `sample_data/documents.json`, because real documents
   carry no frontmatter). A document without registered metadata is skipped,
   never guessed. Only the active version of each document is searchable.
2. **Parent-child chunking** — sections split on headings; small child
   chunks (a sentence or two) are indexed for precise search, while the
   full parent section is given to the LLM for context. Version metadata
   travels with every chunk.
3. **Hybrid search** — BM25 (exact terms, codes, version numbers) + vector
   search (meaning, via sentence-transformers + PostgreSQL/pgvector), fused
   with Reciprocal Rank Fusion. Embedding and reranker models are
   multilingual, so Hinglish questions work against English documents.
4. **Cross-encoder reranking** — a cross-encoder reads the question and each
   candidate together and re-orders them for precision. The top 3 chunks go
   to the LLM as context.
5. **LLM generation** — Gemini answers using only the retrieved chunks and
   returns structured JSON (`answerable`, `answer`, `quote`), validated
   against a Pydantic schema. Malformed output triggers a retry instead of
   a crash; transient API errors are retried with backoff.
6. **Citation verification** — backend code checks that the quoted text
   actually exists in a source chunk. No unverified quotes.
7. **Two-layer abstention** — a reranker score threshold (tuned on measured
   scores) stops unrelated questions before the LLM call, and the LLM's
   `answerable` flag stops similar-looking questions whose answer is not in
   the documents. SpecGuard says "I don't know" instead of hallucinating.

Code layout: `app/ingestion.py`, `app/retrieval.py`, `app/generation.py`,
`app/evaluation.py`, with FastAPI in `main.py`.

## API

- `GET /health` — returns `{"status": "ok"}`
- `POST /ask` — body `{"question": "..."}`, returns the answer with its
  citation, section, document version, and `verified` flag

Run locally (requires `GEMINI_API_KEY` in a local `.env`, see `.env.example`):

```bash
uvicorn main:app --reload
```

Or with Docker (the API key is passed in from outside the image):

```bash
docker compose up -d   # PostgreSQL + pgvector
docker build -t specguard .
docker run -p 8000:8000 --env-file .env specguard
```

Note: inside the app container, `DATABASE_URL` must point at
`host.docker.internal` instead of `localhost` to reach the database.

Then open `http://127.0.0.1:8000/docs` to try the endpoints.

## Evaluation

A golden dataset (`golden_dataset.json`) of 36 answerable,
stale-version-trap, semantic-paraphrase, Hinglish, and should-abstain
questions over five sample policies (refund, leave, expense, travel,
security). Measured score: **35/36** (run `python read_documents.py`); the
one failure was an LLM over-refusal, fixed via prompt and verified
individually afterwards.

Unit tests (`tests/test_specguard.py`, run `pytest -v`) cover version
filtering, stale-number exclusion across Markdown/PDF/DOCX, citation
verification, stopword removal, semantic retrieval, abstention, Pydantic
schema validation, and parent-child chunking: **14 passed**.

RAGAS evaluation (`python -m app.ragas_eval`, Gemini as judge, 8 answerable
questions): **faithfulness 1.0000, context precision 0.9286, context
recall 1.0000**.

Baseline comparison (`python -m app.baseline`): a naive RAG system with no
version filtering and vector-only retrieval scored **24/36 (66.7%)** on the
same dataset, and 17 of its 25 answerable responses (68%) contained
conflicting old and new values. SpecGuard scored **35/36 (97.2%)** with
zero conflicting or stale answers — a 30.6 percentage-point improvement.

Version-purity check (`python -m app.pydantic_compare`): 20 questions on real
Pydantic v1.10 → v2.x breaking changes, scored for version purity — the
current v2 API must be present and the deprecated v1 API absent. SpecGuard:
**19/20 (95%)**, every answer single-version with a verified citation (the
one miss was wording, the answer was correct). Naive RAG: **4/20 (20%)** —
it leaked deprecated v1 APIs into most answers. Latency on 3 questions:
SpecGuard 7.45s average vs naive 0.98s; retrieval itself is under a second,
generation with larger verified context dominates. Correctness is traded
for latency, honestly measured.

Real-document check (`python -m app.sop_compare`): 12 questions on a real
institute hostel SOP PDF. SpecGuard 11/12 with verified citations, naive
RAG 12/12 by answer content; SpecGuard's one miss was a citation rejected
over PDF text spacing (`Minimum95%`), fixed by normalizing the verifier.

Long-document check: a 10-page hostel SOP sample PDF
(`sample_data/hostel_sop_sample.pdf`) with long sections was also tested.
SpecGuard answered questions from deep inside sections with verified
citations and abstained on questions the SOP does not cover. A naive RAG
baseline on the same SOP also answered correctly — with a single document
version, SpecGuard's advantage is verifiability (code-checked citations)
and guaranteed abstention, plus version safety when documents change.

## Tech stack

Python · rank-bm25 · sentence-transformers
(`paraphrase-multilingual-MiniLM-L12-v2`) · PostgreSQL + pgvector ·
cross-encoder (`mmarco-mMiniLMv2-L12-H384-v1`) · Gemini (`gemini-2.5-flash`)
· Pydantic · FastAPI · pypdf · python-docx · Docker

## Status

Full pipeline working end to end and containerized
(ingestion → version filter → chunking → hybrid search → reranking →
LLM generation → verified citation → FastAPI → Docker), scoring 35/36 on
the golden dataset with 14 unit tests passing and RAGAS faithfulness 1.0
on an 8-question sample.
Baseline comparison done: 66.7% naive RAG vs 97.2% SpecGuard.
