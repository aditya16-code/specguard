# SpecGuard — Version-Aware, Citation-Grounded RAG Engine

[![CI](https://github.com/aditya16-code/specguard/actions/workflows/ci.yml/badge.svg)](https://github.com/aditya16-code/specguard/actions/workflows/ci.yml)

### Retrieval · Verification · Abstention · Evaluation-Engineered GenAI Backend

> **A version-aware RAG engine that answers only from the current version of a document, proves every answer with a code-verified citation, and says "I don't know" instead of hallucinating — built for environments where policies change frequently and wrong answers are costly.**

---

## Contents

1. [Problem Statement](#1-problem-statement)
2. [The Solution & Architecture](#2-the-solution--architecture)
3. [Key Features](#3-key-features)
4. [Tech Stack & Why](#4-tech-stack--why-each-component-was-chosen)
5. [Evaluation — Measured, Not Claimed](#5-evaluation--measured-not-claimed)
6. [Project Structure](#6-project-structure)
7. [API](#7-api)
8. [Security & Cost Notes](#8-security--cost-notes)
9. [Known Limitations](#9-known-limitations)
10. [Status](#10-status)

**Headline results (all measured, details in Section 5):** 97.2% vs 66.7% naive baseline on a 36-question golden dataset · 95% vs 20% version purity on 20 real Pydantic breaking changes · RAGAS faithfulness 1.0 (8-question sample) · 19 unit tests passing · 7.45s average latency, honestly reported.

---

## 1. Problem Statement

Enterprise policies, SOPs, compliance documents and API specifications update constantly. A normal RAG system mixes old and new versions into one vector pool, retrieves whichever chunk looks similar, and lets the LLM answer freely. That design breaks in three ways:

### 1.1 Stale-Version Answers

Refund Policy v1.0 (2025) said a 30-day return window; v2.0 (2026) says 15 days. A naive RAG system holding both versions can answer "30 days", or worse, present both values and leave the decision to the user. Measured in this project: a naive baseline returned conflicting old+new values in **68% of answerable responses** on the golden dataset.

### 1.2 Unverified Citations

An LLM can quote a sentence that does not exist in the source document. Asking the same LLM "is your quote correct?" is not verification. Without a deterministic check, a fabricated citation looks exactly like a real one.

### 1.3 Hallucinated Answers to Unanswerable Questions

When the document does not contain the answer, a plain RAG chatbot often invents one from a similar-looking chunk. In compliance, HR and legal settings, a confident wrong answer is worse than no answer.

---

## 2. The Solution & Architecture

SpecGuard fixes each failure with a code-enforced rule, not a prompt request:

| Failure in Naive RAG | SpecGuard Solution |
|---|---|
| Old and new versions mixed in one pool | **Metadata version filter before retrieval** — only `status: active` documents are indexed, so stale clauses never enter the candidate pool |
| LLM quotes may be fabricated | **Deterministic citation verification** — backend code checks every quote exists in the retrieved parent section; unverified answers are rejected |
| Similar-looking question, no real answer | **Two-layer abstention** — reranker score threshold stops unrelated questions before the LLM call; the LLM's `answerable` flag stops the rest |
| Keyword search misses meaning, vector search misses exact terms | **Hybrid search** — BM25 + multilingual embeddings fused with Reciprocal Rank Fusion, then cross-encoder reranking |
| Long sections weaken embeddings | **Parent-child chunking** — small child chunks for precise search, full parent section for LLM context |
| "It works" claimed without proof | **Measured evaluation** — golden dataset, naive baseline, version-purity check, RAGAS, unit tests, latency profiling |

```mermaid
flowchart LR
    A[Documents: MD / PDF / DOCX] --> B[Metadata Registry]
    B --> C{Active version?}
    C -- No --> X[Skipped, never indexed]
    C -- Yes --> D[Parent-Child Chunking]
    D --> E[BM25 Index]
    D --> F[Embeddings -> PostgreSQL/pgvector]
    G[User Question] --> H[Hybrid Search + RRF]
    E --> H
    F --> H
    H --> I[Cross-Encoder Reranking]
    I --> J{Score below -5?}
    J -- Yes --> K[I don't know - no LLM call]
    J -- No --> L[Gemini: answer + quotes, Pydantic-validated]
    L --> M{Answerable?}
    M -- No --> K
    M -- Yes --> N{Citation verified in source?}
    N -- No --> O[Rejected]
    N -- Yes --> P[Answer + Citation + Version]
```

---

![SpecGuard architecture](docs/architecture.png)

## 3. Key Features

### 3.1 Version Filtering Before Retrieval

Every document carries metadata: `doc_id`, `version`, `effective_date`, `status`. Markdown files carry it as frontmatter; PDF/DOCX files get it from a registry (`sample_data/documents.json`) because real documents have no frontmatter. A document without registered metadata is skipped — the version is never guessed. Only active versions are chunked and indexed.

### 3.2 Parent-Child Chunking

Documents split on headings (including numbered headings like `3. Entry, Exit and Attendance` in real SOPs). Each section is the **parent**; it is split into small **child** chunks of a sentence or two for indexing. Search matches the precise child; the LLM reads the full parent. Search small, read big.

### 3.3 Hybrid Search with Reciprocal Rank Fusion

BM25 catches exact terms, codes and version numbers. Multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`, stored in PostgreSQL/pgvector) catch meaning — including Hinglish questions against English documents. The two rankings are fused with RRF (`1 / (60 + rank + 1)`) because raw scores live on different scales, ranks do not.

### 3.4 Cross-Encoder Reranking

A multilingual cross-encoder (`mmarco-mMiniLMv2-L12-H384-v1`) reads the question and each candidate together and re-orders them. The top 3 parent sections go to the LLM. The best rerank score also drives abstention: below **-5** (tuned on measured scores, not intuition), the system refuses without spending an LLM call.

### 3.5 Structured Generation with Pydantic Validation

Gemini (`gemini-2.5-flash`) receives only the retrieved sections and must return JSON: `answerable`, `answer`, `quotes`. The output is validated against a Pydantic schema; malformed output triggers a retry with backoff instead of a crash. Multi-part answers return one quote per claim, and **every** quote is verified.

### 3.6 Deterministic Citation Verification

Backend code normalizes each quote and checks it exists in a retrieved parent section. The response carries the quote, its section and the document version. If any quote cannot be verified, the whole answer is rejected. The LLM is never trusted to grade its own evidence.

### 3.7 Historical As-Of Queries

Ask what the policy said on a past date: `POST /ask` with
`"as_of": "2025-06-01"` selects, per document, the version effective on
that date and answers from it — the refund window returns 30 days from
v1.0, while a present-day query returns 15 days from v2.0. Version
awareness works in both directions: current answers never leak stale
text, and historical answers are still available on request.

### 3.8 Document Ingestion Endpoint

`POST /ingest` accepts a PDF/DOCX/Markdown upload with `doc_id`, `title`,
`version`, `effective_date` and `status`, stores the file and registers
its metadata. Metadata comes from the uploader, never guessed.

### 3.9 Caching, Observability and Decoupled Startup

Repeated questions are served from an in-memory cache (single instance;
Redis is the scale-out path). Every answer emits a structured JSON log
with retrieval, rerank and total milliseconds. Importing the code does
not touch the database: chunk sync into pgvector happens once in the
FastAPI lifespan, through a connection pool, with an in-memory vector
fallback so tests and CI run without Postgres.

### 3.10 Two-Layer Abstention

Layer 1: reranker threshold before the LLM call — saves cost and blocks unrelated questions. Layer 2: the LLM's `answerable` flag after reading the sections — blocks similar-looking questions whose answer is absent (for example, maternity leave asked against a leave policy that does not cover it). Abstention is a feature, not a failure.

---

## 4. Tech Stack & Why Each Component Was Chosen

| Layer | Technology | Why |
|---|---|---|
| Language | Python 3.12 | Fast iteration, strongest GenAI ecosystem |
| API | FastAPI + Uvicorn | Typed request/response, automatic `/docs` |
| Validation | Pydantic v2 | LLM output and API requests validated against schemas |
| Keyword search | rank-bm25 | Exact terms, codes, version numbers |
| Embeddings | sentence-transformers `paraphrase-multilingual-MiniLM-L12-v2` | Meaning search, Hinglish support, 384-dim vectors |
| Vector store | PostgreSQL 16 + pgvector | Persistent vectors, SQL cosine search, production-shaped |
| Reranker | `mmarco-mMiniLMv2-L12-H384-v1` cross-encoder | Precision on top candidates, abstention signal |
| LLM | Gemini `gemini-2.5-flash` via google-genai | Strong free tier, structured JSON output |
| Ingestion | Hand-written frontmatter parser, pypdf, python-docx | Markdown, PDF and DOCX with registry metadata |
| Evaluation | Golden dataset, RAGAS, naive baseline | Measured quality, not vibes |
| Testing | pytest (19 tests) | Refactors and migrations guarded |
| Deployment | Docker + Docker Compose | One-command database and app container |
| CI | GitHub Actions | Every push runs the test suite on a clean machine; badge at the top |

---

## 5. Evaluation — Measured, Not Claimed

![Evaluation results](docs/evaluation.png)

### 5.1 Golden Dataset vs Naive Baseline

36 questions (answerable, stale-version traps, semantic paraphrases, Hinglish, should-abstain) over five sample policies. The naive baseline has no version filter, vector-only retrieval, no citation check and no enforced abstention.

| System | Score | Conflicting old+new answers |
|---|---|---|
| Naive RAG baseline | 24/36 = 66.7% | 17/25 answerable (68%) |
| SpecGuard | 35/36 = 97.2% | 0 |

The one SpecGuard failure was an LLM over-refusal, fixed via prompt and verified individually afterwards. A 36/36 claim is not made because no full run measured it.

### 5.2 Version-Purity Check (Real Breaking Changes)

20 questions on real Pydantic v1.10 → v2.x breaking changes (`.dict()` → `.model_dump()`, `@validator` → `@field_validator`, `class Config` → `model_config`, and 17 more), scored for **version purity**: the current v2 API must be present and the deprecated v1 API absent.

| System | Version-pure answers |
|---|---|
| Naive RAG | 4/20 = 20% |
| SpecGuard | 19/20 = 95% |

A lenient substring check scored both systems 95% — because naive RAG dumped both versions into most answers. Accuracy alone hid the contamination; purity exposed it.

### 5.3 RAGAS

Gemini as judge, 8 answerable questions: **faithfulness 1.0000, context precision 0.9286, context recall 1.0000**. Small sample, same model family as generator — reported with that caveat.

### 5.4 Real-Document Check

12 questions on a real institute hostel SOP PDF: SpecGuard 11/12 with verified citations, naive RAG 12/12 by answer content. SpecGuard's one miss was a citation rejected over PDF text spacing (`Minimum95%` vs `Minimum 95%`), fixed by normalizing the verifier. On a single-version document, naive RAG answers well; SpecGuard's advantage is verifiability, guaranteed abstention, and version safety when documents change.

### 5.5 Latency (Honest Trade-off)

| System | Average latency (3 questions) |
|---|---|
| Naive RAG | 0.98s |
| SpecGuard | 7.45s |

Retrieval itself is under a second (hybrid search 0.27s, reranking 0.35s); generation with larger verified context dominates. Correctness is traded for latency, measured and stated. Profiling also caught a real bug: `localhost` in `DATABASE_URL` caused a 60-second IPv6 timeout on Windows; using `127.0.0.1` cut hybrid search from 60.20s to 0.27s.

### 5.6 Retrieval Evaluation (No LLM Calls)

86 labeled questions (direct, paraphrase, Hinglish and typo variants)
measured against the expected section, retrieval only:

| Metric | Before | After |
| --- | --- | --- |
| Recall@3 / Hit@3 | 72.1% | **81.4%** |
| MRR | 0.690 | **0.814** |
| Stale-chunk leakage | 0/86 | **0/86** |

The improvement came from inspecting misses: Hinglish query expansion
("chhutti" also searches "leave") and giving the reranker the section
title with the chunk text. Reproduce with `python -m app.retrieval_eval`.

### 5.7 Unit Tests

19 pytest tests cover version filtering, stale-number exclusion across Markdown/PDF/DOCX, citation verification (real quote accepted, fake quote rejected), stopword removal, semantic retrieval, abstention, Pydantic schema validation and parent-child chunking.

---

## 6. Project Structure

```text
specguard/
├── main.py                  # FastAPI app: GET /health, POST /ask
├── read_documents.py        # Compatibility wrapper, runs evaluation
├── golden_dataset.json      # 36-question evaluation set
├── Dockerfile
├── docker-compose.yml       # PostgreSQL + pgvector
├── requirements.txt
├── app/
│   ├── ingestion.py         # MD/PDF/DOCX loading, registry, version filter, chunking
│   ├── retrieval.py         # BM25, embeddings, pgvector, RRF, reranking
│   ├── generation.py        # Gemini, Pydantic schema, citation verification, abstention
│   ├── evaluation.py        # Golden dataset scoring
│   ├── baseline.py          # Naive RAG baseline (36 questions)
│   ├── pydantic_compare.py  # Version-purity check (20 questions)
│   ├── sop_compare.py       # Real hostel SOP comparison
│   ├── latency_check.py     # Latency measurement
│   └── ragas_eval.py        # RAGAS evaluation
├── sample_data/             # Versioned policies, SOPs, Pydantic guides, documents.json registry
└── tests/
    └── test_specguard.py    # 19 unit tests
```

---

## 7. API

- `GET /health` — returns `{"status": "ok"}`
- `POST /ask` — body `{"question": "..."}`, optionally `"as_of": "YYYY-MM-DD"` for historical queries; returns the answer with citations, section, document version, `doc_id` and `verified` flag; abstains with `verified: false` when evidence is missing or unverified
- `POST /ingest` — multipart upload (`file`, `doc_id`, `title`, `version`, `effective_date`, `status`) to add a document with registered metadata

Run locally (requires `GEMINI_API_KEY` and `DATABASE_URL` in a local `.env`, see `.env.example`):

```bash
docker compose up -d        # PostgreSQL + pgvector
uvicorn main:app --reload
```

Or with Docker (the API key is passed in from outside the image, never baked in):

```bash
docker compose up -d
docker build -t specguard .
docker run -p 8000:8000 --env-file .env specguard
```

Note: inside the app container, `DATABASE_URL` must point at `host.docker.internal` instead of `localhost` to reach the database. On Windows, use `127.0.0.1` instead of `localhost` locally to avoid an IPv6 connection timeout.

Then open `http://127.0.0.1:8000/docs` to try the endpoints.

---

## 7.1 Example

Request:

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d "{\"question\": \"What is the return window?\"}"
```

Response shape (answer text varies, structure does not):

```json
{
  "question": "What is the return window?",
  "answer": "Customers may return any product within 15 days of delivery.",
  "citation": "Customers may return any product within a 15 days return window from the delivery date.",
  "citations": [{"quote": "...", "section": "Return Window", "version": "v2.0"}],
  "section": "Return Window",
  "version": "v2.0",
  "verified": true
}
```

An unanswerable question returns `"verified": false` with an "I don't know" answer instead of a guess.

---

## 8. Security & Cost Notes

- API keys live only in `.env` (git-ignored, docker-ignored), passed to containers from outside. `.env.example` holds placeholders only.
- Abstention before the LLM call means unrelated questions cost zero LLM tokens.
- Evaluation is paced for free-tier rate limits; transient API errors retry with backoff.
- The local database credentials in `docker-compose.yml` are for development only.
- There is no authentication on the API yet; do not expose it publicly as-is.
- Cost per answered question is one Gemini call; abstention before the LLM
  call costs nothing. No total-cost claim is made because free-tier usage
  was not billed or measured.

---

## 9. Known Limitations

- The chunks table is rebuilt on server startup; production ingestion would be separate and incremental. Documents added through `/ingest` are indexed after a restart.
- No authentication yet — do not expose the API publicly. No OCR for scanned PDFs and no page-number citations yet.
- Sample and real documents share one index; document scoping/filtering is future work, so retrieval can mix similar documents.
- The answer cache is in-memory and per-instance; Redis is the scale-out path. Streaming responses are not implemented, and latency is higher than naive RAG by design (measured in Section 5.5).
- Historical as-of queries search in memory rather than through pgvector; fine at this scale, not yet optimized for large corpora.
- Heading detection for PDF/DOCX is heuristic and can mis-split unusual layouts, tables or wrapped headings.
- Evaluation sets are small (36 / 20 / 12 / 8 questions) and the RAGAS judge is the same model family as the generator; numbers are reported with those caveats.
- Single-worker assumption: multiple Uvicorn workers would each rebuild the chunks table and desync in-memory chunk IDs.

---

## 9.1 Design Decisions & Trade-offs

| Decision | Alternative | Why this way |
|---|---|---|
| Filter versions before retrieval | Retrieve everything, ask LLM to pick newest | Stale text in context leaks into answers; measured 68% conflicting answers in the baseline |
| Verify citations with code | Ask LLM to self-check | Deterministic string containment cannot be talked into passing |
| Abstain below a measured threshold | Always answer | A wrong compliance answer costs more than no answer; threshold tuned on score distribution |
| Hybrid BM25 + vector with RRF | Vector only | Exact terms and codes need keyword search; ranks fuse cleanly, raw scores do not |
| Top-3 parent sections as context | Top-1 chunk | One ranking mistake should not block the answer; cost is higher latency, measured in Section 5.5 |
| Registry metadata for PDF/DOCX | Guess version from filename/text | Guessing a version is how stale answers are born |

## 9.2 Reproducing the Numbers

```bash
pytest -v                          # 19 unit tests, no LLM calls
python read_documents.py           # golden dataset, 36 questions
python -m app.baseline             # naive baseline, same 36 questions
python -m app.pydantic_compare     # version purity, 20 questions
python -m app.sop_compare          # real hostel SOP, 12 questions
python -m app.latency_check        # latency, 3 questions
python -m app.ragas_eval           # RAGAS, 8 questions
```

Evaluation scripts call Gemini and are paced for free-tier rate limits
(15 requests/minute observed); a full run takes a few minutes.

## 9.3 Troubleshooting

| Issue | Cause | Fix |
|---|---|---|
| Every query takes ~60s | `localhost` in `DATABASE_URL` resolves to IPv6 first on Windows; Docker database listens on IPv4 | Use `127.0.0.1` in `DATABASE_URL` |
| `KeyError: DATABASE_URL` | `.env` missing the variable | Copy from `.env.example`, no quotes around values |
| Connection refused on port 5432 | Database container stopped | `docker compose up -d` |
| Gemini 503 / 429 during evaluation | Free-tier demand/rate limit | Retry-with-backoff handles it; evaluation is paced at 3s per question |
| Docker container cannot reach database | `localhost` inside a container is the container itself | Point `DATABASE_URL` at `host.docker.internal` |

---

## 10. Status

Full pipeline working end to end: ingestion → version filter → parent-child chunking → hybrid search → reranking → LLM generation → verified citations → two-layer abstention → FastAPI → Docker. Measured: 97.2% vs 66.7% naive baseline on the golden dataset, 95% vs 20% version purity on real Pydantic breaking changes, RAGAS faithfulness 1.0 on an 8-question sample, 19 unit tests passing.
