# SpecGuard — Version-Aware, Citation-Grounded RAG Engine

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

**Headline results (all measured, details in Section 5):** accuracy **~74% → 92%** vs naive baseline on a 100-question end-to-end eval (Groq `gpt-oss-20b` generation, Gemini Flash-Lite query translation) · retrieval Recall@3 **72.1% → 81.4%**, stale leakage 0/86 · RAGAS faithfulness 0.96 · 22 unit tests.

## Live Demo

**Try it: https://specguard-3aif.onrender.com** (free tier — first load after inactivity can take about a minute to wake).

The public demo runs the `demo-lite` branch: the same version filtering, document scoping, citation verification, two-layer abstention and guardrails, but with API embeddings (Jina) + Jina reranking and in-memory search so it fits Render's 512 MB free tier. The full local pipeline on `main` (MiniLM embeddings + cross-encoder reranking + PostgreSQL/pgvector) is what the evaluation numbers below were measured on. Demo uploads are password-gated and reset on restart.

### Demo Screenshots

| Current Version (`v2.0` — Verified) | Historical Query (`as_of: 2025-06-01` → `v1.0`) |
|---|---|
| ![Current version verified answer](docs/demo-v2-verified.png) | ![Historical as-of query returning v1.0](docs/demo-as-of-v1.png) |

| Hinglish Query | Abstention (`I don't know`) |
|---|---|
| ![Hinglish query verified answer](docs/demo-hinglish.png) | ![Unanswerable question abstained](docs/demo-abstained.png) |

| Prompt-Injection Guardrail (`0 ms`) | Admin Upload (Password-Gated, Live Reload) |
|---|---|
| ![Prompt injection blocked in 0 ms](docs/demo-guardrail.png) | ![Password-gated admin document upload](docs/demo-admin-ingest.png) |

---

## 1. Problem Statement

An employee asks the company chatbot: *"What is the return window?"*

The refund policy changed last year — v1.0 said **30 days**, v2.0 says **15 days**. Both PDFs still sit in the document store. A normal RAG system retrieves whichever chunk looks most similar and lets the LLM answer freely, so the employee may hear "30 days", "15 days", or both at once. If they act on the wrong one, the company pays for it.

The same pattern repeats wherever documents change and wrong answers are costly: HR policies, hostel SOPs, compliance rules, API documentation. Three failures make plain RAG unsafe there:

### 1.1 Stale-Version Answers

Old and new versions are mixed into one vector pool, so retrieval cannot tell current text from superseded text. Measured in this project: a naive baseline frequently returned conflicting old+new values in the same answer on the 100-question evaluation.

### 1.2 Unverified Citations

An LLM can quote a sentence that does not exist in the source document. Asking the same LLM "is your quote correct?" is not verification. Without a deterministic check, a fabricated citation looks exactly like a real one.

### 1.3 Hallucinated Answers to Unanswerable Questions

When the document does not contain the answer, a plain RAG chatbot often invents one from a similar-looking chunk. In compliance, HR and legal settings, a confident wrong answer is worse than no answer.

SpecGuard is built for exactly this setting: **answer only from the current version, prove it with a code-verified citation, and refuse when the evidence is missing.**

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
    G[User Question] --> QT[Hinglish? Gemini Flash-Lite translation]
    QT --> H[Hybrid Search + RRF]
    E --> H
    F --> H
    H --> I[Cross-Encoder Reranking]
    I --> J{Score below -5?}
    J -- Yes --> K[I don't know - no LLM call]
    J -- No --> L[Groq gpt-oss-20b: answer + quotes, Pydantic-validated]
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

Groq (`openai/gpt-oss-20b`) receives only the retrieved sections and must return JSON: `answerable`, `answer`, `quotes`. The output is validated against a Pydantic schema; malformed output triggers a retry with backoff instead of a crash. Multi-part answers return one quote per claim, and **every** quote is verified.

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
fallback so tests run without Postgres.

### 3.10 Guardrails, Document Scoping and Live Demo

Every question first passes guardrails (`app/guardrails.py`): prompt-injection patterns, unsafe-content filtering and a 20 questions/minute rate limit; 5/5 adversarial test prompts are blocked before retrieval. An optional `doc_id` scope filters the search pool to one document **before** retrieval (API field and demo dropdown), so similar documents cannot mix. The Gradio demo shows VERIFIED/ABSTAINED status, document version, rerank score, latency and the exact quoted citation; on abstention it suggests a clearer phrasing in the input placeholder instead of silently rewriting the question. Password-gated ingestion hot-reloads the index without a restart.

### 3.11 Two-Layer Abstention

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
| Generation LLM | Groq `openai/gpt-oss-20b` | Fast inference, JSON mode, Pydantic-validated |
| Query translation | Gemini `gemini-3.5-flash-lite` | Hinglish questions translated before retrieval |
| RAGAS judge | Gemini `gemini-3.1-flash-lite` | Different family from the Groq generator for judging |
| Ingestion | Hand-written frontmatter parser, pypdf, python-docx | Markdown, PDF and DOCX with registry metadata |
| Evaluation | Golden dataset, RAGAS, naive baseline | Measured quality, not vibes |
| Testing | pytest (22 tests) | Refactors and migrations guarded |
| Deployment | Docker + Docker Compose | One-command database and app container |

---

## 5. Evaluation — Measured, Not Claimed

![Evaluation results](docs/evaluation.png)

### 5.1 100-Question End-to-End Evaluation (Current System)

100 questions (normal, Hinglish, typo, multi-part, stale-version traps and 20 should-abstain) over the sample policies, real hostel SOP and Pydantic guides. Generation: Groq `openai/gpt-oss-20b`. Hinglish questions are translated to English before retrieval by Gemini `gemini-3.5-flash-lite`; English-looking questions skip translation via a regex/marker check. The naive baseline uses the same model and questions with no version filter, vector-only retrieval, no translation, no reranking, no citation check and no enforced abstention.

| System | Score |
|---|---|
| Naive RAG baseline | ~74/100 = **~74%** (see scoring note) |
| SpecGuard | **92/100 = 92%** |

That is **+18 percentage points** over the baseline on identical questions and the identical generation model.

Scoring note: the baseline abstained correctly on 16 of 20 unanswerable questions but in different wording ("the document does not mention..."), which strict string scoring counted as failures (~58/100 strict). The ~74 figure counts those correct refusals, verified by reading the outputs. SpecGuard's 8 misses: Hinglish translation variance, English typos (translation is skipped for English-looking questions by design), one notice-period false answer, and document-mixing between sample and real SOPs.

Hinglish handling was measured during development: batch 1 improved **68% → 84%** (17/25 → 21/25, query expansion also applied in the reranker) → 96% on the larger model, **88%** (22/25) on the final `gpt-oss-20b` configuration. Dictionary expansion alone was a temporary fix; query translation is the general solution.

Reproduce: `python -m app.eval100 0 25` and `python -m app.baseline100 0 25` (batches of 25 for free-tier limits).

### 5.2 RAGAS

30 questions, Groq `gpt-oss-20b` answers, judge `gemini-3.1-flash-lite` (run in batches of 5 for free-tier limits):

| Metric | Score |
|---|---|
| Faithfulness | **0.9600** |
| Context precision | **0.8833** |
| Context recall | **0.9667** |

### 5.3 Latency (Honest Trade-off)

10 questions end-to-end on Groq `gpt-oss-20b` (including Hinglish translation where needed): **average 1.92s, median 1.61s, min 1.32s, max 3.67s** (first question includes warm-up). Retrieval and reranking together stay under a second on most questions; generation dominates. Profiling also caught a real bug: `localhost` in `DATABASE_URL` caused a 60-second IPv6 timeout on Windows; using `127.0.0.1` cut hybrid search from 60.20s to 0.27s.

### 5.4 Retrieval Evaluation (No LLM Calls)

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

### 5.5 Unit Tests

22 pytest tests cover version filtering, stale-number exclusion across Markdown/PDF/DOCX, citation verification (real quote accepted, fake quote rejected), stopword removal, semantic retrieval, abstention, Pydantic schema validation and parent-child chunking.

---

## 6. Project Structure

```text
specguard/
├── main.py                  # FastAPI app: GET /health, POST /ask
├── read_documents.py        # Compatibility wrapper, runs evaluation
├── golden_dataset.json      # 36-question evaluation set
├── golden_dataset_100.json  # 100-question end-to-end eval set
├── Dockerfile
├── docker-compose.yml       # PostgreSQL + pgvector
├── requirements.txt
├── app/
│   ├── ingestion.py         # MD/PDF/DOCX loading, registry, version filter, chunking
│   ├── retrieval.py         # BM25, embeddings, pgvector, RRF, reranking
│   ├── generation.py        # Groq generation, Gemini query translation, citation verification, abstention
│   ├── eval100.py           # 100-question end-to-end eval
│   ├── baseline100.py       # Naive baseline, same 100 questions
│   ├── evaluation.py        # Golden dataset scoring
│   ├── baseline.py          # Naive RAG baseline (36 questions)
│   ├── pydantic_compare.py  # Version-purity check (20 questions)
│   ├── sop_compare.py       # Real hostel SOP comparison
│   ├── latency_check.py     # Latency measurement
│   └── ragas_eval.py        # RAGAS evaluation
├── sample_data/             # Versioned policies, SOPs, Pydantic guides, documents.json registry
└── tests/
    └── test_specguard.py    # 22 unit tests
```

---

## 7. API

- `GET /health` — returns `{"status": "ok"}`
- `POST /ask` — body `{"question": "..."}`, optionally `"as_of": "YYYY-MM-DD"` for historical queries; returns the answer with citations, section, document version, `doc_id` and `verified` flag; abstains with `verified: false` when evidence is missing or unverified
- `POST /ingest` — multipart upload (`file`, `doc_id`, `title`, `version`, `effective_date`, `status`) to add a document with registered metadata

Run locally (requires `GROQ_API_KEY`, `GEMINI_API_KEY` and `DATABASE_URL` in a local `.env`, see `.env.example`):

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
- Cost per answered question is one Groq call (plus one Gemini translation call for Hinglish questions); abstention before the LLM
  call costs nothing. No total-cost claim is made because free-tier usage
  was not billed or measured.

---

## 9. Known Limitations

- The chunks table is rebuilt on server startup; production ingestion would be separate and incremental. Documents added through `/ingest` are indexed after a restart.
- No authentication yet — do not expose the API publicly. No OCR for scanned PDFs and no page-number citations yet.
- Sample and real documents share one index. Document scoping (`doc_id` on `/ask` and in the demo) filters the search pool to one document before retrieval; unscoped questions can still mix similar documents.
- The answer cache is in-memory and per-instance; Redis is the scale-out path. Streaming responses are not implemented, and latency is higher than naive RAG by design (measured in Section 5.3).
- Historical as-of queries search in memory rather than through pgvector; fine at this scale, not yet optimized for large corpora.
- Heading detection for PDF/DOCX is heuristic and can mis-split unusual layouts, tables or wrapped headings.
- English typos are not corrected because translation is skipped for English-looking questions. LLM steps vary between runs, so scores can move by a few questions.
- Single-worker assumption: multiple Uvicorn workers would each rebuild the chunks table and desync in-memory chunk IDs.

---

## 9.1 Design Decisions & Trade-offs

| Decision | Alternative | Why this way |
|---|---|---|
| Filter versions before retrieval | Retrieve everything, ask LLM to pick newest | Stale text in context leaks into answers; measured 68% conflicting answers in the baseline |
| Verify citations with code | Ask LLM to self-check | Deterministic string containment cannot be talked into passing |
| Abstain below a measured threshold | Always answer | A wrong compliance answer costs more than no answer; threshold tuned on score distribution |
| Hybrid BM25 + vector with RRF | Vector only | Exact terms and codes need keyword search; ranks fuse cleanly, raw scores do not |
| Top-3 parent sections as context | Top-1 chunk | One ranking mistake should not block the answer; cost is higher latency, measured in Section 5.3 |
| Registry metadata for PDF/DOCX | Guess version from filename/text | Guessing a version is how stale answers are born |

## 9.2 Reproducing the Numbers

```bash
pytest -v                          # 22 unit tests, no LLM calls
python -m app.eval100 0 25         # 100-question eval, batches of 25
python -m app.baseline100 0 25     # naive baseline, same questions
python -m app.ragas_eval           # RAGAS, 30 questions (answers cached)
```

Evaluation scripts call Groq/Gemini and are paced for free-tier rate limits (Groq daily request caps observed); run in batches.

## 9.3 Troubleshooting

| Issue | Cause | Fix |
|---|---|---|
| Every query takes ~60s | `localhost` in `DATABASE_URL` resolves to IPv6 first on Windows; Docker database listens on IPv4 | Use `127.0.0.1` in `DATABASE_URL` |
| `KeyError: DATABASE_URL` | `.env` missing the variable | Copy from `.env.example`, no quotes around values |
| Connection refused on port 5432 | Database container stopped | `docker compose up -d` |
| Groq/Gemini 503 / 429 during evaluation | Free-tier demand/rate limit | Retry-with-backoff handles transient errors; run evals in batches of 25 |
| Docker container cannot reach database | `localhost` inside a container is the container itself | Point `DATABASE_URL` at `host.docker.internal` |

---

## 10. Status

Full pipeline working end to end: ingestion → version filter → parent-child chunking → hybrid search → reranking → LLM generation → verified citations → two-layer abstention → FastAPI → Docker. Measured: 92/100 vs ~74/100 naive baseline on the 100-question end-to-end eval (Groq generation, Gemini query translation), retrieval Recall@3 81.4% with 0/86 stale leakage, 22 unit tests. RAGAS (30 questions, judge `gemini-3.1-flash-lite`): faithfulness 0.9600, context precision 0.8833, context recall 0.9667. Average latency 1.92s over 10 questions. Guardrails: prompt-injection/unsafe/rate-limit checks block 5/5 adversarial test prompts (verified=false). Document scoping: optional `doc_id` filters retrieval to one document before search (API + demo dropdown). Live demo deployed on Render free tier (demo-lite branch, Jina API embeddings + reranking): https://specguard-3aif.onrender.com — all four preset scenarios (current version, historical as-of, Hinglish, abstention) verified working live.
