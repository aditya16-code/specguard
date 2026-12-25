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
5. **Citation verification** — backend code checks that the quoted text
   actually exists in the source chunk. No unverified quotes.
6. **Abstention** — if the documents don't contain the answer, SpecGuard says
   "I don't know" instead of hallucinating.

## Tech stack

Python · rank-bm25 · sentence-transformers (`all-MiniLM-L6-v2`) · FAISS ·
cross-encoder (`ms-marco-MiniLM-L-6-v2`)

## Status

🚧 Under construction — core retrieval pipeline working
(version filter → chunking → hybrid search → reranking → verified citation).
Next: LLM generation with structured output, RAGAS evaluation, FastAPI backend.
