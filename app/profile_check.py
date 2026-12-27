"""Profile retrieval stages without LLM calls."""
import time

from app.retrieval import hybrid_search, rerank

q = "How do I convert a Pydantic model to a dict?"
start = time.time()
candidates = hybrid_search(q, top_k=10)
print(f"hybrid_search: {time.time()-start:.2f}s, candidates={len(candidates)}")
start = time.time()
ranked = rerank(q, candidates, top_k=3)
print(f"rerank: {time.time()-start:.2f}s")
print([(c['title'], round(s,2)) for c,s in ranked])
