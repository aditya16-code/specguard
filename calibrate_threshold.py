"""Print Layer-1 scores for answerable vs unanswerable queries.

Run on the demo-lite branch with real GROQ/GEMINI keys in .env:
    python calibrate_threshold.py
Pick COSINE_ABSTENTION_THRESHOLD (or ABSTENTION_THRESHOLD for an API
reranker) between the two groups, then set it in render.yaml.
"""
from app.generation import translate_query
from app.retrieval import hybrid_search, last_timings, rerank

ANSWERABLE = [
    "What is the return window?",
    "How many days do I have to send the product back?",
    "Khana khane ke liye roz kitna allowance milta hai?",
    "What is the meal allowance per day?",
    "How many days of annual leave do employees get?",
]
UNANSWERABLE = [
    "What is the salary of the CEO?",
    "Is there a swimming pool in the office?",
    "What is the maternity leave policy?",
    "What is the stock price today?",
]

for label, questions in (("ANSWERABLE", ANSWERABLE), ("UNANSWERABLE", UNANSWERABLE)):
    print(f"\n{label}")
    for question in questions:
        search_q = translate_query(question)
        top = rerank(search_q, hybrid_search(search_q, top_k=20), top_k=3)
        score = top[0][1] if top else None
        print(f"  {score:.3f}  [{last_timings.get('rerank_backend')}]  {question}")
