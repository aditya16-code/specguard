"""RAGAS evaluation: faithfulness, context precision and context recall.

Uses Gemini as the judge LLM on a small subset of answerable questions,
because every metric costs judge LLM calls.
"""
import os
import time

from datasets import Dataset
from dotenv import load_dotenv
from google import genai
from ragas import RunConfig, evaluate
from ragas.llms import llm_factory
from ragas.metrics import ContextPrecision, ContextRecall, Faithfulness

from app.generation import answer_question
from app.retrieval import all_chunks, hybrid_search, rerank

load_dotenv()

SAMPLES = [
    ("What is the return window?", "Customers may return any product within a 15 days return window from the delivery date."),
    ("How many days of annual leave do employees get?", "Employees are entitled to 24 days of annual leave per year."),
    ("What is the meal allowance per day during business travel?", "Employees are entitled to a meal allowance of 800 rupees per day during business travel."),
    ("How many days in advance must flight tickets be booked?", "Flight tickets must be booked at least 7 days in advance."),
    ("How long must my password be?", "Employee passwords must be at least 12 characters long."),
    ("Can I work from home?", "Employees may work from home up to 2 days per week with manager approval."),
    ("What is the travel insurance cover amount?", "Employees are provided travel insurance cover of 1000000 rupees."),
    ("How do I enable two factor authentication?", "Employees must enable two factor authentication using an authenticator app."),
]


def build_dataset():
    rows = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    for question, reference in SAMPLES:
        candidates = hybrid_search(question, top_k=len(all_chunks))
        top_chunks = rerank(question, candidates, top_k=3)
        result = answer_question(question)
        rows["question"].append(question)
        rows["answer"].append(result["answer"])
        rows["contexts"].append([chunk["text"] for chunk, _ in top_chunks])
        rows["ground_truth"].append(reference)
        print("Answered:", question)
        time.sleep(3)  # free-tier limit is 15 LLM requests per minute
    return Dataset.from_dict(rows)


def main():
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    judge = llm_factory("gemini-2.5-flash", provider="google", client=client)
    metrics = [
        Faithfulness(llm=judge),
        ContextPrecision(llm=judge),
        ContextRecall(llm=judge),
    ]
    dataset = build_dataset()
    results = evaluate(
        dataset,
        metrics=metrics,
        run_config=RunConfig(max_workers=2, timeout=300),
    )
    print(results)


if __name__ == "__main__":
    main()
