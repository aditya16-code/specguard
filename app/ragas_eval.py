"""RAGAS evaluation: faithfulness, context precision and context recall.

Uses Gemini as the judge LLM on a small subset of answerable questions,
because every metric costs judge LLM calls.
"""
import json
import os
import time
from pathlib import Path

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
    ("How long does a refund take?", "Refunds are issued within 5 business days to the original payment method."),
    ("Where is the refund sent?", "Refunds are sent to the original payment method."),
    ("How many sick leaves are allowed per year?", "Employees are entitled to 12 days of sick leave per year."),
    ("How many days in advance should I apply for leave?", "Leave requests must be submitted at least 5 days in advance."),
    ("What is the hotel expense limit per night?", "Employees may claim hotel expenses up to 5000 rupees per night."),
    ("What is the expense claim deadline?", "Expense claims must be submitted within 15 days of the expense date."),
    ("What is the cab fare limit?", "Employees may claim up to 1000 rupees per trip for cab fare."),
    ("Which flight class is allowed?", "Employees may book economy class flights for official travel."),
    ("What is the airport transfer claim limit?", "Employees may claim up to 1500 rupees per trip for airport transfer."),
    ("How often must I change my password?", "Passwords must be changed every 60 days."),
    ("How do I convert a Pydantic model to a dict?", "In Pydantic v2, use the model_dump() method."),
    ("How do I convert a model to JSON?", "In Pydantic v2, use the model_dump_json() method."),
    ("How do I parse a dictionary into a model?", "In Pydantic v2, use model_validate()."),
    ("Which decorator validates a field?", "In Pydantic v2, the field_validator decorator validates a field."),
    ("How do I configure a Pydantic model?", "In Pydantic v2, configure a model with model_config."),
    ("Where is BaseSettings imported from?", "In Pydantic v2, BaseSettings is imported from pydantic_settings."),
    ("How do I copy a model?", "In Pydantic v2, use the model_copy() method."),
    ("Which setting allows ORM objects?", "In Pydantic v2, from_attributes=True in model_config allows ORM objects."),
    ("Saal mein kitni chhutti milti hai?", "Employees are entitled to 24 days of annual leave per year."),
    ("Khana khane ke liye roz kitna allowance milta hai?", "Employees are entitled to a meal allowance of 800 rupees per day."),
    ("Hotel ka kharcha kitna claim kar sakte hain?", "Employees may claim hotel expenses up to 5000 rupees per night."),
    ("Password kab badalna padta hai?", "Passwords must be changed every 60 days."),
]


CACHE = Path(__file__).resolve().parent.parent / "ragas_dataset_cache.json"


def build_dataset():
    if CACHE.exists():
        print("Using cached answers from", CACHE.name)
        return Dataset.from_dict(json.loads(CACHE.read_text(encoding="utf-8")))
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
    CACHE.write_text(json.dumps(rows), encoding="utf-8")
    return Dataset.from_dict(rows)


def main():
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    judge = llm_factory("gemini-3.1-flash-lite", provider="google", client=client)
    metrics = [
        Faithfulness(llm=judge),
        ContextPrecision(llm=judge),
        ContextRecall(llm=judge),
    ]
    import sys
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    dataset = build_dataset().select(range(start, min(start + count, 30)))
    print(f"Evaluating questions {start}-{start + len(dataset) - 1} ({len(dataset) * 3} judge jobs)")
    results = evaluate(
        dataset,
        metrics=metrics,
        run_config=RunConfig(max_workers=1, timeout=300, max_retries=10, max_wait=90),
    )
    print(results)


if __name__ == "__main__":
    main()
