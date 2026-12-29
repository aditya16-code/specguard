"""Latency: 10 questions, SpecGuard end-to-end, Groq generation."""
import statistics
import time

from app.generation import answer_question

QUESTIONS = [
    "What is the return window?",
    "How many days of annual leave do employees get?",
    "What is the meal expense limit?",
    "Saal mein kitni chhutti milti hai?",
    "What is the password expiry period?",
    "How long is the notice period?",
    "What does model_dump do in Pydantic v2?",
    "Refund kitne din mein aayega?",
    "What is the work from home policy?",
    "What is the travel approval limit?",
]


def main():
    times = []
    for q in QUESTIONS:
        start = time.perf_counter()
        result = answer_question(q)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        print(f"{elapsed:.2f}s verified={result.get('verified')} {q}")
        time.sleep(3)
    print(f"\nAverage: {statistics.mean(times):.2f}s  Median: {statistics.median(times):.2f}s  Min: {min(times):.2f}s  Max: {max(times):.2f}s")


if __name__ == "__main__":
    main()
