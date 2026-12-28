"""100-question end-to-end evaluation, run in batches to respect free tier.
Usage: python -m app.eval100 0 25   (start, count)
"""
import json
import sys
import time
from pathlib import Path

from app.generation import answer_question

DATA = Path(__file__).resolve().parent.parent / "golden_dataset_100.json"


def main():
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    items = json.loads(DATA.read_text(encoding="utf-8"))[start:start + count]
    passed = 0
    for item in items:
        result = answer_question(item["question"])
        if item["should_answer"]:
            expected = item["expected_contains"]
            if isinstance(expected, str):
                expected = [expected]
            ok = result["verified"] and any(
                word.lower() in result["answer"].lower() for word in expected
            )
        else:
            ok = not result["verified"]
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} | {item['category']} | {item['question']} | {result['answer'][:110]}")
        time.sleep(3)
    print(f"\nBatch score: {passed}/{len(items)}")


if __name__ == "__main__":
    main()
