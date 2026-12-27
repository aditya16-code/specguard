"""Golden-dataset evaluation."""
import json
import time
from pathlib import Path

from app.generation import answer_question


def evaluate():
    dataset = json.loads(Path("golden_dataset.json").read_text(encoding="utf-8"))
    passed = 0
    for item in dataset:
        result = answer_question(item["question"])
        if item["should_answer"]:
            expected = item["expected_contains"]
            if isinstance(expected, str):
                expected = [expected]
            ok = result["verified"] and any(word.lower() in result["answer"].lower() for word in expected)
        else:
            ok = not result["verified"]
        passed += ok
        print("PASS" if ok else "FAIL", "|", item["question"], "|", result.get("rerank_score", "-"), "|", result["answer"])
        time.sleep(3)  
    print(f"Score: {passed}/{len(dataset)}")

