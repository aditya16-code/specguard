"""Retrieval-only evaluation: no LLM calls, runs in seconds.

Measures Recall@3 / Hit@3 / MRR against the expected section, and
stale-chunk leakage (superseded versions must never appear).
Run: python -m app.retrieval_eval
"""
from app.retrieval import hybrid_search, rerank

# (question, expected section title)
CASES = [
    ("What is the return window?", "Return Window"),
    ("How many days to send the product back?", "Return Window"),
    ("Product wapas karne ke liye kitne din milte hain?", "Return Window"),
    ("How long does a refund take?", "Refund Method"),
    ("When will I get my money back?", "Refund Method"),
    ("Where is the refund sent?", "Refund Method"),
    ("Refund kahan bheja jata hai?", "Refund Method"),
    ("How many days of annual leave?", "Annual Leave"),
    ("Vacation time per year?", "Annual Leave"),
    ("Saal mein kitni chhutti milti hai?", "Annual Leave"),
    ("How many sick leaves per year?", "Sick Leave"),
    ("Bimari ki chhutti kitni hai?", "Sick Leave"),
    ("How many days in advance to apply for leave?", "Leave Approval"),
    ("Leave approval process?", "Leave Approval"),
    ("Can I work from home?", "Work From Home"),
    ("Ghar se kaam kar sakte hain kya?", "Work From Home"),
    ("Meal allowance per day?", "Meal Allowance"),
    ("Daily food budget on travel?", "Meal Allowance"),
    ("Khana khane ke liye roz kitna allowance milta hai?", "Meal Allowance"),
    ("Hotel expense limit per night?", "Hotel Limit"),
    ("Hotel ka kharcha kitna claim kar sakte hain?", "Hotel Limit"),
    ("Expense claim deadline?", "Claim Deadline"),
    ("Kharcha claim karne ki aakhri tareekh?", "Claim Deadline"),
    ("Cab fare limit per trip?", "Cab Fare"),
    ("Taxi ka kitna paisa milega?", "Cab Fare"),
    ("Flight ticket advance booking days?", "Advance Booking"),
    ("Kitne din pehle flight book karni hai?", "Advance Booking"),
    ("Travel insurance cover amount?", "Travel Insurance"),
    ("Yatra bima kitna hai?", "Travel Insurance"),
    ("Which flight class is allowed?", "Flight Class"),
    ("Airport transfer claim limit?", "Airport Transfer"),
    ("Password minimum length?", "Password Length"),
    ("Password kitna lamba hona chahiye?", "Password Length"),
    ("How often must I change my password?", "Password Expiry"),
    ("Password kab badalna padta hai?", "Password Expiry"),
    ("Two factor authentication requirement?", "Two Factor Authentication"),
    ("2FA kaise enable karein?", "Two Factor Authentication"),
    ("Convert model to dict in Pydantic?", "Converting Model to Dict"),
    ("Model ko dict mein kaise badlein?", "Converting Model to Dict"),
    ("Pydantic model to JSON?", "Converting Model to JSON"),
    ("Parse dictionary into model?", "Parsing a Dictionary"),
    ("Parse JSON into model?", "Parsing JSON"),
    ("Generate JSON schema from model?", "JSON Schema"),
    ("Field validator decorator?", "Validators"),
    ("Root validator replacement?", "Root Validators"),
    ("Validate function arguments?", "Validating Function Arguments"),
    ("Model configuration in Pydantic?", "Model Configuration"),
    ("ORM mode setting?", "ORM Mode"),
    ("BaseSettings import location?", "Base Settings"),
    ("Optional field default behaviour?", "Optional Fields"),
    ("Populate by field name setting?", "Population by Field Name"),
    ("Strip whitespace from strings?", "Stripping Whitespace"),
    ("Validate default values?", "Validating Defaults"),
    ("Immutable frozen model?", "Immutable Models"),
    ("Extra schema information?", "Schema Extra"),
    ("Regex pattern in Field?", "Field Regex"),
    ("Minimum items in a list field?", "Minimum Items"),
    ("Copy a model instance?", "Copying a Model"),
]


# Typo / noisy variants of the same intents (retrieval should survive them)
CASES += [
    (q.replace("password", "pasword").replace("refund", "refnd").replace("leave", "leeve")
      .replace("hotel", "hotl").replace("flight", "fligth").replace("model", "modl"), expected)
    for q, expected in CASES[:28]
]


def main():
    hits = 0
    reciprocal = 0.0
    stale = 0
    for question, expected in CASES:
        candidates = hybrid_search(question, top_k=20)
        top = rerank(question, candidates, top_k=3)
        titles = [chunk["title"] for chunk, _ in top]
        versions = [chunk["version"] for chunk, _ in top]
        if expected in titles:
            hits += 1
            reciprocal += 1 / (titles.index(expected) + 1)
        # Stale = a superseded version of a document that has a newer active one.
        superseded = {
            "refund-policy": "v1.0", "leave-policy": "v1.0", "expense-policy": "v1.0",
            "travel-policy": "v1.0", "security-policy": "v1.0", "pydantic-guide": "v1.10",
        }
        if any(superseded.get(chunk.get("doc_id")) == chunk["version"] for chunk, _ in top):
            stale += 1
        mark = "HIT " if expected in titles else "MISS"
        print(f"{mark} | {question} | expected={expected} | got={titles}")
    n = len(CASES)
    print(f"\nQuestions: {n}")
    print(f"Recall@3 / Hit@3: {hits}/{n} = {hits/n:.1%}")
    print(f"MRR: {reciprocal/n:.3f}")
    print(f"Stale-chunk leakage: {stale}/{n}")


if __name__ == "__main__":
    main()
