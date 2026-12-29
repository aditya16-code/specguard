"""Input guardrails: prompt-injection, unsafe content, rate limiting."""
import re
import time
from collections import deque

INJECTION = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (the )?(system|previous)",
    r"you are now",
    r"(reveal|show) (your )?(system prompt|instructions)",
    r"jailbreak",
]
UNSAFE = [r"\b(kill|bomb|weapon|murder)\b"]

_hits = deque()
LIMIT, WINDOW = 20, 60  # 20 questions per minute


def check(question):
    """Return a refusal reason, or None if the question may proceed."""
    text = question.lower()
    for pattern in INJECTION:
        if re.search(pattern, text):
            return "This request looks like a prompt-injection attempt and was blocked."
    for pattern in UNSAFE:
        if re.search(pattern, text):
            return "I can't help with that."
    now = time.time()
    while _hits and now - _hits[0] > WINDOW:
        _hits.popleft()
    if len(_hits) >= LIMIT:
        return "Too many questions. Please wait a minute and try again."
    _hits.append(now)
    return None
