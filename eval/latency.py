"""Time one-at-a-time requests to a System One server, on synthetic text.

LAYA_API_KEY=... python eval/latency.py http://127.0.0.1:8021/v1/systemone
"""

import json
import os
import statistics
import sys
import time
import urllib.request

WORDS = "The customer reports that the invoice total does not match the agreed price and asks for a refund. ".split()


def ask(url, words, questions):
    options = {n: f"the request is about {n}" for n in ("billing", "shipping", "returns", "account", "other")}
    body = {
        "state": " ".join((WORDS * (words // len(WORDS) + 1))[:words]),
        "questions": {
            f"q{i}": {"type": "choice", "instructions": f"Which team handles this? ({i})", "criteria": options}
            for i in range(questions)
        },
    }
    head = {"Content-Type": "application/json", "Authorization": "Bearer " + os.getenv("LAYA_API_KEY", "")}
    request = urllib.request.Request(url, json.dumps(body).encode(), head)
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=30) as reply:
        reply.read()
    return 1000 * (time.perf_counter() - start)


def main():
    url = sys.argv[1]
    for words in (20, 200, 800):
        for questions in (1, 4, 16):
            ask(url, words, questions)
            ms = sorted(ask(url, words, questions) for _ in range(12))
            print(
                f"{words:5} words {questions:3} questions  median {statistics.median(ms):6.0f} ms  max {ms[-1]:6.0f} ms"
            )


if __name__ == "__main__":
    main()
