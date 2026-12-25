"""Rows that ask whether a chat message is a request to the assistant. The label comes from where a text was written.

    python train/request_rows.py --out data/requests-1 --exclude CASES.jsonl EXAM.jsonl ...

Requests: what people wrote to an assistant (OpenAssistant): every opening message, and later messages that ask a question.
Not requests: Reddit comments (GoEmotions) without a question or "you", and the opening of an assistant's own reply.
"""

import argparse
import collections
import re
from pathlib import Path

import general_rows as g

g.SOURCES |= {"OpenAssistant/oasst1": (None, "fdf72ae")}  # Apache-2.0

SENDERS = ("quillfern", "marisol", "tobias", "op", "dev-lead", "nadia", "user", "channel member")
ASKED = (
    "Is `message` addressed to the assistant as a request?",
    "Is `message` addressed to the assistant as a request?",
    "Does the sender of `message` want the assistant to do or answer something?",
    "Is `message` asking the assistant for something?",
)
ORDER = re.compile(
    r"^(please|pls|let'?s|go|do|don'?t|stop|get|give|look|check|tell|show|try|take|make|come|help|see|read)\b", re.I
)


def casual(rng, text):
    """Chat messages are often lower case and without a full stop."""
    if rng.random() < 0.35:
        text = text.lower()
    return text.rstrip(".") if rng.random() < 0.4 else text


def build():
    talk = [r for r in g.source("OpenAssistant/oasst1", "train") if r["lang"] == "en" and not r["deleted"]]
    for r in talk:
        text = r["text"].strip()
        if (r["detoxify"] or {}).get("toxicity", 0) > 0.5:
            continue
        if r["role"] == "prompter" and 8 <= len(text) <= 1500 and (r["parent_id"] is None or "?" in text):
            yield text, True, "user"
        elif r["role"] == "assistant" and g.rng_for("reply", text).random() < 0.12:
            first = re.split(r"(?<=[.!])\s", text)[0]
            if 20 <= len(first) <= 400 and "?" not in first and not ORDER.match(first):
                yield first, False, "assistant"
    for r in g.sample("google-research-datasets/go_emotions", "train", 9000):
        text = r["text"].strip()
        if (
            len(text) >= 20
            and "?" not in text
            and not ORDER.match(text)
            and not re.search(r"\b(you|your|u|bot)\b", text, re.I)
        ):
            yield text, False, "user"


def rows():
    for text, wanted, who in build():
        rng = g.rng_for("request", text)
        sender = "assistant" if who == "assistant" else rng.choice(SENDERS)
        state = {"message": casual(rng, text), "sender": sender}
        if rng.random() < 0.3:
            state = {"message": state["message"]}
        yield g.row("chat_request" if wanted else "chat_other", text, state, *g.noul(rng.choice(ASKED), wanted))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True)
    parser.add_argument("--each", type=int, default=3500)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    blocked = {t for path in args.exclude for r in g.read(path) for t in g.texts(r["state"])}
    found = list(g.keep(rows(), blocked, set()))
    found.sort(key=lambda r: r["id"][-16:])
    taken, out = collections.Counter(), []
    for r in found:
        if taken[r["family"]] < args.each:
            taken[r["family"]] += 1
            out.append(r)
    held = [int(r["group"][-6:], 16) % 100 < 2 for r in out]
    g.write(args.out / "train.jsonl", [r for r, h in zip(out, held, strict=True) if not h])
    g.write(args.out / "cal.jsonl", [r | {"split": "cal"} for r, h in zip(out, held, strict=True) if h])
    print(len(found), len(out), sum(held), taken)


if __name__ == "__main__":
    main()
