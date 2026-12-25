"""Let Dexy-Decision-9B (Apache-2.0) answer the questions that have no dataset label.

    python train/dexy_teacher.py --model models/dexy --data data/general --budget 1500

It first answers a sample of cal.jsonl, whose labels are known, and stops if it gets under 70% right overall. Then it
answers unlabelled.jsonl. Its probabilities become the training target. An answer with no clear winner is dropped.
Writes teacher-train.jsonl, teacher-cal.jsonl and teacher.json.
"""

import argparse
import collections
import json
import random
import sys
import time
from pathlib import Path

CHECKED = 400
PASS = 0.70
CLEAR = 0.40


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def write(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def ask(model, row):
    answers = model.predict({"state": row["state"], "questions": row["questions"]})["answers"]
    found = {}
    for name, answer in answers.items():
        shares = answer["probabilities"]
        size = sum(shares.values())
        found[name] = {"label": max(shares, key=shares.get), "probabilities": {k: v / size for k, v in shares.items()}}
    return found


def check(model, rows):
    """{family: [right, asked]} on rows with known labels."""
    counts = collections.defaultdict(lambda: [0, 0])
    for row in rows:
        for name, answer in ask(model, row).items():
            counts[row["family"]][0] += answer["label"] == row["gold"][name]["label"]
            counts[row["family"]][1] += 1
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="a local copy of Patrick-18/Dexy-Decision-9B")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--budget", type=float, required=True, help="seconds for the unlabelled rows")
    args = parser.parse_args()
    sys.path.insert(0, str(args.model))
    from decision_runtime import DecisionModel

    model = DecisionModel(str(args.model), max_model_len=4096)
    known = read(args.data / "cal.jsonl")
    counts = check(model, random.Random(0).sample(known, min(CHECKED, len(known))))
    share = sum(right for right, _ in counts.values()) / sum(asked for _, asked in counts.values())
    report = {"checked": counts, "accuracy": round(share, 4)}
    print(json.dumps(report), flush=True)
    if share < PASS:
        raise SystemExit("the teacher did not pass")
    kept, unclear, start = {"train": [], "cal": []}, 0, time.monotonic()
    rows = read(args.data / "unlabelled.jsonl")
    random.Random(1).shuffle(rows)
    for number, row in enumerate(rows):
        if time.monotonic() - start > args.budget:
            print("stopped at the time limit", number, "of", len(rows), flush=True)
            break
        gold = {n: a for n, a in ask(model, row).items() if a["probabilities"][a["label"]] >= CLEAR}
        if gold:
            kept[row["split"]].append(row | {"gold": gold})
        else:
            unclear += 1
        if number % 500 == 0:
            print(number, "of", len(rows), f"{time.monotonic() - start:.0f}s", flush=True)
    for split, found in kept.items():
        write(args.data / f"teacher-{split}.jsonl", found)
    report |= {"train": len(kept["train"]), "cal": len(kept["cal"]), "unclear": unclear}
    (args.data / "teacher.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
