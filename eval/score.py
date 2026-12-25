"""Accuracy per family for one or more prediction files: python eval/score.py exam.jsonl preds_a.jsonl preds_b.jsonl"""

import collections
import json
import sys
from pathlib import Path


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def top(answer):
    if "noul" in answer:
        return "true" if answer["noul"] >= 0.5 else "false"
    shares = answer["probabilities"]
    return str(max(shares, key=shares.get))


def score(rows, found):
    right, total = collections.Counter(), collections.Counter()
    for row in rows:
        answers = found.get(row["id"], {}).get("answers", {})
        for name, gold in row["gold"].items():
            total[row["family"]] += 1
            right[row["family"]] += name in answers and top(answers[name]) == gold["label"]
    return {family: right[family] / total[family] for family in total}


def main():
    rows = read(sys.argv[1])
    table = {}
    for path in sys.argv[2:]:
        table[Path(path).stem.removeprefix("preds_")] = score(rows, {r["id"]: r for r in read(path)})
    print("family".ljust(20), *(name.rjust(14) for name in table))
    for family in next(iter(table.values())):
        print(family.ljust(20), *(f"{shares[family]:14.3f}" for shares in table.values()))
    print("mean".ljust(20), *(f"{sum(shares.values()) / len(shares):14.3f}" for shares in table.values()))


if __name__ == "__main__":
    main()
