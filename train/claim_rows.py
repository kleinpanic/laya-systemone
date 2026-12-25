"""Public rows that ask what a short passage says about a claim (VitaminC). Pairs differ by a word or a number.

python train/claim_rows.py --out data/claims-1 --exclude EXAM.jsonl BENCHMARK.jsonl
"""

import argparse
import collections
from pathlib import Path

import general_rows as g

LABEL = {"SUPPORTS": "entailment", "REFUTES": "contradiction", "NOT ENOUGH INFO": "neutral"}


def claims(rows):
    for r in rows:
        rng = g.rng_for("claim", r["evidence"], r["claim"])
        label = LABEL[r["label"]]
        if rng.random() < 0.6:
            state = {"passage": r["evidence"], "claim": r["claim"]}
            asked = rng.choice(["Does `passage` confirm `claim`?", "Going by `passage` alone, is `claim` correct?"])
            yield g.row("claims", r["evidence"], state, *g.noul(asked, label == "entailment"))
        else:
            yield from g.nli("claims", [(r["evidence"], r["claim"], label)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True)
    parser.add_argument("--count", type=int, default=14000)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    blocked = {t for path in args.exclude for r in g.read(path) for t in g.texts(r["state"])}
    rows = list(g.keep(claims(g.sample("tals/vitaminc", "train", args.count)), blocked, set()))
    held = [int(r["group"][-6:], 16) % 100 < 2 for r in rows]
    g.write(args.out / "train.jsonl", [r for r, h in zip(rows, held, strict=True) if not h])
    g.write(args.out / "cal.jsonl", [r | {"split": "cal"} for r, h in zip(rows, held, strict=True) if h])
    print(len(rows), sum(held), collections.Counter(str(r["gold"]["answer"]["label"]) for r in rows))


if __name__ == "__main__":
    main()
