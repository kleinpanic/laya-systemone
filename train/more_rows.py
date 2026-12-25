"""More public rows for the kinds that trail Clef: bank intents, yes/no reading, short opinions and logic.

    python train/more_rows.py --out data/more-1 --exclude data/general-1/exam.jsonl BENCHMARK.jsonl ...

Same row makers as general_rows.py, over the whole public train splits. Rows it already made are skipped with --have.
"""

import argparse
import collections
from pathlib import Path

import general_rows as g


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True, help="files whose texts must not train")
    parser.add_argument("--have", type=Path, nargs="*", default=[], help="row files that are already made")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    blocked = {t for path in args.exclude for r in g.read(path) for t in g.texts(r["state"])}
    seen = {r["id"] for path in args.have for r in g.read(path)}
    made = [
        *g.boolq(g.source("google/boolq", "train")),
        *g.bank(g.source("mteb/banking77", "train")),
        *g.liked(g.sample("stanfordnlp/sst2", "train", 60000)),
        *g.nli(
            "logic",
            ((r["premise"], r["hypothesis"], r["gold"]) for r in g.sample("alisawuffles/WANLI", "train", 40000)),
        ),
        *g.nli(
            "logic",
            (
                (r["premise"], r["hypothesis"], g.NLI[r["label"]])
                for r in g.sample("nyu-mll/multi_nli", "train", 40000)
                if r["label"] in (0, 1, 2)
            ),
        ),
        *g.answerable(g.sample("rajpurkar/squad_v2", "train", 12000)),
        *g.multiple_choice("common_sense", g.source("tau/commonsense_qa", "train"), lambda r, _: r["question"]),
        *g.multiple_choice("science_facts", g.source("allenai/qasc", "train"), g.science_state),
    ]
    rows = [r for r in g.keep(made, blocked, seen) if int(r["group"][-6:], 16) % 100 >= g.CAL_PERCENT]
    g.write(args.out / "train.jsonl", rows)
    print(len(rows), collections.Counter(r["family"] for r in rows))


if __name__ == "__main__":
    main()
