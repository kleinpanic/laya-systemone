"""Matched tool-choice pairs from existing pick rows: the right option among similar ones, and the same list without it.

    python train/pair_rows.py make TRAIN.jsonl CANDIDATES.jsonl          # two rows for each request
    python train/pair_rows.py screen CANDIDATES.jsonl ANSWERS.jsonl OUT.jsonl

`screen` drops a pair when a model finds another option as good, so that "none" is really the right answer. It only
removes rows; it never changes a label.
"""

import collections
import json
import math
import random
import re
import sys

SOURCES = ("skill_pick", "tool_tool")
OTHER_OK = 0.35  # another option above this share, with the right one gone, means that it may also fit


def read(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write(path, rows):
    with open(path, "x", encoding="utf-8") as stream:
        stream.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def words(text):
    return {w[:6] for w in re.findall(r"[a-z0-9]{3,}", text.lower())}


def gold(names, label):
    rest = 0.1 / (len(names) - 1)
    return {"label": label, "probabilities": {n: 0.9 if n == label else rest for n in names}}


def cut(rng, text):
    """Callers often show only the start of a description."""
    size = rng.choice((50, 50, 90, 400))
    return text if len(text) <= size else text[:size].rstrip()


def make(rows):
    picks = []
    for r in rows:
        if r["family"] not in SOURCES or len(r["questions"]) != 1:
            continue
        ((name, q),) = r["questions"].items()
        if (
            r["family"] in SOURCES
            and "none" in q["criteria"]
            and isinstance(r["state"], dict)
            and r["state"].get("text")
        ):
            if r["gold"][name]["label"] in q["criteria"] and r["gold"][name]["label"] != "none":
                picks.append((r, name, q))
    pools = {f: {} for f in SOURCES}
    for r, _, q in picks:
        pools[r["family"]].update({k: v for k, v in q["criteria"].items() if k != "none" and v})
    found = {f: {k: words(f"{k} {v}") for k, v in pool.items()} for f, pool in pools.items()}
    common = {f: collections.Counter(w for ws in table.values() for w in ws) for f, table in found.items()}
    seen = set()
    for r, name, q in picks:
        family, text = r["family"], r["state"]["text"]
        if text in seen:
            continue
        seen.add(text)
        rng = random.Random(f"pair:{text}")
        label = r["gold"][name]["label"]
        weight = {w: math.log(len(found[family]) / common[family][w]) for w in common[family]}
        want = words(text) | found[family].get(label, set())
        near = sorted(
            (k for k in found[family] if k != label),
            key=lambda k: -sum(weight[w] for w in want & found[family][k]) / (3 + len(found[family][k])),
        )[:14]
        count = rng.randint(2, 9)
        close = rng.sample(near, min(len(near), max(1, count // 2)))
        far = [k for k in rng.sample(sorted(found[family]), count) if k != label and k not in close]
        others = (close + far)[:count]
        shown = {k: cut(rng, pools[family][k]) for k in others}
        right = cut(rng, q["criteria"][label] or label.replace("-", " "))
        for kind, names in (("fit", [label, *others]), ("gone", others)):
            order = rng.sample(names, len(names))
            criteria = {"none": q["criteria"]["none"]} | {k: right if k == label else shown[k] for k in order}
            yield r | {
                "id": f"pair-{kind}-{r['id']}",
                "family": f"pair_{kind}",
                "questions": {name: q | {"criteria": criteria}},
                "gold": {name: gold(list(criteria), label if kind == "fit" else "none")},
            }


def screen(rows, answers):
    share = {}
    for a in answers:
        share[a["id"]] = next(iter(a["answers"].values()))["probabilities"] if "answers" in a else {}
    kept, dropped = [], collections.Counter()
    for fit, gone in zip(rows[::2], rows[1::2], strict=True):
        left = share[gone["id"]]
        if not left or max(v for k, v in left.items() if k != "none") > OTHER_OK:
            dropped[fit["id"].split("-")[2]] += 1
            continue
        kept += [fit, gone]
    print("kept", len(kept), "dropped pairs", dict(dropped), file=sys.stderr)
    return kept


if __name__ == "__main__":
    if sys.argv[1] == "make":
        write(sys.argv[3], list(make(read(sys.argv[2]))))
    else:
        write(sys.argv[4], screen(read(sys.argv[2]), read(sys.argv[3])))
