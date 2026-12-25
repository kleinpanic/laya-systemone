"""Test Clef-Flash on rows with known labels, then soften the training labels only where it passed. Needs a GPU with about 24 GB.

The rule was written before any Clef answer was seen. A family is taught when Clef is right on at least 90% of its
calibration decisions, or beats the baseline model there by 5 points. In a taught family an agreeing answer makes the target the
mean of the gold and Clef's probabilities. A confident different answer on a constructed tool row drops the decision,
because a second listed tool may fit too. Every other disagreement keeps the gold.
"""

import argparse
import collections
import json
import sys
import time
from pathlib import Path

PASS, MARGIN, CONFIDENT, MOST_DROPPED = 0.90, 0.05, 0.8, 0.25
CONSTRUCTED = ("tool_tool", "tool_none", "tool_unable", "tool_fits", "skill_pick", "skill_pick_none")
# typed-decisions gold is already a teacher's soft answer.
NEVER = ("td_agent_trace", "td_customer_service", "td_invoice", "td_security")
BATCH_TOKENS = 24_000


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def named(question):
    """Clef needs named options; a bare list of choices gets empty descriptions."""
    if question["type"] == "choice" and isinstance(question["criteria"], list):
        return question | {"criteria": dict.fromkeys(question["criteria"])}
    return question


def record(row):
    return {"id": row["id"], "state": row["state"], "questions": {n: named(row["questions"][n]) for n in row["gold"]}}


def batches(lengths, limit=BATCH_TOKENS):
    """Row numbers, longest first, with padding counted."""
    batch, longest = [], 0
    for index in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        longest = max(longest, lengths[index])
        if batch and longest * (len(batch) + 1) > limit:
            yield batch
            batch, longest = [], lengths[index]
        batch.append(index)
    if batch:
        yield batch


def answer(model, processor, api, rows, budget):
    """{row id: {question: {option: probability}}}; rows not reached within `budget` seconds are absent."""
    import torch

    encoded = [api.encode_record(processor.tokenizer, record(row), max_length=4096) for row in rows]
    found, start = {}, time.monotonic()
    device = next(model.parameters()).device
    order = list(batches([len(item.input_ids) for item in encoded]))
    for number, batch in enumerate(order):
        if time.monotonic() - start > budget:
            print(f"clef stopped at the time limit, {len(found)}/{len(rows)}", flush=True)
            break
        with torch.inference_mode():
            logits = model(api.collate_records([encoded[i] for i in batch], processor.tokenizer.pad_token_id, device))
        for i, answers in zip(batch, logits, strict=True):
            found[rows[i]["id"]] = {
                q.question_id: dict(zip(q.option_ids, values.float().softmax(-1).tolist(), strict=True))
                for q, values in zip(encoded[i].questions, answers, strict=True)
            }
        if number % 20 == 0:
            print(f"clef {len(found)}/{len(rows)} {time.monotonic() - start:.0f}s", flush=True)
    return found


def top(probabilities):
    return max(probabilities, key=probabilities.get)


def plain(answers):
    return {name: answer["probabilities"] for name, answer in answers.items()}


def accuracy(rows, answers):
    """{family: [right, decisions]}"""
    counts = collections.defaultdict(lambda: [0, 0])
    for row in rows:
        for name, gold in row["gold"].items():
            if row["id"] in answers:
                counts[row["family"]][0] += top(answers[row["id"]][name]) == gold["label"]
                counts[row["family"]][1] += 1
    return dict(counts)


def taught(clef, baseline):
    passed = []
    for family, (right, n) in sorted(clef.items()):
        old_right, old_n = baseline[family]
        if family not in NEVER and (right / n >= PASS or right / n - old_right / old_n >= MARGIN - 1e-9):
            passed.append(family)
    return passed


def disputed(rows, answers, families):
    """{family: (row id, question) of every constructed decision where Clef is confident of another option}"""
    found = collections.defaultdict(set)
    for row in rows:
        if row["family"] not in CONSTRUCTED or row["family"] not in families:
            continue
        for name, gold in row["gold"].items():
            answer = answers.get(row["id"], {}).get(name)
            if answer and top(answer) != gold["label"] and answer[top(answer)] >= CONFIDENT:
                found[row["family"]].add((row["id"], name))
    return found


def to_drop(rows, answers, families):
    total = collections.Counter(row["family"] for row in rows for _ in row["gold"])
    drops = disputed(rows, answers, families)
    # A family that would lose more than a quarter is one Clef reads differently, so its gold stays.
    return set().union(*(d for f, d in drops.items() if len(d) <= MOST_DROPPED * total[f]))


def blend(gold, found):
    mixed = {k: (v + found[k]) / 2 for k, v in gold["probabilities"].items()}
    size = sum(mixed.values())
    return {"label": gold["label"], "probabilities": {k: v / size for k, v in mixed.items()}}


def soften(rows, answers, families):
    counts, kept = collections.Counter(), []
    dropped = to_drop(rows, answers, families)
    for row in rows:
        new = {}
        for name, gold in row["gold"].items():
            found = answers.get(row["id"], {}).get(name)
            if (row["id"], name) in dropped:
                counts[row["family"], "dropped"] += 1
                continue
            if row["family"] in families and found and top(found) == gold["label"]:
                gold = blend(gold, found)
                counts[row["family"], "softened"] += 1
            else:
                counts[row["family"], "gold"] += 1
            new[name] = gold
        if new:
            kept.append(row | {"gold": new})
    return kept, {f"{family}.{what}": n for (family, what), n in sorted(counts.items())}


def write(path, rows):
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "data", "logs", "baseline"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument(
        "--tests", type=Path, nargs="*", default=[], help="frozen sets; the answers go to the logs only"
    )
    parser.add_argument("--known", type=Path, help="Clef's answers from an earlier run, for rows that did not change")
    parser.add_argument("--budget", type=float, required=True, help="seconds for the training rows")
    return parser.parse_args()


def answer_tests(paths, folder, ask):
    folder.mkdir(exist_ok=True)
    for path in paths:
        found = ask([row | {"gold": row["questions"]} for row in read(path)])
        shown = ({"id": k, "answers": {q: {"probabilities": p} for q, p in v.items()}} for k, v in found.items())
        write(folder / path.name, shown)


def main():
    args = arguments()
    sys.path.insert(0, str(args.model))
    import joint_schema_model as api

    model, processor = api.load_release_model(args.model)
    known = {row["id"]: row["answers"] for row in read(args.known)} if args.known else {}

    def fresh(rows):
        return answer(model, processor, api, rows, args.budget)

    def ask(rows):
        found = {row["id"]: known[row["id"]] for row in rows if row["id"] in known}
        return found | fresh([row for row in rows if row["id"] not in known])

    cal, train = read(args.data / "cal.gold.jsonl"), read(args.data / "train.gold.jsonl")
    baseline = accuracy(cal, {row["id"]: plain(row["answers"]) for row in read(args.baseline)})
    cal_answers = ask(cal)
    clef = accuracy(cal, cal_answers)
    families = taught(clef, baseline)
    report = {"clef": clef, "baseline": baseline, "taught": families}
    print(json.dumps(report), flush=True)
    (args.logs / "clef.json").write_text(json.dumps(report, indent=1))
    answer_tests(args.tests, args.logs / "clef", fresh)
    wanted = [row for row in train if row["family"] in families]
    answers = ask(wanted)
    rows, report["targets"] = soften(train, answers, families)
    write(args.logs / "clef-answers.jsonl", [{"id": k, "answers": v} for k, v in (cal_answers | answers).items()])
    write(args.data / "train.teacher.jsonl", rows)
    (args.logs / "clef.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["targets"]), flush=True)


if __name__ == "__main__":
    main()
