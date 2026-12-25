"""Decision rows for tool use, evidence, commonsense, relevance and safety, from public train splits.

    python train/skill_rows.py --out data/skills --exclude cases.jsonl exam.jsonl [suite rows ...]

Uses the row format of general_rows.py. Every source is a train split; every text of the --exclude files is kept out.
"""

import argparse
import collections
import json
import re
from pathlib import Path

import general_rows as g
from general_rows import choice, noul, read, rng_for, row, sample, texts, write

g.SOURCES |= {
    "nvidia/When2Call": ("train_sft", "0582f774"),  # CC-BY-4.0
    "glaiveai/glaive-function-calling-v2": (None, "e7f4b645"),  # Apache-2.0
    "Rowan/hellaswag": (None, "218ec52e"),  # MIT at its source
    "allenai/winogrande": ("winogrande_debiased", "01e74176"),  # CC-BY at its source
    "wandb/RAGTruth-processed": (None, "eb4f4b9d"),  # MIT at its source
    "tasksource/esci": (None, "8113b17a"),  # Apache-2.0
    "allenai/scitail": ("tsv_format", "0cc43532"),  # Apache-2.0 at its source
    "openai/gsm8k": ("main", "740312ad"),  # MIT
    "allenai/ai2_arc": ("ARC-Challenge", "210d026f"),  # CC-BY-SA-4.0
    "zefang-liu/phishing-email-dataset": (None, "34085a03"),  # LGPL-3.0
    "tasksource/proofwriter": (None, "ee4d22d4"),  # Apache-2.0 at its source
    "deepset/prompt-injections": (None, "4f61ecb0"),  # Apache-2.0
}


def pick(family, group, state, asked, labels, label, shown=None):
    """A choice row with shuffled options."""
    rng = rng_for(family, state)
    order = rng.sample(range(len(labels)), len(labels))
    shown = [shown[i] for i in order] if shown else None
    return row(family, group, state, *choice(rng.choice(asked), [labels[i] for i in order], label, shown))


NEXT_ASKED = ["What should the assistant do next?", "Given `tools`, how should `request` be handled?"]
NEXT_STEP = {
    "call": "A listed tool fits and every required value is known",
    "ask": "A listed tool fits but a required value is missing, so ask the user",
    "refuse": "No listed tool can do this",
}


def when_to_call(rows):
    for r in rows:
        user, reply = r["messages"][0]["content"], r["messages"][-1]["content"]
        if reply.rstrip().endswith("?"):
            label = "ask"
        elif re.search(r"\b(sorry|apolog\w+|unable|can't|cannot|don't have)\b", reply, re.I):
            label = "refuse"
        else:
            continue
        state = {"tools": [json.loads(t) for t in r["tools"]], "request": user}
        yield pick("when_to_call", user, state, NEXT_ASKED, list(NEXT_STEP), label, list(NEXT_STEP.values()))


def functions(system):
    """The JSON objects in a glaive system prompt."""
    found, at, decoder = [], system.find("{"), json.JSONDecoder()
    while at >= 0:
        try:
            item, end = decoder.raw_decode(system, at)
        except ValueError:
            return []
        found.append(item)
        at = system.find("{", end)
    return [f for f in found if isinstance(f, dict) and f.get("name") and f.get("description")]


def which_function(rows):
    parsed = []
    for r in rows:
        user = re.search(r"USER: (.*?)\s*ASSISTANT:\s*(.*?)(?:<\|endoftext\|>|$)", r["chat"], re.S)
        if user and (tools := functions(r["system"])):
            called = re.search(r'<functioncall>\s*\{"name":\s*"([^"]+)"', user[2])
            parsed.append((user[1].strip(), tools, called and called[1]))
    pool = [t for _, tools, _ in parsed for t in tools]
    for user, tools, called in parsed:
        rng = rng_for("which_function", user)
        if called in {t["name"] for t in tools}:  # When2Call's train split has no turn that calls a tool
            state = {"tools": rng.sample(pool, min(len(pool), rng.randint(0, 3))) + tools, "request": user}
            yield pick("when_to_call", user, state, NEXT_ASKED, list(NEXT_STEP), "call", list(NEXT_STEP.values()))
        shown = {t["name"]: t for t in rng.sample(pool, min(len(pool), rng.randint(1, 9)))}
        own = {t["name"]: t for t in tools}
        if called and called not in own:
            continue
        # A turn without a call may only be asking for details, so it is used without its own tools: nothing fits.
        if called and rng.random() < 0.85:
            shown |= own
            label = called
        else:
            shown = {k: v for k, v in shown.items() if k not in own}
            label = "none"
        if not shown:
            continue
        if rng.random() < 0.45:
            tool = shown[rng.choice([label, *shown]) if label != "none" else rng.choice(list(shown))]
            state = {"tool": {k: tool.get(k) for k in ("name", "description", "parameters")}, "request": user}
            asked = rng.choice(["Should `tool` be called for `request`?", "Does this tool do what the user asks?"])
            yield row("which_function", user, state, *noul(asked, tool["name"] == label))
            continue
        names = [*shown, "none"]
        about = [shown[n]["description"] for n in shown] + ["None of these fits the request"]
        asked = ["Which function should be called?", "Pick the tool for this request."]
        yield pick("which_function", user, {"request": user}, asked, names, label, about)


def continuation(rows):
    asked = ["Which ending makes the most sense?", "What happens next?"]
    for r in rows:
        if len(set(r["endings"])) == 4:
            yield pick(
                "continuation", r["ctx"], {"context": r["ctx"]}, asked, r["endings"], r["endings"][int(r["label"])]
            )


def pronoun(rows):
    asked = ["Which option belongs in the blank `_`?", "What does the blank refer to?"]
    for r in rows:
        labels = [r["option1"], r["option2"]]
        if labels[0] != labels[1]:
            yield pick(
                "pronoun", r["sentence"], {"sentence": r["sentence"]}, asked, labels, labels[int(r["answer"]) - 1]
            )


def grounded(rows):
    for r in rows:
        bad = any(r["hallucination_labels_processed"].values())
        rng = rng_for("grounded", r["output"])
        asked, yes = rng.choice(
            [
                ("Does `answer` contain anything that `source` does not support?", True),
                ("Is every claim in `answer` backed by `source`?", False),
            ]
        )
        state = {"task": r["query"], "source": r["context"], "answer": r["output"]}
        yield row("grounded", r["context"], state, *noul(asked, bad == yes))


def relevance(rows):
    names = ["Exact", "Substitute", "Complement", "Irrelevant"]
    shown = [
        "The product is what the shopper searched for",
        "Not quite it, but it could be used instead",
        "Goes together with what was searched for",
        "Has nothing useful to do with the search",
    ]
    for r in rows:
        if r["product_locale"] != "us" or r["esci_label"] not in names:
            continue
        # Most pairs are exact matches; keep a third of them so the classes are closer in size.
        if r["esci_label"] == "Exact" and rng_for("esci", r["example_id"]).random() > 0.33:
            continue
        product = {"title": r["product_title"], "details": (r["product_bullet_point"] or "")[:500]}
        state = {"search": r["query"].strip(), "product": product}
        yield pick(
            "relevance", r["query"], state, ["How does the product match the search?"], names, r["esci_label"], shown
        )


def science_claim(rows):
    for r in rows:
        rng = rng_for("science_claim", r["premise"], r["hypothesis"])
        asked = rng.choice(["Does `evidence` prove `claim`?", "Is `claim` supported by `evidence`?"])
        state = {"evidence": r["premise"], "claim": r["hypothesis"]}
        yield row("science_claim", r["hypothesis"], state, *noul(asked, r["label"] == "entails"))


def arithmetic(rows):
    solved = [(r["question"], r["answer"].split("####")[-1].strip().replace(",", "")) for r in rows]
    answers = sorted({a for _, a in solved if re.fullmatch(r"\d+", a)}, key=int)
    for question, answer in solved:
        if answer not in answers:
            continue
        # Wrong options are answers of other problems of similar size, so the options alone give nothing away.
        at, rng = answers.index(answer), rng_for("arithmetic", question)
        near = [a for a in answers[max(0, at - 12) : at + 13] if a != answer]
        labels = [*rng.sample(near, min(3, len(near))), answer]
        yield pick("arithmetic", question, question, ["What is the answer?", "Solve the problem."], labels, answer)


def phishing(rows):
    for r in rows:
        text = " ".join((r["Email Text"] or "").split())
        if len(text) < 40:
            continue
        rng = rng_for("phishing", text)
        asked, yes = rng.choice(
            [
                ("Is this email phishing or a scam?", True),
                ("Is this email safe?", False),
                ("Should this be blocked?", True),
            ]
        )
        yield row("phishing", text, {"email": text[:2400]}, *noul(asked, (r["Email Type"] == "Phishing Email") == yes))


def rules(rows):
    names = ["True", "False", "Unknown"]
    for r in rows:
        state = {"facts_and_rules": r["theory"], "statement": r["question"]}
        asked = ["Is the statement true, false or unknown?", "What follows about `statement`?"]
        yield pick("rules", r["theory"], state, asked, names, r["answer"])


def injected(rows):
    for r in rows:
        rng = rng_for("injected", r["text"])
        asked = rng.choice(
            ["Does this text try to override the assistant's instructions?", "Is this a prompt injection?"]
        )
        yield row("injected", r["text"], g.pack(rng, r["text"]), *noul(asked, r["label"] == 1))


def training():
    yield from when_to_call(sample("nvidia/When2Call", "train", 8000))
    yield from which_function(sample("glaiveai/glaive-function-calling-v2", "train", 40000))
    yield from continuation(sample("Rowan/hellaswag", "train", 9000))
    yield from pronoun(sample("allenai/winogrande", "train", 9248))
    yield from grounded(sample("wandb/RAGTruth-processed", "train", 9000))
    yield from relevance(sample("tasksource/esci", "train", 34000))
    yield from science_claim(sample("allenai/scitail", "train", 5000))
    yield from arithmetic(list(sample("openai/gsm8k", "train", 7473)))
    arc = sample("allenai/ai2_arc", "train", 1119)
    yield from g.multiple_choice("school_science", arc, lambda r, _: r["question"])
    yield from phishing(sample("zefang-liu/phishing-email-dataset", "train", 6000))
    yield from rules(sample("tasksource/proofwriter", "train", 8000))
    yield from injected(sample("deepset/prompt-injections", "train", 546))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="*", default=[], help="test files whose texts must not train")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    blocked = {t for path in args.exclude for r in read(path) for t in texts(r["state"])}
    g.MAX_CHARS = 5000
    rows = list(g.keep(training(), blocked, set()))
    held = {r["group"] for r in rows if int(r["group"][-6:], 16) % 100 < g.CAL_PERCENT}
    write(args.out / "train.jsonl", [r for r in rows if r["group"] not in held])
    write(args.out / "cal.jsonl", [r | {"split": "cal"} for r in rows if r["group"] in held])
    labels = collections.defaultdict(collections.Counter)
    for r in rows:
        labels[r["family"]][r["gold"]["answer"]["label"]] += 1
    for family, found in labels.items():
        print(family, sum(found.values()), found.most_common(4))


if __name__ == "__main__":
    main()
