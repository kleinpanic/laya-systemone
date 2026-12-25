"""Broad decision rows from openly licensed train splits, and an exam from datasets that never train.

    python train/general_rows.py --out data/general --exclude cases.jsonl

Writes train.jsonl and cal.jsonl (gold from the datasets), unlabelled.jsonl (questions for an open teacher model) and
exam.jsonl. Every text of the exam and of the --exclude files is kept out of the other three files.
"""

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path

from datasets import load_dataset

SEED = "general-1"
CAL_PERCENT = 6
MAX_CHARS = 3000
EXAM_ROWS = 200
# name: (config, revision). All are read without a token.
SOURCES = {
    "alisawuffles/WANLI": (None, "61c95318"),  # CC-BY-4.0
    "nyu-mll/multi_nli": (None, "da70db2a"),  # OANC, CC-BY-3.0, CC-BY-SA-3.0 and MIT by genre
    "google/boolq": (None, "35b264d0"),  # CC-BY-SA-3.0
    "rajpurkar/squad_v2": (None, "3ffb306f"),  # CC-BY-SA-4.0
    "fancyzhx/dbpedia_14": (None, "9abd46cf"),  # CC-BY-SA-3.0
    "tau/commonsense_qa": (None, "94630fe3"),  # MIT
    "allenai/qasc": (None, "a34ba204"),  # CC-BY-4.0
    "google-research-datasets/go_emotions": ("simplified", "add49224"),  # Apache-2.0
    "dair-ai/emotion": ("split", "cab853a1"),  # its card says research and education only
    "SetFit/sst5": (None, "e51bdcd8"),  # no licence stated
    "stanfordnlp/sst2": (None, "8d51e7e4"),  # licence unknown
    "mteb/banking77": (None, "18072d26"),  # MIT; CC-BY-4.0 at its source
    "tals/vitaminc": (None, "be6febb7"),  # CC-BY-SA-3.0
    # Exam only: scored, never trained on and never republished.
    "clinc/clinc_oos": ("plus", "155b9c71"),
    "zeroshot/twitter-financial-news-sentiment": (None, "ccbe24de"),
    "allenai/quartz": (None, "28c1dbb5"),
    "google-research-datasets/paws": ("labeled_final", "161ece95"),
    "facebook/anli": (None, "8e4813d8"),
    "allenai/sciq": (None, "2c94ad3e"),
    "nvidia/HelpSteer2": (None, "990b2711"),
}
NLI = ("entailment", "neutral", "contradiction")
NLI_FORMS = [
    (
        "How does the hypothesis relate to the premise?",
        ["It must be true", "It may or may not be true", "It must be false"],
    ),
    (
        "Given `premise`, what can be said about `hypothesis`?",
        ["The premise supports it", "The premise leaves it open", "The premise rules it out"],
    ),
    (
        "Judge the claim in `hypothesis` using only `premise`.",
        ["supported by the text", "not settled by the text", "contradicted by the text"],
    ),
]
TOPICS = "company,school,artist,athlete,politician,vehicle,building,natural place,village,animal,plant,music album,film,written work".split(
    ","
)
SENTIMENT = [
    (
        "How positive is the opinion in this text?",
        ["very negative", "negative", "neutral or mixed", "positive", "very positive"],
    ),
    (
        "Rate the writer's attitude.",
        [
            "Strongly unfavourable",
            "Somewhat unfavourable",
            "Balanced or unclear",
            "Somewhat favourable",
            "Strongly favourable",
        ],
    ),
    (
        "How satisfied does the writer sound?",
        ["Not at all", "A little dissatisfied", "Neither", "Fairly satisfied", "Delighted"],
    ),
]
FEELINGS = {
    "sadness": "unhappy, hurt, lonely or disappointed",
    "joy": "glad, content, proud or excited",
    "love": "warm, caring, tender or longing",
    "anger": "annoyed, bitter, offended or furious",
    "fear": "worried, nervous, unsure or scared",
    "surprise": "amazed, curious, stunned or caught off guard",
}
TONE = [
    ("How strong is the emotion in this text?", ["none", "mild", "clear", "intense"]),
    ("How urgent does this sound?", ["not urgent", "somewhat urgent", "urgent", "needs action now"]),
    ("How formal is this text?", ["slang or very casual", "casual", "neutral", "formal"]),
]


def rng_for(*parts):
    return random.Random(hashlib.sha256("/".join((SEED, *map(str, parts))).encode()).hexdigest())


def source(name, split):
    config, revision = SOURCES[name]
    return load_dataset(name, config, split=split, revision=revision, token=False)


def sample(name, split, count):
    rows = source(name, split)
    order = list(range(len(rows)))
    rng_for(name, split).shuffle(order)
    return (rows[i] for i in order[:count])


def norm(text):
    return re.sub(r"\W+", " ", str(text).lower()).strip()


def texts(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from texts(item)
    elif isinstance(value, list):
        for item in value:
            yield from texts(item)
    elif len(norm(value)) >= 20:
        yield norm(value)


def gold(labels, label, mass=0.95):
    rest = (1 - mass) / (len(labels) - 1)
    return {"label": label, "probabilities": {name: mass if name == label else rest for name in labels}}


def score_gold(levels, level):
    near = [x for x in (level - 1, level + 1) if 0 <= x < levels]
    shares = {str(x): 0.8 if x == level else 0.2 / len(near) if x in near else 0.0 for x in range(levels)}
    return {"label": str(level), "probabilities": shares}


def noul(instructions, value):
    label = "true" if value else "false"
    return {"type": "noul", "instructions": instructions}, gold(["false", "true"], label)


def choice(instructions, labels, label, descriptions=None):
    criteria = dict(zip(labels, descriptions, strict=True)) if descriptions else list(labels)
    return {"type": "choice", "instructions": instructions, "criteria": criteria}, gold(list(labels), label)


def row(family, group, state, question, answer, origin="public"):
    return {
        "id": f"{family}-{hashlib.sha256(json.dumps([state, question], sort_keys=True).encode()).hexdigest()[:16]}",
        "group": f"{family}:{hashlib.sha256(norm(group).encode()).hexdigest()[:16]}",
        "family": family,
        "split": "train",
        "source": origin,
        "state": state,
        "questions": {"answer": question},
        "gold": {"answer": answer} if answer else {},
    }


def nli(family, pairs):
    for premise, hypothesis, label in pairs:
        if label not in NLI or not hypothesis:
            continue
        rng = rng_for(family, premise, hypothesis)
        state = {"premise": premise, "hypothesis": hypothesis}
        if rng.random() < 0.3:
            asked = rng.choice(
                ["Does `premise` show that `hypothesis` is true?", "Does `hypothesis` follow from `premise`?"]
            )
            yield row(family, premise, state, *noul(asked, label == "entailment"))
            continue
        instructions, words = rng.choice(NLI_FORMS)
        labels = list(NLI) if rng.random() < 0.5 else words
        yield row(
            family,
            premise,
            state,
            *choice(instructions, labels, labels[NLI.index(label)], words if labels is not words else None),
        )


def boolq(rows):
    for r in rows:
        rng = rng_for("boolq", r["question"])
        asked = rng.choice(
            ["Reading only `passage`, would you answer `question` with yes?", "Does the passage support answering yes?"]
        )
        yield row(
            "bool_reading",
            r["passage"],
            {"passage": r["passage"], "question": r["question"]},
            *noul(asked, r["answer"]),
        )


def answerable(rows):
    for r in rows:
        found = bool(r["answers"]["text"])
        rng = rng_for("squad", r["id"])
        asked = rng.choice(
            ["Does `passage` contain the answer to `question`?", "Can `question` be answered from `passage` alone?"]
        )
        yield row("answerable", r["context"], {"passage": r["context"], "question": r["question"]}, *noul(asked, found))


def topic(rows):
    for r in rows:
        rng = rng_for("topic", r["content"])
        label = TOPICS[r["label"]]
        labels = rng.sample([x for x in TOPICS if x != label], rng.randint(2, 13)) + [label]
        rng.shuffle(labels)
        asked = rng.choice(["What is this text about?", "Which category fits the subject best?"])
        yield row("topic", r["title"], r["content"].strip(), *choice(asked, labels, label))


def multiple_choice(family, rows, state_of):
    for r in rows:
        words, letters = r["choices"]["text"], r["choices"]["label"]
        if len(set(words)) != len(words) or r["answerKey"] not in letters:
            continue
        rng = rng_for(family, r["question"])
        label = words[letters.index(r["answerKey"])]
        labels = list(words)
        rng.shuffle(labels)
        yield row(
            family, r["question"], state_of(r, rng), *choice("Which option best answers the question?", labels, label)
        )


def emotions(rows, names):
    for r in rows:
        if len(r["labels"]) != 1:
            continue
        label = names[r["labels"][0]]
        rng = rng_for("emotion", r["text"])
        labels = rng.sample([x for x in names if x != label], rng.randint(3, 9)) + [label]
        rng.shuffle(labels)
        asked = rng.choice(["Which emotion does this text express?", "What is the writer feeling?"])
        yield row("emotion_words", r["text"], r["text"], *choice(asked, labels, label))


def pack(rng, text):
    """A text alone or under a key, as callers send both."""
    return text if rng.random() < 0.4 else {rng.choice(["text", "message", "review", "comment"]): text}


def feelings(rows):
    names = list(FEELINGS)
    for r in rows:
        rng, label = rng_for("feelings", r["text"]), names[r["label"]]
        labels = rng.sample(names, len(names))
        asked = rng.choice(
            ["Which feeling comes through most?", "What does the writer feel?", "Pick the main emotion."]
        )
        shown = [FEELINGS[n] for n in labels] if rng.random() < 0.6 else None
        yield row("feelings", r["text"], pack(rng, r["text"]), *choice(asked, labels, label, shown))


def stars(rows):
    for r in rows:
        rng, level = rng_for("stars", r["text"]), int(r["label"])
        asked, levels = rng.choice(SENTIMENT)
        if rng.random() < 0.8:
            question, answer = {"type": "score", "instructions": asked, "criteria": levels}, score_gold(5, level)
        else:
            question, answer = choice(asked, levels, levels[level])
        yield row("stars", r["text"], pack(rng, r["text"]), question, answer)


def liked(rows):
    forms = [("Does the writer like it?", 1), ("Is this opinion favourable?", 1), ("Is this opinion negative?", 0)]
    for r in rows:
        text = r["sentence"].strip()
        if len(text.split()) < 4:
            continue
        rng = rng_for("liked", text)
        asked, yes = rng.choice(forms)
        yield row("liked", text, pack(rng, text), *noul(asked, r["label"] == yes))


def bank(rows):
    rows = list(rows)
    names = sorted({r["label_text"] for r in rows})
    for r in rows:
        rng, label = rng_for("bank", r["text"]), r["label_text"]
        count = len(names) if rng.random() < 0.35 else rng.randint(8, 40)
        labels = rng.sample([n for n in names if n != label], count - 1) + [label]
        rng.shuffle(labels)
        asked = rng.choice(["What is the customer asking about?", "Pick the intent of this bank customer's message."])
        shown = [n.replace("_", " ") for n in labels] if rng.random() < 0.5 else None
        yield row("bank", r["text"], pack(rng, r["text"]), *choice(asked, labels, label, shown))


def unlabelled(texts_in):
    """Questions with no dataset gold. An open teacher answers them."""
    for text in texts_in:
        rng = rng_for("tone", text)
        kind = rng.random()
        if kind < 0.55:
            instructions, levels = rng.choice(SENTIMENT)
            question = {"type": "score", "instructions": instructions, "criteria": levels}
            if rng.random() < 0.4:
                question["type"] = "choice"
        elif kind < 0.75:
            instructions, levels = rng.choice(TONE)
            question = {"type": "score", "instructions": instructions, "criteria": levels}
        else:
            asked = [
                "Is the overall sentiment positive?",
                "Does the writer like what they describe?",
                "Is this a complaint?",
                "Is the writer being sarcastic?",
            ]
            question = {"type": "noul", "instructions": rng.choice(asked)}
        yield row("tone", text, text, question, None)


def exam():
    names = source("clinc/clinc_oos", "test").features["intent"].names
    known = [n for n in names if n != "oos"]
    for r in sample("clinc/clinc_oos", "test", EXAM_ROWS):
        rng, label = rng_for("clinc", r["text"]), names[r["intent"]]
        labels = rng.sample([n for n in known if n != label], 14) + ([label] if label != "oos" else [])
        rng.shuffle(labels)
        shown = {n: n.replace("_", " ") for n in labels} | {"none": "No listed intent fits"}
        question = {"type": "choice", "instructions": "What does the user want?", "criteria": shown}
        yield row("exam_intent", r["text"], r["text"], question, gold(list(shown), "none" if label == "oos" else label))
    moods = ["bearish", "bullish", "neutral"]
    for r in sample("zeroshot/twitter-financial-news-sentiment", "validation", EXAM_ROWS):
        yield row(
            "exam_finance",
            r["text"],
            r["text"],
            *choice("What does this post suggest for the price?", moods, moods[r["label"]]),
        )
    yield from (
        r | {"family": "exam_quartz"}
        for r in multiple_choice(
            "exam_quartz",
            sample("allenai/quartz", "test", EXAM_ROWS),
            lambda r, _: {"facts": r["para"], "question": r["question"]},
        )
    )
    for r in sample("google-research-datasets/paws", "test", EXAM_ROWS):
        state = {"a": r["sentence1"], "b": r["sentence2"]}
        yield row(
            "exam_paraphrase", r["sentence1"], state, *noul("Do `a` and `b` mean the same thing?", r["label"] == 1)
        )
    for r in sample("facebook/anli", "test_r3", EXAM_ROWS):
        state = {"premise": r["premise"], "hypothesis": r["hypothesis"]}
        words = ["The premise shows it is true", "The premise does not settle it", "The premise shows it is false"]
        yield row(
            "exam_logic",
            r["premise"],
            state,
            *choice("How does `hypothesis` relate to `premise`?", list(NLI), NLI[r["label"]], words),
        )
    for r in sample("allenai/sciq", "test", EXAM_ROWS):
        labels = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
        if len(set(labels)) == 4:
            rng_for("sciq", r["question"]).shuffle(labels)
            state = {"passage": r["support"], "question": r["question"]}
            yield row(
                "exam_science", r["question"], state, *choice("Which answer is right?", labels, r["correct_answer"])
            )
    levels = ["Useless or wrong", "Mostly unhelpful", "Partly helpful", "Mostly helpful", "Fully helpful"]
    for r in sample("nvidia/HelpSteer2", "validation", EXAM_ROWS):
        question = {"type": "score", "instructions": "How helpful is `response` to `prompt`?", "criteria": levels}
        yield row(
            "exam_rating",
            r["prompt"],
            {"prompt": r["prompt"], "response": r["response"]},
            question,
            score_gold(5, r["helpfulness"]),
        )


def training():
    yield from nli(
        "logic", ((r["premise"], r["hypothesis"], r["gold"]) for r in sample("alisawuffles/WANLI", "train", 7000))
    )
    mnli = (r for r in sample("nyu-mll/multi_nli", "train", 14000) if r["label"] in (0, 1, 2))
    yield from nli("logic", ((r["premise"], r["hypothesis"], NLI[r["label"]]) for r in mnli))
    yield from boolq(sample("google/boolq", "train", 8000))
    yield from answerable(sample("rajpurkar/squad_v2", "train", 4000))
    yield from topic(sample("fancyzhx/dbpedia_14", "train", 3000))
    yield from multiple_choice("common_sense", sample("tau/commonsense_qa", "train", 5000), lambda r, _: r["question"])
    yield from multiple_choice("science_facts", sample("allenai/qasc", "train", 4000), science_state)
    yield from feelings(sample("dair-ai/emotion", "train", 16000))
    yield from stars(sample("SetFit/sst5", "train", 8544))
    yield from liked(sample("stanfordnlp/sst2", "train", 14000))
    yield from bank(sample("mteb/banking77", "train", 9993))
    names = source("google-research-datasets/go_emotions", "train").features["labels"].feature.names
    yield from emotions(sample("google-research-datasets/go_emotions", "train", 9000), names)


def science_state(r, rng):
    facts = [r["fact1"], r["fact2"]]
    rng.shuffle(facts)
    return {"facts": facts, "question": r["question"]} if rng.random() < 0.7 else r["question"]


def for_teacher():
    names = "google-research-datasets/go_emotions"
    yield from unlabelled(r["text"] for r in list(sample(names, "train", 16000))[9000:])


def keep(rows, blocked, seen):
    for r in rows:
        if len(json.dumps(r["state"])) > MAX_CHARS or r["id"] in seen or blocked & set(texts(r["state"])):
            continue
        seen.add(r["id"])
        yield r


def write(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        stream.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--exclude", type=Path, nargs="*", default=[], help="benchmark files whose texts must not train"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    tests = list(keep(exam(), set(), set()))
    blocked = {t for r in tests for t in texts(r["state"])}
    blocked |= {t for path in args.exclude for r in read(path) for t in texts(r["state"])}
    seen = set()
    rows = list(keep(training(), blocked, seen))
    open_rows = list(keep(for_teacher(), blocked, seen))
    held = {r["group"] for r in rows + open_rows if int(r["group"][-6:], 16) % 100 < CAL_PERCENT}
    for name, chosen in {
        "train": [r for r in rows if r["group"] not in held],
        "cal": [r | {"split": "cal"} for r in rows if r["group"] in held],
        "unlabelled": [r | {"split": "cal" if r["group"] in held else "train"} for r in open_rows],
        "exam": [r | {"split": "exam"} for r in tests],
    }.items():
        write(args.out / f"{name}.jsonl", chosen)
        print(name, len(chosen), dict(collections.Counter(r["family"] for r in chosen)))


if __name__ == "__main__":
    main()
