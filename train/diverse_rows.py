"""Decision rows from several hundred different public tasks, with whole source datasets held out for development.

    python train/diverse_rows.py --tasksource DIR --natural DIR --tools DIR --own OWN.jsonl --blocked TEST.jsonl ... --out OUT

Rules of the clean round (GATE.md): nothing that System One Bench, the exam or the Decision Index is made from may train.
Every choice about a model is made on dev.jsonl, whose source datasets are not in train.jsonl. No teacher model is used.
"""

import argparse
import collections
import glob
import hashlib
import json
import random
import re
from pathlib import Path

import general_rows as g
import pyarrow.parquet as pq
from formats import reshape
from general_rows import norm, noul, read, rng_for, row, score_gold, texts, write
from skill_rows import functions, pick
from task_questions import question_for

# Sources of the benchmark and close copies of them, of the exam, and of the Decision Index.
BANNED = re.compile(
    r"""banking77|boolq|emotion|emobank|(^|[_/])emo([_/]|$)|sst2|sst5|rotten|recast_sentiment|movierationales|dynasent|ag_?news|mnli|multi_?nli
    |glue/(wnli|ax)|dataset_train_nli|robust_nli|syntactic-augmentation|lingnli|nan-nli|gen_debiased|hans|typed|imdb|yelp_polarity
    |clinc|twitter-financial|financial_phrasebank|quartz|paws|anli|sciq|helpsteer
    |hellaswag|swag|winogrande|winowhy|winodict|definite_pronoun|dpr$|ai2_arc|_arc_|arct|esci|gsm|cladder|hover|contract-?nli|nli4ct|humicroedit|mmm?lu
    |sarcasm|irony|stance|ragtruth|when2call|dstc|massive|new_yorker|civil_comments|mwsc
    |dpo_pairs|ultrafeedback|task888_|auditor_review|doc-nli|task1338_|dgen$|multirc|semeval_2018_task1|ledgar|prm800k|task043_|task047_""",
    re.VERBOSE | re.IGNORECASE,
)
NLI_WORDS = {"entailment", "neutral", "contradiction", "not-entailment", "not_entailment", "non-entailment"}
OPTIONS = r'(?:either )?((?:"[^"\n]{1,200}", )*"[^"\n]{1,200}" or "[^"\n]{1,200}")'
LABEL = re.compile(rf"^With no explanation, label (the following|text_A→text_B) with {OPTIONS}\.\n(.*)$", re.DOTALL)
ASKED = re.compile(rf"^(.{{8,400}}?) With no explanation, answer with {OPTIONS}\.\n(.*)$", re.DOTALL)
LETTERS = re.compile(rf"^With no explanation, chose the best option from {OPTIONS}\. (.*?)\n\n(A: .*)$", re.DOTALL)
PAIR = re.compile(r"^text_A: (.*?)\ntext_B: (.*)$", re.DOTALL)
YES, NO = {"yes", "true"}, {"no", "false"}
EMPTY = re.compile(r"^(label[_ ]?)?-?\d+$|^[A-Za-z]\.?$", re.IGNORECASE)
RATING = re.compile(r"^(\d+)(\.\d+)?( out of \d+| stars?|/\d+)?$")
MAX_STATE = 6000


# One dataset, or datasets made from the same texts, under the names the two collections give it.
SAME = {
    "commonsenseqa": r"commonsense_qa$|commonsenseqa|cos_e",
    "openbookqa": r"openbookqa|obqa",
    "amazon": r"amazon|^cls_|review_polarity|products_reviews",
    "casehold": r"casehold|case_hold",
    "numersense": r"numer|nummersense",
    "lexical_relations": r"lexical_relation|evalution|root09|bless",
    "strategyqa": r"strategy-?qa",
    "medqa": r"medmcqa|headqa|head_qa|medqa",
    "defeasible": r"defeasible",
    "copa": r"copa",
    "rules": r"proofwriter|ruletaker|robustlr|pararule",
    "fever": r"fever|vitaminc",
    "snli": r"snli|flute|joci|mpe$|wice$|sick",
    "monotonicity": r"monli|monotonicity|help-nli|med$|conj_nli|lonli|naturallogic|scone",
    "stories": r"timetravel|storycloze|abductivenli|^art$|storycommonsense",
    "sentence_compression": r"sent_comp|google_wellformed",
    "stereotypes": r"stereoset|crows",
    "squad": r"squad|adversarial_qa",
    "race": r"^race|dream|onestop",
    "jokes_and_implied": r"implicatures|circa",
    "dbpedia": r"dbpedia",
    "trec": r"^trec|1289_trec",
    "social": r"social_?i_?qa|socialiqa",
    "cosmosqa": r"cosmos_?qa",
    "toxic": r"jigsaw|toxic|sbic|hatexplain|implicit-hate|dynahate|hate|olid|offensive|ethos",
    "discourse": r"disrpt|discofuse|discovery|pdtb|discosense",
    "babi": r"babi|clutrr|stepgame|spart|stepgame|resq",
}


def source_of(task):
    """The source dataset of a task of either collection."""
    name = re.sub(r"^task\d+_", "", task).lower()
    for source, pattern in SAME.items():
        if re.search(pattern, name):
            return source
    return re.split(r"[/_]", name)[0] if task.startswith("task") else name.split("/")[0]


# Labels that a reader cannot know from the text, codes, noise by design, or another language.
BROKEN = re.compile(
    r"""docred|chemprot|task631_|task082_|task819_|blog_authorship|tree_depth|_disagreement|malayalam|turingbench
    |path-naturalness|puzzte|top_constituents|sentence_length|shellrisk""",
    re.VERBOSE | re.IGNORECASE,
)
DEV_ONLY, TRAIN_ONLY = {"amazon"}, {"english-grading"}  # so that both files have rating questions


def held_out(name, percent):
    return int(hashlib.sha256(f"dev-r17:{name}".encode()).hexdigest(), 16) % 100 < percent


def typed(family, text_key, state, asked, labels, label, yes=None):
    """One row, typed by what the options are: yes/no, ordered numbers, or a choice."""
    rng = rng_for(family, text_key)
    low = {x.lower(): x for x in labels}
    if len(labels) == 2 and yes and rng.random() < 0.65:
        return row(family, text_key, state, *noul(asked, label == yes))
    if yes and not set(low) <= YES | NO:  # the question asks for yes or no, so the labels need their own question
        asked = "Which of these labels is right? " + asked
    if len(labels) == 2 and set(low) <= YES | NO:
        return row(family, text_key, state, *noul(asked, label.lower() in YES))
    if len(labels) > 2 and all(RATING.match(x) for x in labels):
        levels = sorted(labels, key=lambda x: float(RATING.match(x)[1] + (RATING.match(x)[2] or "")))
        question = {"type": "score", "instructions": asked, "criteria": levels}
        return row(family, text_key, state, question, score_gold(len(levels), levels.index(label)))
    if all(EMPTY.match(x) for x in labels):
        return None
    labels = rng.sample(labels, len(labels))
    return row(family, text_key, state, *g.choice(asked, labels, label))


def decide(family, text_key, state, asked, labels, label, yes=None):
    """One row that remembers its label in the words of the task, so that a task can be balanced."""
    made = typed(family, text_key, state, asked, labels, label, yes)
    return made and made | {"meaning": norm(label)}


def tasksource_row(task, text, target):
    family, target = f"ts_{task}", target.strip().removesuffix(".")
    if found := LETTERS.match(text):
        parts = re.split(r"\n([A-Z]): ", "\n" + found[3])
        shown = dict(zip(parts[1::2], (p.strip() for p in parts[2::2]), strict=True))
        if target not in shown or len(set(shown.values())) != len(shown) or not all(shown.values()):
            return None
        if max(map(len, shown.values())) > 2500:
            return None
        state = found[2].strip()
        lines = state.rsplit("\n", 1)
        asked = "Which option is right?"
        if state.endswith("?"):
            cut = max(state.rfind(". "), state.rfind("\n")) + 1
            asked = state[cut:].strip() if 10 < len(state[cut:]) < 300 else asked
            state = state[:cut].strip() if asked != "Which option is right?" and cut > 20 else state
            if state == asked:  # the text is only a question: show it once
                state = ""
        elif len(lines) == 2 and lines[1].endswith("?"):
            state, asked = lines
        rng = rng_for(family, state, asked)
        names = rng.sample(list(shown.values()), len(shown))
        state = {} if not state else {"text": state} if rng.random() < 0.5 else state
        return row(family, found[2], state, *g.choice(asked, names, shown[target]))
    if found := LABEL.match(text):
        _kind, listed, body = found.groups()
        pair = PAIR.match(body)
        state = {"text_a": pair[1], "text_b": pair[2]} if pair else body
        asked = None
    elif found := ASKED.match(text):
        asked, listed, body = found.groups()
        pair = PAIR.match(body)
        state = {"text_a": pair[1], "text_b": pair[2]} if pair else body
        asked = asked.replace("text_A", "`text_a`").replace("text_B", "`text_b`")
    else:
        return None
    labels = re.findall(r'"([^"\n]+)"', listed)
    if target not in labels or len(set(labels)) != len(labels):
        return None
    yes = None
    if asked is None:
        written = question_for(task, labels, rng_for(family, body))
        if not written:
            return None
        asked, yes = written
    return decide(family, body, state, asked, labels, target, yes)


def tasksource(folder, caps, rng):
    """At most caps(task) rows of each allowed task, from rows spread over the whole split."""
    waiting, counts, skipped = collections.defaultdict(list), collections.Counter(), collections.Counter()
    for path in sorted(glob.glob(f"{folder}/data/train-*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(columns=["inputs", "targets", "task", "license_use"]):
            for text, target, task, use in zip(*(c.to_pylist() for c in batch.columns), strict=True):
                if use == "non-commercial" or BANNED.search(task) or BROKEN.search(task):
                    skipped[task] += 1
                    continue
                counts[task] += 1
                size, slot = caps(task) * 5, counts[task] - 1
                if slot >= size:
                    slot = rng.randrange(counts[task])
                if slot < size:
                    waiting[task][slot : slot + 1] = [(text, target)]
    print("tasksource: allowed tasks", len(waiting), "left out", len(skipped))
    for task, found in waiting.items():
        rows = [r for text, target in found if (r := tasksource_row(task, text, target))]
        yield task, source_of(task), rows


def natural(folder, cap, rng):
    for path in sorted(glob.glob(f"{folder}/train/*.jsonl")):
        task = re.sub(r"_train\.jsonl$", "", Path(path).name)
        if BANNED.search(task) or BROKEN.search(task):
            continue
        with open(path, encoding="utf-8") as stream:
            found = [json.loads(line) for line in stream]
        labels = collections.Counter(r["targets"].strip() for r in found)
        names = [x for x, n in labels.items() if n >= 0.005 * len(found)]
        if not 2 <= len(names) <= 14 or sum(labels[x] for x in names) < 0.97 * len(found) or max(map(len, names)) > 60:
            continue
        if any(EMPTY.match(x) for x in names) and not (
            "rating" in task and all(RATING.match(x) for x in names)
        ):  # letters point into the text and bare numbers mean nothing alone
            continue
        rng.shuffle(found)
        rows, share = [], collections.Counter()
        for r in found:
            label = r["targets"].strip()
            if label not in names or share[label] >= 2 * cap / len(names) or len(r["definition"]) > 1600:
                continue
            made = decide(f"ni_{task}", r["inputs"], r["inputs"].strip(), r["definition"].strip(), names, label)
            if made:
                share[label] += 1
                rows.append(made)
            if len(rows) >= cap * 2:
                break
        yield task, source_of(task), rows


def hermes(folder):
    for path in glob.glob(f"{folder}/hermes/*.json"):
        for r in json.loads(Path(path).read_text(encoding="utf-8")):
            turns = r["conversations"]
            tools = r["tools"] if isinstance(r["tools"], list) else json.loads(r["tools"])
            tools = [t.get("function", t) for t in tools]
            called = re.findall(r"['\"]name['\"]: ['\"]([\w.-]+)['\"]", turns[2]["value"]) if len(turns) > 2 else []
            yield turns[1]["value"], tools, called


def toolace(folder):
    for path in glob.glob(f"{folder}/toolace/*.json"):
        for r in json.loads(Path(path).read_text(encoding="utf-8")):
            turns = r["conversations"]
            if len(turns) < 2 or not turns[0]["value"].isascii():
                continue
            called = (
                re.findall(r"(?:^\[|\), )([^()\[\]=]+?)\(", turns[1]["value"])
                if turns[1]["value"].startswith("[")
                else []
            )
            yield turns[0]["value"], functions(r["system"]), called


def glaive(folder):
    for path in glob.glob(f"{folder}/glaive/*.json"):
        for r in json.loads(Path(path).read_text(encoding="utf-8")):
            user = re.search(r"USER: (.*?)\s*ASSISTANT:\s*(.*?)(?:<\|endoftext\|>|$)", r["chat"], re.DOTALL)
            if user:
                called = re.findall(r'<functioncall>\s*\{"name":\s*"([^"]+)"', user[2])
                yield user[1].strip(), functions(r["system"]), called


def words(text):
    return {w[:6] for w in re.findall(r"[a-z0-9]{4,}", text.lower())}


NO_TOOL = "None of these tools does what is asked"
ASK_TOOL = [
    "Which tool should be called for this request?",
    "Pick the tool that does what the user asks, or none.",
    "Which of these fits the request?",
]
ASK_FIT = ["Does `tool` do what `request` asks for?", "Should `tool` be used for `request`?"]


def tools(name, found, cap, rng):
    """The same request with its tool in the list, with it taken out, and as yes/no. Only requests that call one tool."""
    found = [
        (u, t, c) for u, t, c in found if len(set(c)) == 1 and c[0] in {x.get("name") for x in t} and len(u) < 3000
    ]
    rng.shuffle(found)
    pool = {t["name"]: str(t.get("description") or "")[:400] for _, ts, _ in found for t in ts if t.get("name")}
    index = {k: words(f"{k} {v}") for k, v in pool.items()}
    keys, rows, used = sorted(pool), [], collections.Counter()
    for user, own, called in found:
        label = called[0]
        if used[label] >= 12 or not pool.get(label):
            continue
        used[label] += 1
        r = rng_for(name, user)
        mine = [t["name"] for t in own if t["name"] != label and pool.get(t["name"])]
        some = r.sample(keys, min(1500, len(keys)))
        want = index[label] | words(user)
        near = sorted((k for k in some if k != label), key=lambda k: -len(want & index[k]) / (4 + len(index[k])))
        # A tool that shares most of its words with the right one may do the same job, so it cannot stand beside "none".
        other = [k for k in near if len(index[k] & index[label]) < 0.5 * max(1, min(len(index[k]), len(index[label])))]
        count = r.randint(2, 11)
        shown = list(dict.fromkeys(mine + near[: count // 2] + r.sample(some, count)))
        shown = [k for k in shown if k in set(mine) | set(other)][:count]
        if len(shown) < 2:
            continue
        size = r.choice((60, 100, 400))
        for kind, names, right in (
            ("pick", [label, *shown], label),
            ("none", [k for k in shown if k in other], "none"),
        ):
            if len(names) < 2:
                continue
            listed = [*names, "none"]
            about = [pool[k][:size] for k in names] + [NO_TOOL]
            rows.append(pick(f"tool_{kind}_{name}", user, {"request": user}, ASK_TOOL, listed, right, about))
        fits = r.random() < 0.5 or not other
        one = label if fits else other[0]
        state = {"tool": {"name": one, "description": pool[one]}, "request": user}
        rows.append(row(f"tool_fits_{name}", user, state, *noul(r.choice(ASK_FIT), fits)))
        if len(rows) >= cap * 3:
            break
    return rows


def plain_gold(r):
    """The row with its written label only: some older rows also stored probabilities averaged with a teacher model."""
    gold = {}
    for name, answer in r["gold"].items():
        names = list(answer["probabilities"])
        if r["questions"][name]["type"] == "score":
            gold[name] = score_gold(len(names), names.index(answer["label"]))
        else:
            gold[name] = g.gold(names, answer["label"])
    return r | {"gold": gold}


def described(r):
    """The tool descriptions shown in a row."""
    shown = list((r["questions"]["answer"].get("criteria") or {}).values())
    if isinstance(r["state"], dict) and "tool" in r["state"]:
        shown.append(r["state"]["tool"]["description"])
    return {norm(x) for x in shown} - {norm(NO_TOOL)}


def pieces(r):
    """What two rows must not share: whole texts of the state, and any 8 words in a row within a line."""
    whole = set(texts(r["state"]))
    asked = [str(q.get("instructions") or "") for q in r["questions"].values()]
    long = {norm(x) for t in [*strings(r["state"]), *asked] for x in t.split("\n")}
    long |= {norm(re.sub(r"^[\w ]{1,20}: ", "", x)) for t in asked for x in t.split("\n")}
    runs = set()
    for line in long:
        words = line.split()
        runs.update(" ".join(words[i : i + 8]) for i in range(len(words) - 7))
    return whole | runs


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict | list):
        for item in value.values() if isinstance(value, dict) else value:
            yield from strings(item)


def shared_pieces(rows):
    """The pieces of these rows, without wording that many of them repeat, such as a fixed question."""
    count = collections.Counter(x for r in rows for x in pieces(r))
    return {x for x, n in count.items() if n <= 5}


def balanced(rows, cap):
    """At most 60% of a task's rows with one label, as far as the other labels have rows."""
    count = collections.Counter(map(meaning, rows))
    if len(count) < 2:
        return []
    top, most = count.most_common(1)[0]
    rest = len(rows) - most
    limit, used, kept = max(12, min(int(cap * 0.6), int(rest * 1.5))), 0, []
    for r in rows:
        if meaning(r) == top and len(r["questions"]["answer"].get("criteria") or [0, 0]) <= 14:
            used += 1
            if used > limit:
                continue
        kept.append(r)
    return kept


def meaning(r):
    return r.get("meaning") or r["gold"]["answer"]["label"]


def clean(rows, blocked, seen, cap):
    kept = []
    for r in rows:
        key = norm(json.dumps([r["state"], r["questions"]]))[:3000]
        if len(json.dumps(r["state"])) > MAX_STATE or {key, r["id"]} & seen or blocked & pieces(r):
            continue
        seen |= {key, r["id"]}
        kept.append(r)
        if len(kept) == cap:
            break
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("tasksource", "natural", "tools", "own", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--blocked", type=Path, nargs="+", required=True)
    parser.add_argument("--cap", type=int, default=900)
    parser.add_argument("--nli-cap", type=int, default=350)
    parser.add_argument("--natural-cap", type=int, default=350)
    parser.add_argument("--source-cap", type=int, default=3000)
    parser.add_argument("--tool-cap", type=int, default=3500, help="requests per tool source")
    parser.add_argument("--own-cap", type=int, default=1200, help="rows per own family")
    parser.add_argument("--dev-percent", type=int, default=22)
    parser.add_argument("--dev-rows", type=int, default=60)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    rng, seen = random.Random("r17"), set()
    blocked = shared_pieces([r for path in args.blocked for r in read(path)])
    train, dev, report = [], [], {}

    def add(name, source, rows, cap):
        out = source in DEV_ONLY or (source not in TRAIN_ONLY and held_out(source, args.dev_percent))
        cap = (
            min(args.dev_rows, max(30, 150 // tasks[source]))
            if out
            else min(cap, max(60, args.source_cap // tasks[source]))
        )
        kept = clean(balanced(rows, cap), blocked, seen, cap) if cap else []
        if len(kept) < 25:
            return
        report[name] = {
            "source": source,
            "dev": out,
            "rows": len(kept),
            "types": dict(collections.Counter(r["questions"]["answer"]["type"] for r in kept)),
        }
        # Development scores are averaged per source, so that a source with many tasks counts once.
        (dev if out else train).extend([r | {"family": f"dev_{source}"} for r in kept] if out else kept)

    waiting = []
    for task, source, rows in tasksource(args.tasksource, lambda _: args.cap, rng):
        logic = [
            r for r in rows[:40] if NLI_WORDS & {str(x).lower() for x in r["questions"]["answer"].get("criteria", [])}
        ]
        waiting.append((f"ts_{task}", source, rows, args.nli_cap if len(logic) > 10 else args.cap))
    for task, source, rows in natural(args.natural, args.natural_cap, rng):
        waiting.append((f"ni_{task}", source, rows, args.natural_cap))
    tasks = collections.Counter(source for _, source, *_ in waiting)  # the tasks of a source share its limit
    for found in waiting:
        add(*found)
    for name, found in (("toolace", toolace(args.tools)), ("glaive", glaive(args.tools))):
        made = clean(tools(name, list(found), args.tool_cap, rng), blocked, seen, None)
        report[f"tools_{name}"] = {"source": name, "dev": False, "rows": len(made)}
        train += made
    made = tools("hermes", list(hermes(args.tools)), 200, rng)
    known = {t for r in train if r["family"].startswith("tool_") for t in described(r)}
    made = [r for r in clean(made, blocked, seen, None) if not known & described(r)]
    report["tools_hermes"] = {"source": "hermes", "dev": True, "rows": len(made)}
    dev += made
    own = collections.defaultdict(list)
    for r in read(args.own):
        if r["source"] == "synthetic" and not r["family"].startswith("pair_"):
            own[r["family"]].append(r)
    for family, rows in sorted(own.items()):
        rows = [plain_gold(r) for r in rows]
        rng.shuffle(rows)  # earlier rounds repeated scarce rows, so the same row can be in the file several times
        rows = clean(list({r["id"]: r for r in rows}.values()), blocked, seen, args.own_cap)
        report[f"own_{family}"] = {"source": family, "dev": False, "rows": len(rows)}
        train += [r | {"family": f"own_{family}", "id": f"own-{r['id']}"} for r in rows]
    dev_pieces, before = shared_pieces(dev), len(train)
    lost = collections.Counter(r["family"] for r in train if dev_pieces & pieces(r))
    print("shares text with development", lost.most_common(12))
    train = [r for r in train if not dev_pieces & pieces(r)]
    train = [r if r["family"].startswith("own_") else reshape(r) for r in train]
    dev = [reshape(r) for r in dev]
    twice = [i for i, n in collections.Counter(r["id"] for r in train + dev).items() if n > 1]
    assert not twice, twice[:5]
    train, dev = ([{k: v for k, v in r.items() if k != "meaning"} for r in rows] for rows in (train, dev))
    rng.shuffle(train)
    write(args.out / "train.jsonl", train)
    write(args.out / "dev.jsonl", dev)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    kinds = collections.Counter(q["type"] for r in train for q in r["questions"].values())
    print(
        "train",
        len(train),
        "dropped as dev text",
        before - len(train),
        "families",
        len({r["family"] for r in train}),
        dict(kinds),
    )
    print(
        "dev",
        len(dev),
        "families",
        len({r["family"] for r in dev}),
        "sources",
        len({v["source"] for v in report.values() if v["dev"]}),
    )


if __name__ == "__main__":
    main()
