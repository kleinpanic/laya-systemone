"""Ask the same question in the other layouts callers use, so that the answer does not depend on the layout.

Callers put the text in the state or inside the instructions, and name options by their meaning, by a letter or by a
number with the meaning as the description. Yes/no is asked as `noul` or as a two-way `choice`.
"""

import random
import string

YES_NO = [("yes", "no"), ("Yes", "No"), ("true", "false"), ("supported", "not supported")]


def plain(state):
    """The state as text, or None when it is nested or long enough to need its own place."""
    if isinstance(state, str):
        text = state
    elif isinstance(state, dict) and all(isinstance(v, str) for v in state.values()):
        text = "\n".join(f"{k.replace('_', ' ').capitalize()}: {v}" for k, v in state.items())
    else:
        return None
    return text if 0 < len(text) <= 1800 else None


def keys(rng, count):
    styles = [[f"option_{i}" for i in range(count)], [str(i + 1) for i in range(count)]]
    if count <= 26:
        styles += [list(string.ascii_uppercase[:count])] * 3
    return rng.choice(styles)


def renamed(answer, names):
    probabilities = {names[k]: v for k, v in answer["probabilities"].items()}
    return answer | {"label": names[str(answer["label"])], "probabilities": probabilities}


def relabel(rng, question, answer):
    if question["type"] == "noul" and rng.random() < 0.35:
        yes, no = rng.choice(YES_NO)
        names = {"true": yes, "false": no}
        shown = [yes, no] if rng.random() < 0.5 else [no, yes]
        meaning = question.get("criteria")
        criteria = {n: meaning["true" if n == yes else "false"] for n in shown} if meaning else shown
        question = {"type": "choice", "instructions": question["instructions"], "criteria": criteria}
        answer = renamed(answer, names)
    if question["type"] != "choice" or rng.random() < 0.45:
        return question, answer
    old = question["criteria"]
    old = old if isinstance(old, dict) else {name: "" for name in old}
    new = keys(rng, len(old))
    names = dict(zip(old, new, strict=True))
    readable = {n: str(n).replace("_", " ") if rng.random() < 0.5 else str(n) for n in old}
    criteria = {names[n]: f"{readable[n]}: {d}" if d and d != readable[n] else readable[n] for n, d in old.items()}
    return question | {"criteria": criteria}, renamed(answer, names)


def reshape(row, seed=0):
    rng = random.Random(f"{seed}:{row['id']}")
    row = row | {"id": f"{row['id']}-f{seed}", "questions": dict(row["questions"]), "gold": dict(row["gold"])}
    for name in row["gold"]:  # a row may leave some of its questions unanswered
        question = row["questions"][name]
        row["questions"][name], row["gold"][name] = relabel(rng, question, row["gold"][name])
    text = plain(row["state"])
    if text and len(row["questions"]) == 1 and rng.random() < 0.6:
        ((name, question),) = row["questions"].items()
        asked = question["instructions"]
        asked = f"{asked}\n{text}" if rng.random() < 0.7 else f"{text}\n{asked}"
        row["questions"][name] = question | {"instructions": asked}
        row["state"] = {}
    return row
