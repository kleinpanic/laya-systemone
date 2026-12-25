"""One place that turns a typed question into GLiClass input, for training, scoring and serving."""

import json
import re

OPAQUE = re.compile(r"^(option_?\d+|[A-Za-z]|\d+|\([A-Z]\))$")


def plain(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def norm(text):
    return re.sub(r"[\W_]+", " ", str(text).lower()).strip()


def state_text(state):
    if state in (None, "", {}, []):
        return ""
    if isinstance(state, str):
        return state
    if isinstance(state, list):
        return "\n".join("- " + plain(x) for x in state)
    lines = []
    for key, value in state.items():
        if isinstance(value, list) and all(isinstance(x, str) for x in value):
            lines += [f"{key}:"] + [f"- {x}" for x in value]
        else:
            lines.append(f"{key}: {plain(value)}")
    return "\n".join(lines)


def shown(key, meaning):
    if not meaning:
        return str(key).replace("_", " ")
    if OPAQUE.match(str(key)) or norm(key) == norm(meaning):
        return plain(meaning)
    return f"{key}: {plain(meaning)}"


def options(question):
    """(answer keys, texts the model reads) of one question."""
    criteria = question.get("criteria")
    if question["type"] == "noul":
        criteria = criteria or {}
        return ["true", "false"], [plain(criteria.get("true") or "yes"), plain(criteria.get("false") or "no")]
    if question["type"] == "score":
        return [str(i) for i in range(len(criteria))], [plain(x) for x in criteria]
    if isinstance(criteria, list):
        return [str(x) for x in criteria], [str(x).replace("_", " ") for x in criteria]
    return [str(k) for k in criteria], [shown(k, d) for k, d in criteria.items()]


def answer(question, keys, probabilities):
    p = dict(zip(keys, probabilities, strict=True))
    if question["type"] == "noul":
        return {"type": "noul", "noul": p["true"]}
    best = max(p, key=p.get)
    if question["type"] == "choice":
        return {"type": "choice", "choice": best, "confidence": p[best], "probabilities": p}
    level = sum(int(k) * v for k, v in p.items())
    return {"type": "score", "score": level, "confidence": p[best], "probabilities": p}
