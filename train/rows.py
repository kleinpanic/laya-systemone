"""Row files: one JSON object per line with id, group, family, split, source, state, questions and gold."""

import json
from pathlib import Path


def read_jsonl(path):
    # Unicode paragraph separators inside JSON strings are data, not record boundaries.
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def options(question):
    kind, criteria = question["type"], question.get("criteria")
    if kind == "noul":
        return ["false", "true"]
    if kind == "score":
        return [str(level) for level in range(len(criteria))]
    return [str(label) for label in criteria]
