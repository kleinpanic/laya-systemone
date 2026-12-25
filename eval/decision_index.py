"""Score predict.py answers to a sample of the public Decision Index 0.3 with the index's own scoring code.

    python eval/decision_index.py KIT_CHECKOUT SAMPLE.jsonl PREDS.jsonl [PUBLISHED_index.json]

Run it with the Python that has the kit installed. A sample gives an estimate, not a board score. A benchmark
without answers and a refused request count as zero, as on the board.
"""

import collections
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])

from decision_index import editions  # noqa: E402
from decision_index.engines import validate  # noqa: E402
from decision_index.pipeline import score_run  # noqa: E402


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line]


def results(rows, preds):
    found = {}
    for row in rows:
        key = row["_evaluation"]["run_id"]
        if key not in preds:
            continue
        response = {"answers": preds[key].get("answers", {})}
        try:
            for name, answer in response["answers"].items():
                # Laya rounds to four digits, so the sum can be slightly off on questions with many options.
                if answer.get("probabilities") and row["questions"][name]["type"] == "choice":
                    total = sum(answer["probabilities"].values())
                    answer["probabilities"] = {k: v / total for k, v in answer["probabilities"].items()}
            validate(row["questions"], response)
            status = "ok"
        except (ValueError, KeyError, ZeroDivisionError):
            status = "unsupported"
        found[key] = {
            "run_id": key,
            "catalog_id": row["_evaluation"]["catalog_id"],
            "status": status,
            "response": response,
            "total_wall_ms": preds[key]["ms"],
        }
    return found


def main():
    rows = read(sys.argv[2])
    preds = {r["id"]: r for r in read(sys.argv[3])}
    found = results(rows, preds)
    asked = [r for r in rows if r["_evaluation"]["run_id"] in found]

    class Sample:
        edition = editions.get("0.3")

        def rows(self, apply_exclusions=True):
            return iter(asked)

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "results.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in found.values()), encoding="utf-8")
        scores = score_run(Sample(), path, "laya", folder)
    ours, published = scores["index_benchmarks"], []
    if len(sys.argv) > 4:
        models = {m["name"]: m for m in json.loads(Path(sys.argv[4]).read_text())["models"]}
        published = [
            models[n] for n in ("Laya", "GLiDE 0.4B", "Cloudflare clef-flash", "Cloudflare clef") if n in models
        ]
    print("skill, 0 = guessing, 100 = perfect".ljust(40), "ours", *(m["name"][-10:].rjust(11) for m in published))
    names = {r["_evaluation"]["catalog_id"]: r["_evaluation"]["dataset"] for r in rows}
    for area in scores["areas"]:
        print(area["id"].upper(), round(100 * area["skill"], 1))
        for n in area["benchmarks"]:
            line = [m["benchmarks"].get(str(n), {}).get("skill", 0) for m in published]
            print(
                "  ", names.get(n, str(n))[:32].ljust(34), *(f"{100 * x:7.0f}" for x in [ours[str(n)]["skill"], *line])
            )
    print("public index", scores["decision_index"], [(m["name"], m["scores"]["public_skill"]) for m in published])
    print(collections.Counter(r["status"] for r in found.values()))


if __name__ == "__main__":
    main()
