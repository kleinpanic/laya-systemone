"""Answer a row file (`state` + `questions` per line) with a local Laya checkpoint.

Writes one line per row: {"id", "answers", "ms"}, or {"id", "error", "ms"}. The output is what System One Bench's
score.py reads:

    git clone https://github.com/alilibx/system-one-bench && cd system-one-bench
    pip install -r requirements-data.txt && python build_suites.py && python build_arabic.py && python data_lock.py
    python ../eval/predict.py --model MODEL --cases cases.jsonl --out preds_laya_systemone.jsonl
    python score.py --merge preds_laya_systemone.jsonl
"""

import argparse
import copy
import json
import time
from pathlib import Path

import laya


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="checkpoint directory or Hugging Face id")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    model = laya.load(args.model, device=args.device)
    with args.out.open("x", encoding="utf-8") as stream:
        for line in args.cases.read_text(encoding="utf-8").rstrip("\n").split("\n"):
            row = json.loads(line)
            start = time.perf_counter()
            try:
                answers = model.predict(copy.deepcopy(row["state"]), copy.deepcopy(row["questions"]))["answers"]
                record = {"id": row["id"], "answers": answers}
            except (ValueError, KeyError, TypeError, IndexError) as error:  # scored as wrong
                record = {"id": row["id"], "error": repr(error)[:200]}
            record["ms"] = (time.perf_counter() - start) * 1000
            stream.write(json.dumps(record, default=float, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
