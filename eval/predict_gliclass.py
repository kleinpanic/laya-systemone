"""Answer a row file with a GLiClass checkpoint, in the same output format as predict.py. Uses fitted temperatures."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from gliclass import GLiClassModel, ZeroShotClassificationPipeline

sys.path += [str(Path(__file__).parent), str(Path(__file__).parents[1] / "train")]
from gliclass_rows import answer, options, plain, state_text  # noqa: E402

LIMIT = 4096
BATCH = 8192


class Decider:
    def __init__(self, path, device="cuda"):
        dtype = torch.bfloat16 if device != "cpu" else torch.float32
        self.model = GLiClassModel.from_pretrained(str(path), dtype=dtype).to(device).eval()
        self.pipe = ZeroShotClassificationPipeline(
            self.model,
            str(path),
            max_length=10**9,
            classification_type="single-label",
            device=device,
            progress_bar=False,
        ).pipe
        fitted = Path(path) / "decision.json"
        self.temperature = json.loads(fitted.read_text())["temperatures"] if fitted.exists() else {}

    def _fit(self, text, labels, asked):
        """Shorten the state only, never the question or the options, until the model can read all of it."""
        size = self.pipe.prepare_inputs([text], [labels], prompt=[asked])["input_ids"].shape[-1]
        if size <= LIMIT:
            return text, size
        ids = self.pipe.tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) <= size - LIMIT:
            raise ValueError("question and options are longer than the model reads")
        return self.pipe.tokenizer.decode(ids[: len(ids) - (size - LIMIT)]), LIMIT

    @torch.no_grad()
    def predict(self, state, questions):
        text, out, waiting = state_text(state), {}, []
        for name, question in questions.items():
            keys, labels = options(question)
            asked = plain(question.get("instructions") or "") or " "
            short, size = self._fit(text, labels, asked)
            waiting.append((size, name, question, keys, labels, asked, short))
        waiting.sort(key=lambda x: x[0])
        while waiting:  # questions of similar length together, at most BATCH tokens at once
            group = [waiting.pop()]
            while waiting and group[0][0] * (len(group) + 1) <= BATCH:
                group.append(waiting.pop())
            count = max(len(g[4]) for g in group)
            inputs = self.pipe.prepare_inputs(
                [g[6] for g in group], [g[4] for g in group], prompt=[g[5] for g in group]
            )
            logits = self.model(**inputs, max_num_classes=count).logits.float()
            for row, (_, name, question, keys, labels, _, _) in zip(logits, group, strict=True):
                warmth = self.temperature.get(question["type"], 1.0)
                out[name] = answer(question, keys, torch.softmax(row[: len(labels)] / warmth, -1).tolist())
        return {name: out[name] for name in questions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    model = Decider(args.model, args.device)
    with args.out.open("x", encoding="utf-8") as stream:
        for line in args.cases.read_text(encoding="utf-8").rstrip("\n").split("\n"):
            row = json.loads(line)
            start = time.perf_counter()
            try:
                record = {"id": row["id"], "answers": model.predict(row["state"], row["questions"])}
            except (ValueError, KeyError, TypeError, IndexError) as error:  # scored as wrong
                record = {"id": row["id"], "error": repr(error)[:200]}
            record["ms"] = (time.perf_counter() - start) * 1000
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
